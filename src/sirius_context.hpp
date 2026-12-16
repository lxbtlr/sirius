/*
 * Copyright 2025, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "creator/task_creator.hpp"
#include "data/data_repository_manager_registry.hpp"
#include "downgrade/downgrade_executor.hpp"
#include "event/query_event_publisher.hpp"
#include "exec/query_admission.hpp"
#include "exec/query_lifecycle_registry.hpp"
#include "log/sink.hpp"
#include "accel/device_backend.hpp"
#include "accel/reservation_manager.hpp"
#include "pipeline/completion_handler.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "pipeline/task_scheduler.hpp"
#include "planner/query.hpp"
#include "sirius_config.hpp"
#include "transparent/connection_provenance.hpp"
#include "transparent/fallback_log.hpp"
#include "transparent/replay_admission.hpp"

#include <duckdb/common/enums/optimizer_type.hpp>
#include <duckdb/main/client_context.hpp>
#include <duckdb/main/client_context_state.hpp>
#include <duckdb/main/prepared_statement_data.hpp>
#include <duckdb/planner/extension_callback.hpp>
#include <duckdb/planner/logical_operator.hpp>

#include <array>
#include <atomic>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sirius {
class sirius_engine;
}  // namespace sirius

namespace duckdb {

class Connection;
class QueryResult;

/// \brief Per-connection Sirius state, registered on every ClientContext under
/// its own key ("sirius_connection_state").
///
/// Unlike the shared SiriusContext (one per DatabaseInstance, the same instance
/// on every connection), each connection owns exactly one of these, so
/// planning-attempt bookkeeping and connection-scoped flags live here without
/// cross-connection synchronization. A ClientContext serializes its own
/// operations, so the non-atomic members need no lock; the depth counters stay
/// atomic because sirius_httpfs may read them from IO threads.
class SiriusConnectionState : public ClientContextState {
 public:
  SiriusConnectionState();

  /// DuckDB calls CanRequestRebind on every registered state before each
  /// CreatePreparedStatement bind/optimize pass. That makes it the natural
  /// start-of-planning-attempt marker: bump the generation and drop any capture
  /// left by a previous attempt (e.g. Connection::ExtractPlan runs the optimizer
  /// hooks but never reaches OnFinalizePrepare, so its capture would otherwise
  /// linger). Returning false leaves the rebind decision to the shared
  /// SiriusContext, which returns true.
  bool CanRequestRebind() final
  {
    begin_planning_attempt();
    return false;
  }

  /// A new query on this connection invalidates any leftover capture.
  void QueryBegin(ClientContext& context) final
  {
    if (is_internal_query_active()) return;
    captured_plan_.reset();
    // DuckDB has finished/abandoned the previous statement before starting another.
    // Backstop a missing QueryEnd without releasing an outer writer during internal SQL.
    pinned_update_guard_.reset();
    std::lock_guard lock(cpu_replay_error_mutex_);
    cpu_replay_error_.reset();
  }

  void QueryEnd() final
  {
    if (is_internal_query_active()) return;
    pinned_update_guard_.reset();
    execution_options.reset();
    gpu_rewrite_ = gpu_rewrite::none;
  }

  // Access is serialized by the owning ClientContext. Workers only see execution_options.
  std::optional<sirius::operator_params> operator_overrides;
  std::shared_ptr<const sirius::operator_params> execution_options;
  bool execution_window_active{false};
  /// The execution window open on this connection, 0 when none.
  uint64_t active_window{0};

  /// \brief Report @p error, not the interrupt it raised, when the CPU replay failed.
  ///
  /// The transparent CPU replay runs a nested DuckDB Executor on this connection. When it fails,
  /// Executor::PushError raises the connection's shared interrupt flag before the error reaches the
  /// outer query's executor. A client thread polling the outer query can see the flag in between
  /// and fail the query with InterruptException (#2145). DuckDB drains the outer query's tasks
  /// before QueryEnd, so the replay's error is recorded by then and replaces that interrupt.
  void QueryEnd(ClientContext& context, optional_ptr<ErrorData> error) final;

  /// \brief Record the error that failed this query's CPU replay, from the replaying thread.
  void record_cpu_replay_error(ErrorData error, string query);

  [[nodiscard]] bool has_pinned_update_guard() const noexcept { return bool(pinned_update_guard_); }
  const sirius::exec::query_admission::permit& pinned_update_guard() const
  {
    return pinned_update_guard_;
  }
  void set_pinned_update_guard(sirius::exec::query_admission::permit guard)
  {
    pinned_update_guard_ = std::move(guard);
  }

  /// \brief Per-connection monotonic query ordinal, advanced by the shared
  /// SiriusContext's QueryBegin for SQL↔(instance, connection, query) log
  /// correlation.
  uint64_t next_query_ordinal() noexcept { return ++query_ordinal_; }
  [[nodiscard]] uint64_t current_query_ordinal() const noexcept { return query_ordinal_; }

  /// \brief Start a planning generation, discarding the previous capture and decline.
  void begin_planning_attempt() noexcept
  {
    ++planning_generation_;
    captured_plan_.reset();
    decline_reason_ = sirius::transparent::decline_reason::none;
    gpu_rewrite_    = gpu_rewrite::none;
  }

  [[nodiscard]] uint64_t planning_generation() const noexcept { return planning_generation_; }

  /// \brief The pre-optimize hook edited DuckDB's plan in this planning attempt, so the CPU plan
  /// DuckDB builds from it is not the one DuckDB would have made alone.
  void mark_plan_rewritten() noexcept { gpu_rewrite_ = gpu_rewrite::applied; }
  [[nodiscard]] bool plan_rewritten() const noexcept
  {
    return gpu_rewrite_ == gpu_rewrite::applied;
  }

  /// \brief Sirius leaves a rewritten query to DuckDB, which plans the statement once more in the
  /// same planning attempt. Both optimizer hooks leave that second pass alone.
  void replan_for_cpu() noexcept { gpu_rewrite_ = gpu_rewrite::replanning_for_cpu; }
  [[nodiscard]] bool replanning_for_cpu() const noexcept
  {
    return gpu_rewrite_ == gpu_rewrite::replanning_for_cpu;
  }

  /// \brief A statement planned inside another one's planning attempt (`sirius_worker_describe`,
  /// in the outer statement's bind) goes through both optimizer hooks, which write that attempt.
  /// The inner statement starts with no rewrite mark and no capture, and the outer one has its
  /// own back afterwards.
  class nested_planning;

  /// \brief Current classification; provider_internal remains latched.
  [[nodiscard]] sirius::transparent::connection_provenance provenance() const noexcept
  {
    return provenance_;
  }
  void latch_provider_internal() noexcept
  {
    provenance_ = sirius::transparent::connection_provenance::provider_internal;
  }
  void mark_user_provenance() noexcept
  {
    if (provenance_ != sirius::transparent::connection_provenance::provider_internal) {
      provenance_ = sirius::transparent::connection_provenance::user;
    }
  }

  /// \brief Whether this planning generation has already classified the connection.
  [[nodiscard]] bool classified_this_attempt() const noexcept
  {
    return classified_generation_ == planning_generation_;
  }
  void mark_classified() noexcept { classified_generation_ = planning_generation_; }

  /// \brief Decline all remaining stages of this planning generation.
  void decline_attempt(sirius::transparent::decline_reason reason) noexcept
  {
    decline_reason_      = reason;
    declined_generation_ = planning_generation_;
  }
  [[nodiscard]] bool attempt_declined() const noexcept
  {
    return decline_reason_ != sirius::transparent::decline_reason::none &&
           declined_generation_ == planning_generation_;
  }
  [[nodiscard]] sirius::transparent::decline_reason attempt_decline_reason() const noexcept
  {
    return attempt_declined() ? decline_reason_ : sirius::transparent::decline_reason::none;
  }

  /// \brief Store the optimizer-hook capture, stamped with the current planning generation.
  void set_captured_plan(unique_ptr<LogicalOperator> plan)
  {
    captured_plan_       = std::move(plan);
    captured_generation_ = planning_generation_;
  }

  /// \brief Consume the capture iff it belongs to the CURRENT planning attempt;
  /// a stale capture (generation mismatch) is dropped and nullptr is returned,
  /// which sends OnFinalizePrepare down its existing replan-from-SQL path.
  unique_ptr<LogicalOperator> take_captured_plan_if_current()
  {
    if (!captured_plan_ || captured_generation_ != planning_generation_) {
      captured_plan_.reset();
      return nullptr;
    }
    return std::move(captured_plan_);
  }

  /// \brief Drop the capture without touching the generation (used by
  /// OnFinalizePrepare's not-taking-over early-outs).
  void clear_captured_plan() noexcept { captured_plan_.reset(); }

  void enter_internal_query() noexcept
  {
    internal_query_depth_.fetch_add(1, std::memory_order_relaxed);
  }
  void exit_internal_query() noexcept
  {
    internal_query_depth_.fetch_sub(1, std::memory_order_relaxed);
  }
  [[nodiscard]] bool is_internal_query_active() const noexcept
  {
    return internal_query_depth_.load(std::memory_order_relaxed) > 0;
  }

  void enter_cpu_fallback() noexcept
  {
    cpu_fallback_depth_.fetch_add(1, std::memory_order_relaxed);
  }
  void exit_cpu_fallback() noexcept { cpu_fallback_depth_.fetch_sub(1, std::memory_order_relaxed); }
  [[nodiscard]] bool is_cpu_fallback_active() const noexcept
  {
    return cpu_fallback_depth_.load(std::memory_order_relaxed) > 0;
  }

  /// \brief Monotonic id for window-keyed logging (colliding DuckDB connection
  /// objects across DatabaseInstances still get distinct ids).
  [[nodiscard]] uint64_t connection_id() const noexcept { return connection_id_; }

  /// The statement's connection when this is a Sirius internal connection, else null. Set
  /// before the internal connection runs anything, so IO threads may read it.
  void set_internal_outer(weak_ptr<ClientContext> outer) { internal_outer_ = std::move(outer); }
  [[nodiscard]] shared_ptr<ClientContext> internal_outer() const { return internal_outer_.lock(); }

 private:
  weak_ptr<ClientContext> internal_outer_;
  uint64_t planning_generation_   = 0;
  uint64_t captured_generation_   = 0;
  uint64_t declined_generation_   = 0;
  uint64_t classified_generation_ = ~uint64_t{0};  ///< sentinel: no attempt classified yet
  /// Optimizer-hook capture for the current planning attempt of THIS connection.
  unique_ptr<LogicalOperator> captured_plan_;
  sirius::transparent::connection_provenance provenance_ =
    sirius::transparent::connection_provenance::unclassified;
  sirius::transparent::decline_reason decline_reason_ = sirius::transparent::decline_reason::none;
  /// What the pre-optimize hook's GPU rewrites did to DuckDB's plan in this planning attempt.
  enum class gpu_rewrite : uint8_t {
    none,                ///< the plan is as DuckDB bound it
    applied,             ///< rewritten for the GPU, and DuckDB's CPU plan with it
    replanning_for_cpu,  ///< DuckDB is planning the statement again, without the rewrites
  };
  gpu_rewrite gpu_rewrite_ = gpu_rewrite::none;
  std::atomic<int> internal_query_depth_{0};
  std::atomic<int> cpu_fallback_depth_{0};
  sirius::exec::query_admission::permit pinned_update_guard_;
  /// The failed CPU replay's error and the query it belongs to. Written by a worker thread.
  struct cpu_replay_error {
    ErrorData error;
    string query;
  };
  std::mutex cpu_replay_error_mutex_;
  std::optional<cpu_replay_error> cpu_replay_error_;
  uint64_t connection_id_;
  uint64_t query_ordinal_ = 0;
};

class SiriusConnectionState::nested_planning {
 public:
  explicit nested_planning(SiriusConnectionState& state) noexcept
    : state_(state),
      rewrite_(std::exchange(state.gpu_rewrite_, gpu_rewrite::none)),
      captured_generation_(state.captured_generation_),
      captured_plan_(std::move(state.captured_plan_))
  {
  }
  ~nested_planning() noexcept
  {
    state_.gpu_rewrite_         = rewrite_;
    state_.captured_generation_ = captured_generation_;
    state_.captured_plan_       = std::move(captured_plan_);
  }
  nested_planning(nested_planning const&)            = delete;
  nested_planning& operator=(nested_planning const&) = delete;

 private:
  SiriusConnectionState& state_;
  gpu_rewrite rewrite_;
  uint64_t captured_generation_;
  unique_ptr<LogicalOperator> captured_plan_;
};

/// \brief Resolve the per-connection Sirius state, or nullptr when Sirius has
/// not registered on this connection.
shared_ptr<SiriusConnectionState> get_sirius_connection_state(ClientContext& context);
sirius::operator_params& session_operator_params(ClientContext& context);
std::shared_ptr<const sirius::operator_params> query_operator_options(ClientContext& context);

/// \brief Thrown by the health check when the Sirius runtime was latched
/// unavailable before this query touched it. An ExecutorException
/// (non-invalidating); entry points may fall a local query back to CPU on it,
/// but must never let the S3 branch rewrite it.
class SiriusRuntimeUnavailableException : public ExecutorException {
 public:
  explicit SiriusRuntimeUnavailableException(const string& msg) : ExecutorException(msg) {}
};

/// \brief Thrown when the execution-window BEGIN mutations failed: the shared
/// runtime was possibly part-mutated by THIS query and has been latched
/// unavailable. Entry points must rethrow it as-is — never CPU-fall-back
/// (unlike SiriusRuntimeUnavailableException above). Typed, so detection never
/// depends on message text.
class SiriusBeginWindowFailureException : public ExecutorException {
 public:
  explicit SiriusBeginWindowFailureException(const string& msg) : ExecutorException(msg) {}
};

/// \brief Manages the lifetime of the sirius_context within a DuckDB ClientContext.
class SiriusContext : public ClientContextState {
 public:
  struct transparent_execution_stats {
    uint64_t successful_rebinds = 0;
    uint64_t fallbacks          = 0;
    uint64_t executions         = 0;
    // GPU execution was attempted and failed at runtime, and the query completed
    // via DuckDB CPU fallback (same transaction). Distinct from `fallbacks`, which
    // counts plan-time (create_plan) fallbacks that never reached the GPU.
    uint64_t runtime_fallbacks = 0;
    // Statements Sirius rewrote before optimization and then did not run, at plan time or after a
    // GPU failure, for which the statement was planned again: the CPU ran DuckDB's own plan, not
    // the rewritten one.
    uint64_t fallback_replans = 0;
    // Subqueries the EXISTS MIN/MAX rewrite replaced in captured plans.
    uint64_t exists_minmax_rewrites = 0;
    // Pairs of equal joins computed once as a materialized CTE, in captured plans.
    uint64_t equal_join_shares = 0;
    // IN subqueries whose aggregates the outer query reuses, per captured plan.
    uint64_t subquery_aggregate_reuses = 0;
    // One count per declined planning attempt, including when gpu_execution is off.
    uint64_t provider_internal_skips          = 0;
    uint64_t hidden_catalog_skips             = 0;
    uint64_t classification_failures          = 0;
    uint64_t execution_rebuilds               = 0;
    uint64_t checkpoint_revalidation_failures = 0;
    uint64_t lease_held_at_replay             = 0;
    std::array<uint64_t, sirius::transparent::late_failure_cause_count> late_failures{};
    std::array<uint64_t, sirius::transparent::late_failure_cause_count> late_replays{};
    std::array<uint64_t, 6> late_failure_no_replay{};
    uint64_t late_replay_not_read_only  = 0;
    uint64_t discarded_speculative_work = 0;
    uint64_t window_tasks_started       = 0;
  };

  SiriusContext();
  ~SiriusContext() noexcept override;

  // Non-copyable and non-movable
  SiriusContext(const SiriusContext&)            = delete;
  SiriusContext& operator=(const SiriusContext&) = delete;
  SiriusContext(SiriusContext&&)                 = delete;
  SiriusContext& operator=(SiriusContext&&)      = delete;

  /// \brief Called at the beginning of a query execution. Logs the SQL for log-analysis
  /// correlation; the execution windows make every other shared mutation.
  /// \param context The client context.
  void QueryBegin(ClientContext& context) final;

  /// \brief Called at the end of a query execution. Releases nothing; slot
  /// ownership is scope-bound (AdmittedQuery, ActiveQuery, or the maintenance SlotGuard).
  void QueryEnd() final;

  /// \brief Called at the end of a query execution with context: the statement no longer
  /// holds its gateway number.
  /// \param context The client context.
  void QueryEnd(ClientContext& context) final;

  /// \brief Called at the end of a query execution with context and error data. A statement
  /// that failed while it holds its gateway number fails that query on every worker.
  /// \param context The client context.
  /// \param error Optional error data.
  void QueryEnd(ClientContext& context, optional_ptr<ErrorData> error) final;

  /// \brief Must return true for OnFinalizePrepare to be called by DuckDB.
  bool CanRequestRebind() final { return true; }

  /// \brief Called after physical plan generation, before execution.
  /// Replaces the DuckDB physical plan with a Sirius GPU plan when possible.
  RebindQueryInfo OnFinalizePrepare(ClientContext& context,
                                    PreparedStatementData& prepared_statement,
                                    PreparedStatementMode mode) final;

  /// \brief Called on each execute of a reusable prepared statement. Requests a
  /// rebind for Sirius-backed plans so GPU eligibility is re-decided with current
  /// stats.
  RebindQueryInfo OnRebindPreparedStatement(ClientContext& context,
                                            BindPreparedStatementCallbackInfo& info,
                                            RebindQueryInfo current_rebind) final;

  /// \brief Initialize the Sirius context with the given configuration.
  void initialize(const sirius::parsed_sirius_config& config);

  /// \brief Initialize the Sirius context with the user's configuration: it is resolved against
  /// this machine (sirius::create_sirius_config).
  void initialize(const sirius::config::user_config& config);

  /**
   * @brief Suppress QueryBegin/QueryEnd side-effects for internal DuckDB connections.
   *
   * Some code paths (e.g. internal metadata lookups, the transparent replan)
   * must run nested planning or open a second Connection while a query is in
   * flight. The guard marks the TARGET connection's per-connection state so
   * that connection's lifecycle callbacks and optimizer hooks become no-ops;
   * unrelated connections are not affected (the old SiriusContext-wide depth
   * let one connection's guard silently disable every other connection's
   * lifecycle). The depth counter allows nesting. Resolving no per-connection
   * state (Sirius not registered) makes the guard a no-op.
   */
  struct InternalQueryGuard {
    /// Check the owning execution window before DuckDB starts a database transaction.
    static void before_transaction_start(ClientContext& outer,
                                         AttachedDatabase const& database,
                                         bool read_only);
    explicit InternalQueryGuard(ClientContext& context) noexcept
      : state_(get_sirius_connection_state(context))
    {
      if (state_) { state_->enter_internal_query(); }
    }
    ~InternalQueryGuard() noexcept
    {
      if (state_) { state_->exit_internal_query(); }
    }
    InternalQueryGuard(const InternalQueryGuard&)            = delete;
    InternalQueryGuard& operator=(const InternalQueryGuard&) = delete;

   private:
    shared_ptr<SiriusConnectionState> state_;
  };

  /// Framework-owned Sirius-internal DuckDB connection. Its transaction is explicitly
  /// read-only, and InternalQueryGuard remains active for the connection's entire lifetime.
  struct internal_connection {
    internal_connection(internal_connection&&) noexcept;
    internal_connection& operator=(internal_connection&&) noexcept;
    ~internal_connection() noexcept;
    internal_connection(const internal_connection&)            = delete;
    internal_connection& operator=(const internal_connection&) = delete;

    unique_ptr<QueryResult> Query(const string& sql);
    unique_ptr<QueryResult> Submit(const string& sql);
    /// Runs @p read with this connection's context, in its transaction: a catalog lookup made
    /// there sees what the connection's queries see. An exception from @p read, whatever its
    /// type, invalidates that transaction, so a caller that goes on to query should have
    /// @p read report failure by other means.
    void read_catalog(const std::function<void(ClientContext&)>& read);

   private:
    struct implementation;
    explicit internal_connection(unique_ptr<implementation> impl) noexcept;
    unique_ptr<implementation> impl_;
    friend class SiriusContext;
  };

  [[nodiscard]] static internal_connection open_internal_connection(ClientContext& outer);

  // Installed and cleared with no replay in flight; only invoked by the internal test option.
  // Set before a test starts its workers; reset only after they have joined.
  std::function<void(ClientContext&, std::string_view, uint64_t)>
    native_checkpoint_hook_for_testing;
  void observe_native_checkpoint_for_testing(ClientContext& context,
                                             std::string_view phase,
                                             uint64_t iteration = 0);
  // May throw to exercise rollback after repository registration, before creator registration.
  std::function<void(sirius::query_id_t)> window_repository_hook_for_testing;
  std::function<void()> cpu_replay_hook_for_testing;
  std::function<void()> cpu_replay_query_hook_for_testing;
  void before_cpu_replay_for_testing(ClientContext& context);

  /// \brief Whether the given connection is inside an internal-query bracket.
  [[nodiscard]] static bool is_internal_query_active(ClientContext& context) noexcept;

  /**
   * @brief RAII guard marking a CPU-fallback replay of a failed GPU query.
   *
   * Narrower than InternalQueryGuard: it fires ONLY around the CPU-fallback
   * replay, and is read ONLY by the sirius_httpfs s3:// open guard, which must
   * refuse serving s3:// data to a CPU plan. Binds to the TARGET executing
   * connection's state (the explicit fallback path replays on a different
   * Connection than the one that issued the query).
   */
  struct CpuFallbackGuard {
    explicit CpuFallbackGuard(ClientContext& context) noexcept
      : state_(get_sirius_connection_state(context))
    {
      if (state_) { state_->enter_cpu_fallback(); }
    }
    ~CpuFallbackGuard() noexcept
    {
      if (state_) { state_->exit_cpu_fallback(); }
    }
    CpuFallbackGuard(const CpuFallbackGuard&)            = delete;
    CpuFallbackGuard& operator=(const CpuFallbackGuard&) = delete;

   private:
    shared_ptr<SiriusConnectionState> state_;
  };

  /// \brief Health of the shared Sirius runtime. Set to UNAVAILABLE when a
  /// fatal CUDA failure is reported or a mandatory per-query cleanup step fails:
  /// the shared device or scan/task/repository state can no longer be trusted, so every later
  /// attempt to enter a Sirius execution or plan-generation window gets a stable,
  /// session-preserving error (never INTERNAL/FATAL — those would invalidate the whole
  /// DatabaseInstance and defeat "CPU queries continue"). CPU / non-Sirius
  /// paths never consult this.
  enum class runtime_health : uint8_t { OK, UNAVAILABLE };
  [[nodiscard]] runtime_health get_runtime_health() const noexcept
  {
    return (runtime_unavailable_.load(std::memory_order_acquire) ||
            query_lifecycle_.runtime_failed())
             ? runtime_health::UNAVAILABLE
             : runtime_health::OK;
  }
  void mark_runtime_unavailable() noexcept
  {
    runtime_unavailable_.store(true, std::memory_order_release);
  }
  /// \brief Throw the stable runtime-unavailable error (non-invalidating).
  [[noreturn]] void throw_runtime_unavailable() const;

  /**
   * @brief Scoped planning or maintenance admission, without holding a mutex
   * across the work. Planning is shared; maintenance excludes resource users.
   */
  class SlotGuard {
   public:
    /// @p context is the acquiring connection: a cancellation that arrived
    /// while waiting is polled promptly and checked before admission.
    SlotGuard(SiriusContext& ctx,
              ClientContext& context,
              sirius::exec::query_admission::access kind);
    ~SlotGuard() noexcept;
    SlotGuard(const SlotGuard&)            = delete;
    SlotGuard& operator=(const SlotGuard&) = delete;

   private:
    sirius::exec::query_admission::permit permit_;
  };

 private:
  struct WindowRegistration;

 public:
  class ActiveQuery;
  class StandaloneQueryScope;

  /// A successful retirement. Cleanup failures propagate as exceptions and produce no outcome.
  class RetiredQuery {
   public:
    struct lease_release_result {
      std::size_t keys_released;
    };
    [[nodiscard]] lease_release_result lease_release() const noexcept { return release_; }
    [[nodiscard]] const std::optional<sirius::transparent::failure_cause>& failure() const& noexcept
    {
      return failure_;
    }
    [[nodiscard]] std::optional<sirius::transparent::failure_cause> failure() && noexcept
    {
      return std::move(failure_);
    }

   private:
    friend class ActiveQuery;
    RetiredQuery(std::size_t keys, std::optional<sirius::transparent::failure_cause> failure)
      : release_{keys}, failure_(std::move(failure))
    {
    }
    lease_release_result release_;
    std::optional<sirius::transparent::failure_cause> failure_;
  };

  /// Acquire can block. An unopened permit counts as an active query, blocks maintenance
  /// (including pin_table), and delays shutdown's unbounded wait for idle. No thread polls the
  /// predicate while the permit is parked. Open, transfer, or release it promptly, before
  /// waiting for capacity whose release depends on this owner. Transfer requires exclusive access.
  class AdmittedQuery {
   public:
    /// The runtime and callback captures must outlive retirement. Admission, execution and
    /// scan workers can poll on different threads, including concurrently. The predicate
    /// must be thread-safe, nonblocking and nonthrowing.
    [[nodiscard]] static AdmittedQuery acquire(SiriusContext& runtime,
                                               std::function<bool()> interrupted = {});
    AdmittedQuery(AdmittedQuery&&) noexcept = default;
    [[nodiscard]] ActiveQuery open(std::string_view label) &&;

   private:
    friend class StandaloneQueryScope;
    AdmittedQuery(SiriusContext& runtime,
                  sirius::exec::query_admission::permit permit,
                  std::function<bool()> interrupted)
      : runtime_(runtime), permit_(std::move(permit)), interrupted_(std::move(interrupted))
    {
    }
    ActiveQuery open(std::string_view label, ClientContext* host) &&;
    SiriusContext& runtime_;
    sirius::exec::query_admission::permit permit_;
    std::function<bool()> interrupted_;
  };

  /// Owns a registered execution until finish or the noexcept unwind backstop. Workers can
  /// call query_id and report_failure concurrently while ownership is stable. Synchronize
  /// handoff to a new owner and join those callers before moving, finishing or destroying it.
  class ActiveQuery {
   public:
    ActiveQuery(ActiveQuery&&) noexcept;
    ~ActiveQuery() noexcept;
    [[nodiscard]] sirius::query_id_t query_id() const;
    /// The first terminal result wins. Every fatal device error still affects runtime health.
    void report_failure(std::exception_ptr error) const;
    RetiredQuery finish() &&;

   private:
    friend class AdmittedQuery;
    friend class StandaloneQueryScope;
    friend class ::sirius::sirius_engine;
    SiriusContext& runtime() const;
    explicit ActiveQuery(std::unique_ptr<WindowRegistration> registration) noexcept;
    WindowRegistration& registration() const;
    std::unique_ptr<WindowRegistration> registration_;
  };

  /// DuckDB supplies the connection association and query settings to the same opening path.
  class StandaloneQueryScope : private ActiveQuery {
   public:
    StandaloneQueryScope(
      SiriusContext& ctx,
      ClientContext& context,
      std::string_view label,
      sirius::exec::query_admission::access kind = sirius::exec::query_admission::access::query);
    StandaloneQueryScope(StandaloneQueryScope&&) = delete;
    using ActiveQuery::finish;
    using ActiveQuery::query_id;
    using ActiveQuery::report_failure;
    [[nodiscard]] bool non_rollbackable_state() const;
    [[nodiscard]] std::shared_ptr<sirius::transparent::test_injections const> injections() const;
    /// Snapshot for recording failure telemetry even when the subsequent cleanup throws.
    [[nodiscard]] sirius::transparent::failure_cause failure() const;
  };

  /// \brief Log host and GPU memory pool stats (allocated, peak, and
  ///        tier-specific capacity fields) at a labeled tag — used for
  ///        verifying that allocations return to baseline after each query.
  void log_pool_stats(std::string_view tag) const;

  [[nodiscard]] const sirius::accel::device_topology& get_hw_topology() const noexcept
  {
    return config_.get_hw_topology();
  }

  /// \brief Get the memory reservation manager.
  [[nodiscard]] sirius::accel::reservation_manager& get_memory_manager();
  [[nodiscard]] const sirius::accel::reservation_manager& get_memory_manager() const;

  /// \brief The data repository manager owned by @p query_id's query
  /// \return The manager, or nullptr
  [[nodiscard]] sirius::data::data_repository_manager_registry::manager_ptr
  get_data_repository_manager(sirius::query_id_t query_id) const;

  /// \brief The registry itself, for subsystems that hold a long-lived binding to it.
  [[nodiscard]] sirius::data::data_repository_manager_registry& get_data_repository_registry();

  enum class query_retirement_mode { completed, cancelled };

  /// Close publication, stop scan producers, and settle this query's asynchronous work.
  /// Completed queries validate empty queues; cancelled queries discard queued work.
  /// Called by the query owner, never by a worker holding one of the query's leases.
  /// Keeps the plan and registries owned until the execution window releases them.
  void retire_query_work(sirius::query_id_t query_id, query_retirement_mode mode);

  /// \brief The per-query registry used by runtime components and diagnostics.
  [[nodiscard]] sirius::exec::query_lifecycle_registry& get_query_lifecycle_registry() noexcept
  {
    return query_lifecycle_;
  }

  [[nodiscard]] sirius::pipeline::task_scheduler& get_task_scheduler();
  [[nodiscard]] const sirius::pipeline::task_scheduler& get_task_scheduler() const;

  /// \brief Get the downgrade executor for a specific memory space.
  [[nodiscard]] sirius::parallel::downgrade_executor& get_downgrade_executor(
    sirius::accel::memory_space_id space_id);
  [[nodiscard]] const sirius::parallel::downgrade_executor& get_downgrade_executor(
    sirius::accel::memory_space_id space_id) const;

  /// \brief Get all downgrade executors.
  [[nodiscard]] const std::vector<std::unique_ptr<sirius::parallel::downgrade_executor>>&
  get_downgrade_executors() const;

  [[nodiscard]] sirius::creator::task_creator& get_task_creator();
  [[nodiscard]] const sirius::creator::task_creator& get_task_creator() const;

  /// \brief Start a query with its pipelines.
  /// \param pipelines The ordered pipelines for the query.
  /// \param handler The query's completion signal, owned by its sirius_engine. Stamped onto
  ///        every pipeline's task global state so tasks can report without any shared
  ///        "current query" handler.
  /// \return The constructed query. Ownership belongs to the caller (sirius_engine): the query
  ///         is an index over that engine's plan, so outliving the plan would leave its cached
  ///         operator pointers dangling for no benefit.
  [[nodiscard]] duckdb::shared_ptr<sirius::planner::query> create_query(
    std::vector<std::shared_ptr<sirius::pipeline::sirius_pipeline>> pipelines,
    sirius::query_id_t query_id,
    std::shared_ptr<sirius::pipeline::completion_handler> handler,
    std::function<bool()> interrupted = {});

  /// \brief Get the current Sirius configuration (const).
  [[nodiscard]] const sirius::sirius_config& get_config() const noexcept { return config_; }

  /// \brief Get the current Sirius configuration (mutable, e.g. for SET command callbacks).
  [[nodiscard]] sirius::sirius_config& get_config() noexcept { return config_; }

  /// \brief The device backend the runtime was initialized with.
  [[nodiscard]] const sirius::accel::device_backend& get_device_backend() const
  {
    throw_if_not_initialized();
    return *device_backend_;
  }

  /// \brief The statements Sirius intercepted and left to DuckDB (`sirius_fallback_log()`).
  [[nodiscard]] sirius::transparent::fallback_log& get_fallback_log() noexcept
  {
    return fallback_log_;
  }

  /// \brief Whether the Sirius context has been initialized (config loaded, devices ready).
  [[nodiscard]] bool is_initialized() const noexcept { return is_initialized_; }

  /// \brief Whether the shared query lifecycle slot is currently held by any connection.
  [[nodiscard]] sirius::exec::query_admission::counts admission_counts() const
  {
    return admission_.snapshot();
  }
  [[nodiscard]] bool is_query_lifecycle_active() const noexcept;

  /// \brief Snapshot counters for transparent execution observability.
  [[nodiscard]] transparent_execution_stats get_transparent_execution_stats() const noexcept;

  /// \brief Record a successful transparent rebind to Sirius.
  void record_transparent_rebind_success() noexcept;

  /// \brief Record a transparent fallback back to DuckDB.
  void record_transparent_fallback() noexcept;

  /// \brief Record that a transparently rebound query actually executed through Sirius.
  void record_transparent_execution() noexcept;

  /// \brief Record that a GPU execution failed at runtime and the query completed
  /// via DuckDB CPU fallback (same transaction).
  void record_transparent_runtime_fallback() noexcept;

  /// \brief Record a rewritten statement that Sirius did not run and that was planned again
  /// for the CPU, without Sirius's pre-optimize rewrites.
  void record_transparent_fallback_replan() noexcept;

  /// \brief Record @p count subqueries replaced by the EXISTS MIN/MAX rewrite.
  void record_exists_minmax_rewrites(uint64_t count) noexcept;

  /// \brief Record @p count pairs of equal joins computed once, as a materialized CTE.
  void record_equal_join_shares(uint64_t count) noexcept;
  /// \brief Record @p count IN subqueries whose aggregates the outer query reuses.
  void record_subquery_aggregate_reuses(uint64_t count) noexcept;

  /// \brief Record rebuilding a Sirius plan inside an execution window.
  void record_transparent_execution_rebuild() noexcept;
  void record_checkpoint_revalidation_failure() noexcept;
  void record_lease_held_at_replay() noexcept;

  /// \brief Record a planning attempt declined before the gpu_execution gate.
  void record_transparent_decline(sirius::transparent::decline_reason reason) noexcept;
  std::shared_ptr<sirius::pipeline::completion_handler> window_completion(
    sirius::query_id_t id) const;
  void record_late_failure(sirius::transparent::late_failure_cause cause) noexcept;
  void record_late_replay(sirius::transparent::late_failure_cause cause, bool read_only) noexcept;
  void record_late_refusal(sirius::transparent::late_failure_condition condition) noexcept;
  std::shared_ptr<std::atomic<uint64_t>> window_task_counter() const
  {
    return window_tasks_started_;
  }

  /// Shared event source for planning, pinning, and execution observations.
  [[nodiscard]] sirius::event::query_event_publisher& get_event_publisher() const noexcept
  {
    return *event_publisher_;
  }

 private:
  void throw_if_not_initialized() const;
  /// Acquire the slot. Errors on same-thread reacquire — a nested acquire on
  /// one thread would otherwise be a silent permanent wait. After acquiring
  /// (and before returning) re-checks BOTH runtime health and the acquiring
  /// connection's cancellation: a cancelled waiter never late-enters the
  /// window (it releases and throws instead of running any shared mutation).
  sirius::exec::query_admission::permit acquire_query_lifecycle_slot(
    ClientContext* context, sirius::exec::query_admission::access kind);
  sirius::exec::query_admission::permit acquire_window_permit(
    sirius::exec::query_admission::access kind,
    const std::function<bool()>& interrupted,
    const sirius::exec::query_admission::permit* writer = nullptr);
  /// Retire work and release query state inside the held admission permit; may throw. Only the
  /// mandatory steps (query/drain/repositories/task resets) can throw out of it — logging inside
  /// is best-effort and never abort the remaining steps. @p query_id selects
  /// which query's repositories to drop;
  /// @p end_tag keys the pool-stats log line to the window.
  [[nodiscard]] std::size_t run_mandatory_cleanup(sirius::query_id_t query_id,
                                                  std::string_view end_tag,
                                                  bool inject_failure = false);
  /// Release creator state, plan and repositories after work retirement.
  /// A failure stops release; remaining owners stay registered for the shutdown backstop.
  std::size_t release_query_state(sirius::query_id_t query_id, bool inject_failure);
  /// Roll back a partially opened lifecycle gate or retire an unfinished active window.
  /// Attempts mandatory cleanup once and marks the runtime unavailable on failure.
  void run_mandatory_cleanup_backstop(sirius::query_id_t query_id,
                                      std::string_view end_tag) noexcept;

  /// \brief Best-effort per-query teardown for latched-unavailable paths, where no later
  /// window will run cleanup. Retires work without retrying a partially failed release;
  /// remaining resources stay owned until shutdown.
  void drop_query_runtime_state_best_effort(sirius::query_id_t query_id) noexcept;

  mutable std::mutex mutex_;
  sirius::exec::query_admission admission_;
  // See runtime_health: latched when a mandatory cleanup step fails.
  std::atomic<bool> runtime_unavailable_{false};
  void release_resources() noexcept;
  bool is_initialized_ = false;
  sirius::sirius_config config_;
  std::unique_ptr<sirius::accel::device_backend> device_backend_;
  sirius::transparent::fallback_log fallback_log_;
  std::unique_ptr<sirius::accel::reservation_manager> memory_manager_;
  // Single source of truth for the device<->NUMA hardware topology, scoped to the memory
  // manager's reserved device/HOST spaces. Shared by shared_ptr copy with the downgrade executors
  // and task_creator so every NUMA-aware routing decision reads one consistent index. Owns a copy
  // of the topology and holds no device resources, so teardown order is unconstrained.
  std::shared_ptr<const sirius::memory::topology_index> topology_index_;
  /// One data repository manager per in-flight query, keyed by query_id.
  sirius::data::data_repository_manager_registry data_repository_registry_;
  /// Observes where a query is in its execution.  Declared before the creator
  /// and scheduler that report into it so it outlives them on teardown.
  std::shared_ptr<sirius::event::query_event_publisher> query_event_publisher_;
  /// Per-query "may work still be enqueued?" gate, consulted by every enqueue point in the
  /// engine. Opened at window begin, quiesced at the top of the query's cleanup so the drains
  /// below it cannot be outrun by a completion callback, and closed once they finish. Declared
  /// before the subsystems that hold a pointer to it so it is destroyed after them.
  sirius::exec::query_lifecycle_registry query_lifecycle_;
  // The creator and downgrade executors borrow this scheduler. release_resources()
  // stops and destroys them before resetting the scheduler. Member declaration order
  // preserves that lifetime relationship during destruction as well.
  std::unique_ptr<sirius::pipeline::task_scheduler> task_scheduler_;
  std::vector<std::unique_ptr<sirius::parallel::downgrade_executor>> downgrade_executors_;
  std::unique_ptr<sirius::creator::task_creator> task_creator_;

  std::shared_ptr<sirius::event::query_event_publisher> event_publisher_{
    std::make_shared<sirius::event::query_event_publisher>()};
  std::atomic<uint64_t> transparent_rebind_success_count_{0};
  std::atomic<uint64_t> transparent_fallback_count_{0};
  std::atomic<uint64_t> transparent_execution_count_{0};
  std::atomic<uint64_t> transparent_runtime_fallback_count_{0};
  std::atomic<uint64_t> transparent_fallback_replan_count_{0};
  std::atomic<uint64_t> exists_minmax_rewrite_count_{0};
  std::atomic<uint64_t> equal_join_share_count_{0};
  std::atomic<uint64_t> subquery_aggregate_reuse_count_{0};
  std::atomic<uint64_t> transparent_provider_internal_skip_count_{0};
  std::atomic<uint64_t> transparent_hidden_catalog_skip_count_{0};
  // Each admitted window borrows its outer context until that scope releases.
  // The window mutex protects associations across concurrent connections.
  struct active_execution_window {
    ClientContext const* outer;
    sirius::query_id_t query_id;
    bool internal_start_read_only;  // Test mode, captured once before window entry.
  };
  mutable std::mutex window_completions_mutex_;
  std::unordered_map<uint64_t, active_execution_window> active_windows_;
  std::map<uint64_t, std::shared_ptr<sirius::pipeline::completion_handler>> window_completions_;
  std::array<std::atomic<uint64_t>, sirius::transparent::late_failure_cause_count> late_failures_{};
  std::array<std::atomic<uint64_t>, sirius::transparent::late_failure_cause_count> late_replays_{};
  std::array<std::atomic<uint64_t>, 6> late_failure_no_replay_{};
  std::atomic<uint64_t> late_replay_not_read_only_{0};
  std::atomic<uint64_t> discarded_speculative_work_{0};
  std::shared_ptr<std::atomic<uint64_t>> window_tasks_started_ =
    std::make_shared<std::atomic<uint64_t>>(0);
  std::atomic<uint64_t> transparent_classification_failure_count_{0};
  std::atomic<uint64_t> transparent_execution_rebuild_count_{0};
  std::atomic<uint64_t> checkpoint_revalidation_failure_count_{0};
  std::atomic<uint64_t> lease_held_at_replay_count_{0};
};

/// Installs the sink selected by `Config::LOG_BACKEND` (with `Config::LOG_*`).
///
/// `spdlog` and `noop` install unconditionally; `duckdb` needs `db` and, given a
/// null `db`, defers (leaves the current sink) so a caller without one yet can
/// still select it. An unknown backend throws only when `db` is non-null, so the
/// null (best-effort) path never throws.
void install_configured_log_sink(DatabaseInstance* db);

/// Makes a Sirius load all-or-nothing for the process-wide logging state. It holds
/// `Config::logging_mutex` for the whole load, so loads and logging settings (`SET sirius_log_*`,
/// the FFI) cannot interleave with it, and a load that is not committed restores the log sink and
/// `Config::LOG_*` values it found.
class logging_load_transaction {
 public:
  logging_load_transaction();
  ~logging_load_transaction();
  logging_load_transaction(logging_load_transaction const&)            = delete;
  logging_load_transaction& operator=(logging_load_transaction const&) = delete;

  void commit() noexcept { committed_ = true; }

 private:
  std::unique_lock<std::recursive_mutex> log_lock_;
  std::shared_ptr<sirius::log::sink> previous_sink_;
  std::string previous_backend_;
  std::string previous_dir_;
  std::string previous_level_;
  bool committed_ = false;
};

/// todo(amin): when duckdb is updated, we need to enable OnExtensionLoaded to support sirius
/// extensions
class SiriusContextExtensionCallback : public ExtensionCallback {
 public:
  /// Installs the configured log sink for @p db before reading sirius.yaml, so the duckdb
  /// backend also captures configuration and initialization messages. Without a database the
  /// duckdb backend leaves the current sink in place.
  explicit SiriusContextExtensionCallback(DatabaseInstance* db = nullptr);

  /// Finish runtime initialization after process-wide setup that must precede
  /// the first NVTX/runtime-initialization call.
  void initialize_context();

  [[nodiscard]] bool is_disabled() const noexcept { return disabled_; }

  /// \brief Called when a new connection is opened.
  /// \param context The client context.
  void OnConnectionOpened(ClientContext& context) final;

  /// \brief Called when a connection is closed.
  /// \param context The client context.
  void OnConnectionClosed(ClientContext& context) final;

  /// \brief Called when an extension is loaded.
  /// \param db The database instance.
  /// \param name The name of the loaded extension.
  void OnExtensionLoaded(DatabaseInstance& db, const string& name) final;

  void OnBeginExtensionLoad(DatabaseInstance& db, const string& name) final;

  //! Called after an extension fails to load loading
  void OnExtensionLoadFail(DatabaseInstance& db, const string& name, const ErrorData& error) final;

  /// Defaults for DuckDB options. Active contexts supply resolved values; when
  /// Sirius is disabled, registration uses hardware-independent defaults.
  [[nodiscard]] const sirius::operator_params& get_operator_defaults() const noexcept
  {
    return context_ ? context_->get_config().get_operator_params() : config_.get_operator_params();
  }

 private:
  void read_config_file_if_exists();

  bool disabled_{false};
  sirius::parsed_sirius_config config_;
  duckdb::shared_ptr<SiriusContext> context_;
};

/// \brief Read the per-session `enable_duckdb_fallback` setting (default true).
///
/// Gates both plan-time and runtime fallback from GPU to DuckDB CPU. Set per
/// connection via `SET enable_duckdb_fallback = ...`.
bool duckdb_fallback_enabled(ClientContext& context);

/// \brief Read the per-session `like_swar_fastpath` setting (default true).
bool like_swar_fastpath_enabled(ClientContext& context);

/// \brief One operator option as `query_operator_options` resolves it for \p context, read
/// without creating the session's overrides.
///
/// The overrides snapshot the global configuration, so creating them stops the session from seeing
/// later changes to it. Code that runs for every statement, such as the optimizer extension, reads
/// its options through here. nullopt when Sirius has no runtime on the connection. Not for
/// `like_swar_fastpath`, which `query_operator_options` takes from its own setting.
template <typename T>
[[nodiscard]] std::optional<T> current_operator_option(ClientContext& context,
                                                       T sirius::operator_params::* option)
{
  auto const state = get_sirius_connection_state(context);
  if (state && state->execution_options) { return (*state->execution_options).*option; }
  if (state && state->operator_overrides) { return (*state->operator_overrides).*option; }
  auto const runtime = context.registered_state
                         ? context.registered_state->Get<SiriusContext>("sirius_state")
                         : nullptr;
  if (!runtime) { return std::nullopt; }
  return runtime->get_config().get_operator_params().*option;
}

/// \brief Print the "GPU execution failed, falling back to DuckDB" banner with the GPU error.
///
/// Written to stdout in red (ANSI) when stdout is a TTY, plain text otherwise so
/// piped/redirected output is not corrupted. Shared by the transparent runtime
/// fallback and the explicit gpu_execution() CALL path so the message stays in sync.
/// Newlines in the reason are flattened so the banner keeps a fixed shape.
void print_cpu_fallback_banner(std::string_view reason);

}  // namespace duckdb
