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

#include "transparent/physical_sirius_execution.hpp"

#include "log/logging.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "sirius_context.hpp"
#include "sirius_interface.hpp"
#include "transparent/fallback_log.hpp"
#include "transparent/sirius_optimizer_extension.hpp"
#include "util/duckdb_error_message.hpp"

#include <duckdb/common/enums/statement_type.hpp>
#include <duckdb/execution/executor.hpp>
#include <duckdb/execution/operator/helper/physical_result_collector.hpp>
#include <duckdb/execution/operator/helper/physical_result_sink.hpp>
#include <duckdb/execution/physical_plan_generator.hpp>
#include <duckdb/main/buffered_data/batched_buffered_data.hpp>
#include <duckdb/main/buffered_data/simple_buffered_data.hpp>
#include <duckdb/main/client_config.hpp>
#include <duckdb/main/client_context.hpp>
#include <duckdb/main/prepared_statement_data.hpp>
#include <duckdb/main/query_result.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/planner.hpp>

#include <optional>

namespace sirius::transparent {

// A settled result and the scan that drains it. The scan pins the blocks behind
// the chunk it last returned; as the last member, it releases them before the
// collection is destroyed.
struct materialized_result {
  explicit materialized_result(duckdb::unique_ptr<duckdb::QueryResult> settled)
    : query_result(std::move(settled)), collection(query_result->Collection())
  {
    collection.InitializeScan(scan, duckdb::ColumnDataScanProperties::ALLOW_ZERO_COPY);
  }

  duckdb::unique_ptr<duckdb::QueryResult> query_result;
  duckdb::ColumnDataCollection& collection;
  duckdb::ColumnDataScanState scan;
};

// ---------------------------------------------------------------------------
// Global source state — owns the sirius_interface and the materialized result.
// ---------------------------------------------------------------------------
struct SiriusGlobalSourceState : public duckdb::GlobalSourceState {
  duckdb::unique_ptr<sirius::sirius_interface> iface;
  // Empty until the query has run, on the GPU or as a CPU replay.
  std::optional<materialized_result> result;
  duckdb::SiriusContext* sirius_context = nullptr;
  bool finished                         = false;
  // The CPU plan built for this fallback when the stashed one came from a rewritten logical plan
  // (see plan_without_rewrites). Declared before the executor that runs it, so it outlives it.
  duckdb::shared_ptr<duckdb::PreparedStatementData> cpu_replanned;
  // Private executor for the CPU fallback plan (see run_cpu_fallback_plan). Kept
  // alive here so the materialized result's backing pipelines outlive GetData.
  duckdb::unique_ptr<duckdb::Executor> cpu_executor;

  duckdb::idx_t MaxThreads() override { return 1; }
};

// Run a stored DuckDB CPU plan on a private Executor. Reusing the outer query's
// ClientContext (not a fresh Connection) keeps it on the same transaction and MVCC
// snapshot, including this transaction's uncommitted writes. Returns a materialized
// result; throws if the CPU plan itself fails.
// DuckDB v2 shares cancellation state between executors, but not their errors:
// the outer query can report Interrupted before receiving the nested error (#2145).
// The nested error is recorded on the connection, whose QueryEnd reports it instead.
duckdb::unique_ptr<duckdb::QueryResult> run_cpu_fallback_plan(
  duckdb::ClientContext& client,
  duckdb::PreparedStatementData& cpu_prepared,
  duckdb::unique_ptr<duckdb::Executor>& out_executor)
{
  auto collector = duckdb::PhysicalResultCollector::GetResultCollector(client, cpu_prepared);
  D_ASSERT(collector->type == duckdb::PhysicalOperatorType::RESULT_COLLECTOR);
  auto& sink = collector->Cast<duckdb::PhysicalResultSink>();
  duckdb::ResultFormatContext format_context{
    cpu_prepared.types, cpu_prepared.names, client.GetClientProperties(), sink.ordering};
  // Decide retention before scheduling so nested producers never wait on the
  // outer query to consume their result.
  duckdb::shared_ptr<duckdb::BufferedData> buffer;
  if (sink.ordering == duckdb::ResultOrdering::BATCH_INDEX_ORDERED) {
    buffer = duckdb::make_shared_ptr<duckdb::BatchedBufferedData>(
      client, duckdb::ResultLifetime::RETAINED, std::move(format_context), nullptr);
  } else {
    buffer = duckdb::make_shared_ptr<duckdb::SimpleBufferedData>(
      client, duckdb::ResultLifetime::RETAINED, std::move(format_context), nullptr);
  }
  sink.SetResultBuffer(buffer);

  // Suppress profiling for the nested run: it shares the context's single
  // QueryProfiler with the outer query, so letting it re-initialize would corrupt
  // the outer profile. No-op when profiling is already off. Restored on every path.
  auto& client_config              = duckdb::ClientConfig::GetConfig(client);
  const bool saved_enable_profiler = client_config.enable_profiler;
  client_config.enable_profiler    = false;

  out_executor   = duckdb::make_uniq<duckdb::Executor>(client);
  auto& executor = *out_executor;
  try {
    executor.SetResultBuffer(buffer);
    executor.Initialize(std::move(collector));
    duckdb::QueryResultState exec_result;
    while (!duckdb::IsTerminal(exec_result = executor.ExecuteTask())) {
      if (exec_result == duckdb::QueryResultState::BLOCKED) { executor.WaitForTask(); }
    }
    if (executor.HasError()) { executor.ThrowException(); }
    auto result = executor.GetResult();
    // Pipeline completion precedes task destruction. Drain workers before the
    // private executor can be released, as DuckDB does in query cleanup.
    executor.CancelTasks();
    client_config.enable_profiler = saved_enable_profiler;
    return result;
  } catch (...) {
    // Record the error before this task ends: DuckDB drains it before QueryEnd reads it.
    if (executor.HasError()) {
      try {
        if (auto state = duckdb::get_sirius_connection_state(client)) {
          state->record_cpu_replay_error(executor.GetError(), client.GetCurrentQuery());
        }
      } catch (...) {
        // Recording is best effort; the replay's error still propagates below.
      }
    }
    // Drain any still-registered tasks before the executor is destroyed
    // (~Executor asserts executor_tasks == 0), then restore profiling.
    executor.CancelTasks();
    client_config.enable_profiler = saved_enable_profiler;
    throw;
  }
}

// DuckDB's own CPU plan of @p sql, for a fallback whose stashed plan was built from a logical
// plan the pre-optimize hook had rewritten for the GPU. The internal-query guard keeps that hook
// out, so the plan has none of its rewrites. It also lacks the Parquet footer statistics the hook
// gives every other plan, with GPU execution on or off.
//
// Returns null when @p sql cannot stand in for the statement: it is not one plain SELECT (an
// EXECUTE of a prepared statement, for one), it has parameters, it fails to plan, or its result
// types differ from @p stashed. The caller then runs the stashed plan, which returns the same rows.
duckdb::shared_ptr<duckdb::PreparedStatementData> plan_without_rewrites(
  duckdb::ClientContext& client,
  std::string const& sql,
  duckdb::PreparedStatementData const& stashed)
{
  if (sql.empty()) { return nullptr; }
  try {
    duckdb::SiriusContext::InternalQueryGuard guard(client);
    duckdb::Parser parser(client);
    parser.ParseQuery(sql);
    if (parser.statements.size() != 1 ||
        parser.statements[0]->type != duckdb::StatementType::SELECT_STATEMENT) {
      return nullptr;
    }
    duckdb::Planner planner(client);
    planner.CreatePlan(std::move(parser.statements[0]));
    if (!planner.plan || !planner.properties.bound_all_parameters || !planner.value_map.empty() ||
        planner.types != stashed.types) {
      return nullptr;
    }
    duckdb::Optimizer optimizer(*planner.binder, client);
    auto logical_plan = optimizer.Optimize(std::move(planner.plan));

    auto prepared = duckdb::make_shared_ptr<duckdb::PreparedStatementData>(
      duckdb::StatementType::SELECT_STATEMENT);
    prepared->types      = planner.types;
    prepared->names      = planner.names;
    prepared->properties = planner.properties;
    duckdb::PhysicalPlanGenerator physical_planner(client);
    prepared->physical_plan = physical_planner.Plan(std::move(logical_plan));
    return prepared;
  } catch (duckdb::InterruptException&) {
    throw;
  } catch (std::exception& e) {
    SIRIUS_LOG_INFO("Transparent execution: CPU fallback keeps the rewritten plan: {}",
                    sirius::sanitized_message(e));
    return nullptr;
  }
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------
PhysicalSiriusExecution::PhysicalSiriusExecution(
  duckdb::PhysicalPlan& physical_plan,
  duckdb::unique_ptr<duckdb::LogicalOperator> logical_plan,
  candidate_origin logical_plan_origin,
  std::string query_sql,
  duckdb::vector<duckdb::LogicalType> types,
  duckdb::vector<duckdb::Identifier> names,
  duckdb::shared_ptr<duckdb::PreparedStatementData> cpu_fallback_prepared,
  plan_source_policy source_policy,
  duckdb::idx_t estimated_cardinality,
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> validated_sirius_plan,
  std::optional<uint64_t> captured_transaction_id,
  bool plan_rewritten)
  : duckdb::PhysicalOperator(
      physical_plan, PhysicalSiriusExecution::TYPE, std::move(types), estimated_cardinality),
    logical_plan_(std::move(logical_plan)),
    logical_plan_origin_(logical_plan_origin),
    query_sql_(std::move(query_sql)),
    result_names_(std::move(names)),
    cpu_fallback_prepared_(std::move(cpu_fallback_prepared)),
    plan_rewritten_(plan_rewritten),
    source_policy_(std::move(source_policy)),
    captured_transaction_id_(captured_transaction_id),
    validated_sirius_plan_(std::move(validated_sirius_plan))
{
}

// ---------------------------------------------------------------------------
// Source interface
// ---------------------------------------------------------------------------
duckdb::unique_ptr<duckdb::GlobalSourceState> PhysicalSiriusExecution::GetGlobalSourceState(
  duckdb::ClientContext& context) const
{
  auto state            = duckdb::make_uniq<SiriusGlobalSourceState>();
  auto sirius_ctx       = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  state->iface          = duckdb::make_uniq<sirius::sirius_interface>(context);
  state->sirius_context = sirius_ctx.get();
  return std::move(state);
}

duckdb::unique_ptr<duckdb::LocalSourceState> PhysicalSiriusExecution::GetLocalSourceState(
  duckdb::ExecutionContext& context, duckdb::GlobalSourceState& gstate) const
{
  return duckdb::make_uniq<duckdb::LocalSourceState>();
}

duckdb::SourceResultType PhysicalSiriusExecution::GetDataInternal(
  duckdb::ExecutionContext& context,
  duckdb::DataChunk& chunk,
  duckdb::OperatorSourceInput& input) const
{
  auto& state = input.global_state.Cast<SiriusGlobalSourceState>();
  if (state.finished) { return duckdb::SourceResultType::FINISHED; }

  // Lazy execution: run the GPU query on first GetData call.
  if (!state.result) {
    SIRIUS_LOG_INFO("Transparent GPU execution: executing query");
    if (state.sirius_context) { state.sirius_context->record_transparent_execution(); }

    // Attempt GPU execution. Any failure — a thrown exception or an error-carrying
    // result — is captured in gpu_error and routed to the CPU fallback below. The
    // result is fully materialized before the first Fetch, so falling back here
    // cannot duplicate rows.
    duckdb::unique_ptr<duckdb::QueryResult> result;
    duckdb::ErrorData gpu_error;
    bool gpu_failed = false;
    failure_cause failure;
    late_failure_trace failure_trace;
    bool non_rollbackable_state = false;
    std::shared_ptr<test_injections const> injections;
    // The execution window: begin mutations and slot acquire in one scope on
    // this thread; finished (mandatory cleanup and release) below, before the
    // first Fetch exposes the result, so an abandoned result holds nothing.
    std::optional<duckdb::SiriusContext::StandaloneQueryScope> window;
    try {
      if (state.sirius_context) {
        duckdb::Value mark_unavailable;
        if (context.client.TryGetCurrentSetting(
              "sirius_test_mark_runtime_unavailable_before_window", mark_unavailable) &&
            !mark_unavailable.IsNull() && mark_unavailable.GetValue<bool>()) {
          state.sirius_context->mark_runtime_unavailable();
        }
        window.emplace(*state.sirius_context, context.client, "transparent_execution");
      }
      if (!validated_sirius_plan_ && !logical_plan_ && query_sql_.empty()) {
        throw duckdb::ExecutorException(
          "Transparent GPU execution is missing the logical plan template");
      }

      // Build a minimal PreparedStatementData with the output schema.
      auto prepared = duckdb::make_shared_ptr<duckdb::PreparedStatementData>(
        cpu_fallback_prepared_ ? cpu_fallback_prepared_->statement_type
                               : duckdb::StatementType::SELECT_STATEMENT);
      if (cpu_fallback_prepared_) prepared->properties = cpu_fallback_prepared_->properties;
      prepared->types = types;
      prepared->names = result_names_;

      // One-shot by construction: the move empties the slot, so re-executions of the same
      // prepared operator fall through to the rebuild below.
      auto sirius_plan = std::move(validated_sirius_plan_);
      if (sirius_plan) {
        SIRIUS_LOG_INFO("Transparent execution: reusing finalize-validated Sirius plan");
      } else {
        SIRIUS_LOG_INFO("Transparent execution: rebuilding Sirius plan at execute ({})",
                        logical_plan_ ? "from logical plan template" : "from SQL replan");
        if (state.sirius_context) { state.sirius_context->record_transparent_execution_rebuild(); }
        // Rebuild a fresh Sirius physical plan for this execution. DuckDB may reuse
        // the same prepared physical operator across multiple EXECUTE calls.
        //
        // Prefer LogicalOperator::Copy when the plan supports it (cheap deep clone
        // via serialization). When the plan contains a non-serializable LogicalGet,
        // fall back to re-parsing + re-binding the unbound SQL statement, which
        // exercises the same bind path the very first run did.
        duckdb::unique_ptr<duckdb::LogicalOperator> fresh_plan;
        if (logical_plan_) {
          try {
            fresh_plan = sirius::transparent::copy_logical_plan(*logical_plan_, context.client);
          } catch (duckdb::NotImplementedException&) {
            // Drop logical_plan_ — we know it can't be copied, so future executes
            // will skip straight to the replan path.
            logical_plan_.reset();
          }
        }
        if (!fresh_plan) {
          // Suppress the optimizer hooks for this nested replan (the guard is a
          // no-op when Sirius has no per-connection state registered).
          duckdb::SiriusContext::InternalQueryGuard guard(context.client);
          duckdb::Parser parser(context.client);
          parser.ParseQuery(query_sql_);
          if (parser.statements.size() != 1) {
            throw duckdb::ExecutorException(
              "Transparent device execution: replan expected exactly one statement");
          }
          duckdb::Planner duckdb_planner(context.client);
          duckdb_planner.CreatePlan(std::move(parser.statements[0]));
          duckdb::Optimizer optimizer(*duckdb_planner.binder, context.client);
          fresh_plan = optimizer.Optimize(std::move(duckdb_planner.plan));
        }
        sirius_plan = validate_gpu_plan(context.client, std::move(fresh_plan)).plan;
      }

      auto gpu_prepared = duckdb::make_shared_ptr<sirius::sirius_prepared_statement_data>(
        std::move(prepared), std::move(sirius_plan));

      // TEST-ONLY fault injection: plan generation has already succeeded, so failing
      // here exercises the runtime CPU fallback path (not the plan-time path).
      {
        duckdb::Value inject;
        if (context.client.TryGetCurrentSetting("sirius_test_inject_transparent_gpu_error",
                                                inject) &&
            !inject.IsNull() && !inject.ToString().empty()) {
          throw duckdb::ExecutorException("injected transparent GPU failure: " + inject.ToString());
        }
      }

      // Execute via the standard sirius_interface path.
      result = state.iface->sirius_execute_query(
        context.client, "transparent_execution", std::move(gpu_prepared), window->query_id());

      if (result->HasError()) {
        gpu_error  = result->GetErrorObject();
        auto error = std::make_exception_ptr(std::runtime_error(gpu_error.RawMessage()));
        state.sirius_context->get_query_lifecycle_registry().record_error(window->query_id(),
                                                                          error);
        // The interface reports typed CUDA failures before converting them to ErrorData.
        result.reset();
        gpu_failed = true;
      }
    } catch (duckdb::SiriusBeginWindowFailureException&) {
      // The BEGIN mutations failed after possibly part-mutating the shared
      // runtime (now latched unavailable): typed, never a fallback candidate.
      throw;
    } catch (duckdb::SiriusRuntimeUnavailableException& e) {
      // Pre-existing unavailability (this query never touched the runtime): it may fall back
      // to CPU.
      gpu_error  = duckdb::ErrorData(e);
      gpu_failed = true;
    } catch (std::exception& e) {
      if (window)
        window->report_failure(std::current_exception());
      else
        state.sirius_context->get_query_lifecycle_registry().report_failure(
          std::current_exception());
      gpu_error  = duckdb::ErrorData(e);
      gpu_failed = true;
    }

    // Mandatory per-query cleanup + slot release, BEFORE any of the throwing
    // exits below and before the result is exposed. This covers every
    // gpu_failed exit (interrupt rethrow, source veto, sanitized INTERNAL/FATAL, generic
    // no-fallback Throw) —
    // none may skip cleanup — and moves the CPU fallback outside the held
    // slot. finish() may itself throw
    // (mandatory-cleanup failure ⇒ runtime latched unavailable); a non-std
    // exception escaping the try above is handled by the window's destructor
    // backstop instead.
    if (window) {
      injections             = window->injections();
      non_rollbackable_state = window->non_rollbackable_state();
      if (gpu_failed) {
        failure_trace.cause = window->failure().cause;
        if (state.sirius_context) state.sirius_context->record_late_failure(*failure_trace.cause);
      }
      failure = std::move(*window).finish().failure().value_or(failure);
      window.reset();
    } else if (gpu_failed && state.sirius_context) {
      state.sirius_context->record_late_failure(failure.cause);
    }

    if (gpu_failed) {
      failure_trace.cause       = failure.cause;
      const std::string gpu_msg = gpu_error.RawMessage();
      sirius::log::log_noexcept(
        [&] { SIRIUS_LOG_ERROR("Transparent GPU execution error: {}", gpu_msg); });

      // Preserve cancellation classification before the side-effecting COPY guard.
      if (gpu_error.Type() == duckdb::ExceptionType::INTERRUPT) { gpu_error.Throw(); }

      // File export is side-effecting. Never replay it after a runtime failure,
      // even when no rows have yet been returned to the client.
      if (cpu_fallback_prepared_ &&
          cpu_fallback_prepared_->statement_type == duckdb::StatementType::COPY_STATEMENT) {
        throw duckdb::ExecutorException("Sirius Parquet export failed (CPU replay disabled): " +
                                        gpu_msg);
      }

      try {
        require_s3_cpu_replay(source_policy_, query_sql_, gpu_msg);
      } catch (duckdb::Exception const&) {
        // Preserve typed discovery failures, including their transaction semantics.
        throw;
      } catch (std::runtime_error const& error) {
        throw duckdb::ExecutorException(error.what());
      }

      // Fallback disabled, or no CPU plan stashed: surface the GPU error. Sanitize
      // INTERNAL/FATAL types (which would invalidate the whole database/session)
      // down to a plain ExecutorException; preserve other types.
      if (!cpu_fallback_prepared_ || !duckdb::duckdb_fallback_enabled(context.client)) {
        if (gpu_error.Type() == duckdb::ExceptionType::INTERNAL ||
            gpu_error.Type() == duckdb::ExceptionType::FATAL) {
          throw duckdb::ExecutorException("Sirius GPU execution failed: " + gpu_msg);
        }
        gpu_error.Throw("Sirius GPU execution failed: ");
      }

      try {
        require_non_s3_cpu_replay(source_policy_, gpu_msg);
      } catch (duckdb::Exception const&) {
        // Preserve typed discovery failures, including their transaction semantics.
        throw;
      } catch (std::runtime_error const& error) {
        throw duckdb::ExecutorException(error.what());
      }

      if (state.sirius_context) {
        state.sirius_context->before_cpu_replay_for_testing(context.client);
      }

      D_ASSERT(!result && !state.finished);
      const bool read_only      = injections && injections->override_read_only
                                    ? *injections->override_read_only
                                    : cpu_fallback_prepared_->properties.IsReadOnly();
      auto captured_transaction = captured_transaction_id_;
      if (injections && injections->transaction_mismatch && captured_transaction)
        *captured_transaction ^= 1;
      if (injections && injections->interrupt_before_replay) context.client.Interrupt();
      auto admission = admit_cpu_replay(
        context.client, read_only, captured_transaction, non_rollbackable_state, false);
      failure_trace.replay     = admission.admitted;
      failure_trace.refused_by = admission.refused_by;
      if (!admission.admitted) {
        if (state.sirius_context) state.sirius_context->record_late_refusal(*admission.refused_by);
        throw duckdb::ExecutorException("Sirius CPU replay refused: " + gpu_msg);
      }
      if (state.sirius_context) state.sirius_context->record_late_replay(failure.cause, read_only);

      // Fall back: run the stored CPU plan on a private executor bound to the same
      // ClientContext (same transaction / MVCC snapshot).
      duckdb::print_cpu_fallback_banner(gpu_msg);
      SIRIUS_LOG_WARN(
        "Transparent execution: GPU execution failed at runtime; falling back to DuckDB CPU "
        "within the same transaction. GPU error: {}",
        gpu_msg);
      if (state.sirius_context) {
        state.sirius_context->record_transparent_runtime_fallback();
        state.sirius_context->get_fallback_log().record(
          query_sql_, fallback_stage::execution, gpu_msg, /*plan_generated=*/true);
      }

      duckdb::SiriusContext::CpuFallbackGuard fallback_guard(context.client);
      auto* cpu_plan = cpu_fallback_prepared_.get();
      if (plan_rewritten_) {
        state.cpu_replanned = plan_without_rewrites(context.client, query_sql_, *cpu_plan);
        if (state.cpu_replanned) {
          cpu_plan = state.cpu_replanned.get();
          if (state.sirius_context) { state.sirius_context->record_transparent_fallback_replan(); }
        }
      }
      result = run_cpu_fallback_plan(context.client, *cpu_plan, state.cpu_executor);
    }

    SIRIUS_LOG_INFO("Transparent GPU execution: query completed");
    state.result.emplace(std::move(result));
  }

  // Zero-copy is safe because this operator is the plan root, directly under the
  // result sink: the sink copies each chunk before the next Scan releases its
  // pins, and the scan state holds them while the sink is blocked.
  if (!state.result->collection.Scan(state.result->scan, chunk)) {
    state.finished = true;
    return duckdb::SourceResultType::FINISHED;
  }

  return duckdb::SourceResultType::HAVE_MORE_OUTPUT;
}

}  // namespace sirius::transparent
