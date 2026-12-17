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


#include "config.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/function/function_set.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/client_context_state.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/connection_manager.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/main/extension_callback_manager.hpp"
#include "duckdb/main/prepared_statement_data.hpp"
#include "duckdb/main/query_result.hpp"
#include "duckdb/main/settings.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/planner.hpp"
#include "duckdb/storage/object_cache.hpp"
#include "log/logging.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "planner/unsupported_optimizers.hpp"
#include "profiler_functions.hpp"
#include "sirius/duckdb.hpp"
#include "sirius_config.hpp"
#include "sirius_context.hpp"
#include "sirius_interface.hpp"
#include "sirius_registration.hpp"
#include "transparent/fallback_log.hpp"
#include "transparent/plan_source_policy.hpp"
#include "transparent/replay_admission.hpp"
#include "transparent/sirius_optimizer_extension.hpp"
#include "util/scoped_process_affinity.hpp"
#include "util/segfault_backtrace.hpp"

#include <absl/cleanup/cleanup.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace duckdb {

constexpr char ENABLE_OPTIMIZER_PARAM_KEY[] = "enable_optimizer";

namespace {

bool test_options_enabled() noexcept
{
  auto const* value = std::getenv("SIRIUS_ENABLE_TEST_OPTIONS");
  return value != nullptr && std::string_view{value} == "1";
}

enum class option_visibility { user, internal };

template <typename... Args>
void add_sirius_option(DBConfig& config,
                       option_visibility visibility,
                       const std::string& name,
                       std::string description,
                       Args&&... args)
{
  if (visibility == option_visibility::internal && !test_options_enabled()) { return; }
  if (visibility == option_visibility::internal) { description = "TEST ONLY: " + description; }
  config.AddExtensionOption(Identifier(name), description, std::forward<Args>(args)...);
}

// SQL replay binds again on another connection. Validate that connection's final
// CPU plan, including when optimization is disabled, before any source executes.
struct cpu_replay_policy_validator final : ClientContextState {
  cpu_replay_policy_validator(std::string error, std::shared_ptr<bool> refused)
    : gpu_error(std::move(error)), policy_refused(std::move(refused))
  {
  }

  bool CanRequestRebind() override { return true; }

  RebindQueryInfo OnFinalizePrepare(ClientContext& context,
                                    PreparedStatementData& prepared,
                                    PreparedStatementMode) override
  {
    auto policy = prepared.physical_plan ? sirius::transparent::derive_plan_source_policy(
                                             prepared.physical_plan->Root(), context)
                                         : sirius::transparent::plan_source_policy{{}, false};
    try {
      sirius::transparent::require_cpu_replay(policy, "", gpu_error);
    } catch (...) {
      *policy_refused = true;
      throw;
    }
    return RebindQueryInfo::DO_NOT_REBIND;
  }

 private:
  std::string gpu_error;
  std::shared_ptr<bool> policy_refused;
};

struct cpu_replay_result {
  unique_ptr<QueryResult> result;
  bool policy_refused = false;
  std::exception_ptr thrown;
  unique_ptr<QueryResult> take()
  {
    if (thrown) std::rethrow_exception(thrown);
    return std::move(result);
  }
};

cpu_replay_result run_internal_cpu_fallback_query(ClientContext& context,
                                                  Connection& connection,
                                                  const string& query,
                                                  const string& gpu_error             = "",
                                                  duckdb::SiriusContext* test_context = nullptr)
{
  // Both guards bind to the TARGET executing connection (the replay runs on `connection`, not on
  // the context that issued the original query) and are no-ops when Sirius has no per-connection
  // state there.
  duckdb::SiriusContext::InternalQueryGuard guard(*connection.context);
  duckdb::SiriusContext::CpuFallbackGuard cpu_fallback_guard(*connection.context);
  auto& states                 = *connection.context->registered_state;
  constexpr auto validator_key = "sirius_cpu_replay_policy";
  auto policy_refused          = std::make_shared<bool>(false);
  states.Insert(validator_key,
                make_shared_ptr<cpu_replay_policy_validator>(gpu_error, policy_refused));
  absl::Cleanup remove_validator = [&] { states.Remove(validator_key); };
  try {
    if (test_context && test_context->cpu_replay_query_hook_for_testing)
      test_context->cpu_replay_query_hook_for_testing();
    auto result = connection.Query(query);
    return {std::move(result), *policy_refused, {}};
  } catch (...) {
    return {{}, *policy_refused, std::current_exception()};
  }
}

}  // namespace

struct SiriusTableFunctionData : public TableFunctionData {
  SiriusTableFunctionData() = default;
  // Bind data carries only re-executable input: the SQL template, schema and bound source
  // policy. The physical plan, interface, connection and result are per-execution state
  // (SiriusExecutionGlobalState): a bind-held result cannot serve a prepared statement's second
  // execution.
  string query;
  // Bind-time discovery survives failures before execution can rebuild a plan.
  // A missing plan must never grant permission to replay.
  sirius::transparent::plan_source_policy source_policy{{}, false};
  bool enable_optimizer    = true;
  bool statement_read_only = true;
  // Schema captured at bind time; each execution rebuilds its
  // PreparedStatementData from these (parameterized execution is not
  // supported on this path, so no value_map is needed — same as the
  // transparent operator's minimal PreparedStatementData).
  vector<Identifier> bind_names;
  vector<LogicalType> bind_types;
  //! Original options from the connection
  bool original_enable_optimizer;

  void PrepareConnection(ClientContext& context)
  {
    // First collect original options
    original_enable_optimizer = Settings::Get<EnableOptimizerSetting>(context);
    // The user might want to disable the optimizer of the new connection.
    // (connection-local ClientConfig — safe to toggle per execution)
    Settings::Set<EnableOptimizerSetting>(
      context, SetScope::LOCAL, Value::BOOLEAN(enable_optimizer));
  }

  // Reset configuration
  void CleanupConnection(ClientContext& context) const
  {
    Settings::Set<EnableOptimizerSetting>(
      context, SetScope::LOCAL, Value::BOOLEAN(original_enable_optimizer));
  }

  //! Parses gpu_execution's SQL argument, which must hold exactly one statement.
  static unique_ptr<SQLStatement> ParseStatement(ClientContext& context, const string& sql)
  {
    Parser parser(context);
    parser.ParseQuery(sql);
    if (parser.statements.size() != 1) {
      throw InvalidInputException("gpu_execution expects exactly one SQL statement, got %llu",
                                  parser.statements.size());
    }
    return std::move(parser.statements[0]);
  }

  unique_ptr<LogicalOperator> ExtractPlan(ClientContext& context, bool* read_only = nullptr)
  {
    PrepareConnection(context);
    unique_ptr<LogicalOperator> plan;
    try {
      Planner planner(context);
      planner.CreatePlan(ParseStatement(context, query));
      D_ASSERT(planner.plan);
      if (read_only) *read_only = planner.properties.IsReadOnly();

      plan = std::move(planner.plan);

      if (duckdb::Settings::Get<duckdb::EnableOptimizerSetting>(context)) {
        Optimizer optimizer(*planner.binder, context);
        plan = optimizer.Optimize(std::move(plan));
      }
    } catch (...) {
      CleanupConnection(context);
      throw;
    }

    CleanupConnection(context);
    return plan;
  }
};

// The result of the GPUExecutionBind function is a unique pointer to a FunctionData object.
// This result of this function is used as an argument to the GPUExecutionFunction function (data_p
// argument), which is called to execute the table function.
unique_ptr<FunctionData> SiriusRegistration::GPUExecutionBind(ClientContext& context,
                                                              TableFunctionBindInput& input,
                                                              vector<LogicalType>& return_types,
                                                              vector<Identifier>& names)
{
  if (input.inputs[0].IsNull()) {
    throw BinderException("gpu_execution cannot be called with a NULL parameter");
  }
  auto result   = make_uniq<SiriusTableFunctionData>();
  result->query = input.inputs[0].ToString();
  if (auto it = input.named_parameters.find(ENABLE_OPTIMIZER_PARAM_KEY);
      it != input.named_parameters.end() && !it->second.IsNull()) {
    result->enable_optimizer = BooleanValue::Get(it->second);
  }

  // Parse the query just to get the result type information. The Sirius physical plan is NOT
  // built here: it is regenerated fresh inside each execution's window (GPUExecutionFunction).
  Planner planner(context);
  planner.CreatePlan(SiriusTableFunctionData::ParseStatement(context, result->query));
  D_ASSERT(planner.plan);
  if (planner.plan) {
    result->source_policy = sirius::transparent::derive_plan_source_policy(*planner.plan, context);
  }

  result->statement_read_only = planner.properties.IsReadOnly();
  result->bind_names          = planner.names;
  result->bind_types          = planner.types;

  for (auto& column : planner.names) {
    names.emplace_back(column);
  }
  for (auto& type : planner.types) {
    return_types.emplace_back(type);
  }

  return std::move(result);
}

// Per-execution state for gpu_execution(): a reusable prepared statement gets a
// FRESH instance for every execution (init_global runs once per execution),
// while the bind data above stays a pure re-executable template.
struct SiriusExecutionGlobalState : public GlobalTableFunctionState {
  unique_ptr<QueryResult> res;
  unique_ptr<Connection> conn;
  unique_ptr<::sirius::sirius_interface> sirius_iface;
  bool finished = false;
  idx_t MaxThreads() const override { return 1; }
};

unique_ptr<GlobalTableFunctionState> SiriusRegistration::GPUExecutionInitGlobal(
  ClientContext& context, TableFunctionInitInput& input)
{
  auto gstate  = make_uniq<SiriusExecutionGlobalState>();
  gstate->conn = make_uniq<Connection>(*context.db);
  return std::move(gstate);
}

void SiriusRegistration::GPUExecutionFunction(ClientContext& context,
                                              TableFunctionInput& data_p,
                                              DataChunk& output)
{
  auto& data   = (SiriusTableFunctionData&)*data_p.bind_data;
  auto& gstate = data_p.global_state->Cast<SiriusExecutionGlobalState>();
  if (gstate.finished) { return; }

  if (!gstate.res) {
    auto start      = std::chrono::high_resolution_clock::now();
    auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
    ErrorData gpu_error;
    bool statement_read_only = data.statement_read_only;
    bool gpu_failed          = false;
    bool plan_generated      = false;
    sirius::transparent::failure_cause failure;
    sirius::transparent::late_failure_trace failure_trace;
    bool non_rollbackable_state = false;
    std::shared_ptr<sirius::transparent::test_injections const> injections;

    // The execution window: fresh plan extraction, Sirius physical plan
    // generation, execution and mandatory cleanup all happen inside one scope
    // on this thread; released before the first Fetch. The CPU fallback below
    // runs outside the window.
    {
      std::optional<duckdb::SiriusContext::StandaloneQueryScope> window;
      try {
        if (sirius_ctx) {
          Value mark_unavailable;
          if (context.TryGetCurrentSetting("sirius_test_mark_runtime_unavailable_before_window",
                                           mark_unavailable) &&
              !mark_unavailable.IsNull() && mark_unavailable.GetValue<bool>()) {
            sirius_ctx->mark_runtime_unavailable();
          }
          window.emplace(*sirius_ctx, context, "gpu_execution");
        }

        unique_ptr<LogicalOperator> query_plan;
        {
          // Suppress the optimizer hooks for this nested planning pass.
          duckdb::SiriusContext::InternalQueryGuard guard(context);
          query_plan = data.ExtractPlan(context, &statement_read_only);
        }
        SIRIUS_LOG_DEBUG("Query plan:\n{}", query_plan->ToString());
        sirius::planner::sirius_physical_plan_generator physical_planner(context);
        auto sirius_physical_plan = physical_planner.create_plan(std::move(query_plan));
        plan_generated            = true;
        SIRIUS_LOG_DEBUG("Done generating sirius physical plan");

        auto prepared     = make_shared_ptr<PreparedStatementData>(StatementType::SELECT_STATEMENT);
        prepared->names   = data.bind_names;
        prepared->types   = data.bind_types;
        auto gpu_prepared = make_shared_ptr<::sirius::sirius_prepared_statement_data>(
          std::move(prepared), std::move(sirius_physical_plan));

        gstate.sirius_iface = make_uniq<::sirius::sirius_interface>(context);
        gstate.res          = gstate.sirius_iface->sirius_execute_query(
          context, data.query, std::move(gpu_prepared), window->query_id());
        if (gstate.res->HasError()) {
          gpu_error = gstate.res->GetErrorObject();
          gstate.res.reset();
          gpu_failed = true;
        }
      } catch (duckdb::SiriusBeginWindowFailureException&) {
        // Typed begin-window failure: never a fallback candidate.
        throw;
      } catch (duckdb::SiriusRuntimeUnavailableException& e) {
        gpu_error  = ErrorData(e);
        gpu_failed = true;
      } catch (std::exception& e) {
        if (window) window->report_failure(std::current_exception());
        gpu_error  = ErrorData(e);
        gpu_failed = true;
      }
      // Mandatory cleanup + release BEFORE any fallback/throw decision — no
      // exit may skip it; a non-std exception is handled by the window's
      // destructor backstop.
      if (window) {
        injections             = window->injections();
        non_rollbackable_state = window->non_rollbackable_state();
        if (gpu_failed) {
          failure_trace.cause = window->failure().cause;
          if (sirius_ctx) sirius_ctx->record_late_failure(*failure_trace.cause);
        }
        failure = std::move(*window).finish().failure().value_or(failure);
        window.reset();
      } else if (gpu_failed && sirius_ctx) {
        sirius_ctx->record_late_failure(failure.cause);
      }
    }

    if (gpu_failed) {
      failure_trace.cause = failure.cause;
      // Cancellation is never a fallback candidate.
      if (gpu_error.Type() == ExceptionType::INTERRUPT) { gpu_error.Throw(); }
      if (!duckdb_fallback_enabled(context)) {
        // Match transparent execution: keep ordinary types, but do not let a device
        // INTERNAL/FATAL error invalidate the database.
        if (gpu_error.Type() == ExceptionType::INTERNAL ||
            gpu_error.Type() == ExceptionType::FATAL) {
          throw ExecutorException("SiriusExecuteQuery error: " + gpu_error.RawMessage());
        }
        gpu_error.Throw("SiriusExecuteQuery error: ");
      }
      // Check the bound sources before entering CPU replay.
      sirius::transparent::require_cpu_replay(data.source_policy, "", gpu_error.RawMessage());
      if (sirius_ctx) { sirius_ctx->before_cpu_replay_for_testing(context); }
      D_ASSERT(!gstate.res && !gstate.finished);
      if (injections && injections->interrupt_before_replay) context.Interrupt();
      auto const read_only = injections && injections->override_read_only
                               ? *injections->override_read_only
                               : statement_read_only;
      auto admission       = sirius::transparent::admit_cpu_replay(
        context, read_only, std::nullopt, non_rollbackable_state, false);
      failure_trace.replay     = false;
      failure_trace.refused_by = admission.refused_by;
      if (!admission.admitted) {
        if (sirius_ctx) sirius_ctx->record_late_refusal(*admission.refused_by);
        throw std::runtime_error("Sirius CPU replay refused: " + gpu_error.RawMessage());
      }
      SIRIUS_LOG_ERROR("SiriusExecuteQuery error: {}", gpu_error.RawMessage());
      print_cpu_fallback_banner(gpu_error.RawMessage());
      auto cpu_replay = run_internal_cpu_fallback_query(
        context, *gstate.conn, data.query, gpu_error.RawMessage(), sirius_ctx.get());
      if (cpu_replay.policy_refused) {
        failure_trace.refused_by =
          sirius::transparent::late_failure_condition::policy_refused_in_replay;
        if (sirius_ctx) sirius_ctx->record_late_refusal(*failure_trace.refused_by);
      } else {
        failure_trace.replay = true;
        if (sirius_ctx) {
          sirius_ctx->record_late_replay(failure.cause, read_only);
          sirius_ctx->record_transparent_runtime_fallback();
          sirius_ctx->get_fallback_log().record(
            data.query,
            plan_generated ? sirius::transparent::fallback_stage::execution
                           : sirius::transparent::fallback_stage::planning,
            plan_generated
              ? gpu_error.RawMessage()
              : sirius::transparent::planning_fallback_reason(gpu_error.RawMessage()),
            plan_generated);
        }
      }
      gstate.res = cpu_replay.take();
    }
    auto end      = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    SIRIUS_LOG_INFO("Execute query time: {:.2f} ms", duration.count() / 1000.0);
  }

  auto result_chunk = gstate.res->Fetch();
  if (result_chunk == nullptr) {
    gstate.finished = true;
    output.CheckCardinality(0);
    return;
  }

  output.Reference(*result_chunk);
}

namespace {

/// The Sirius runtime of @p context, for the functions that report on it.
SiriusContext& initialized_runtime(ClientContext& context, char const* function)
{
  auto runtime = context.registered_state->Get<SiriusContext>("sirius_state");
  if (!runtime || !runtime->is_initialized()) {
    throw InvalidInputException("%s: the Sirius runtime is not initialized", function);
  }
  return *runtime;
}

// ---- sirius_fallback_log() ----

struct FallbackLogState : public GlobalTableFunctionState {
  std::vector<sirius::transparent::fallback_event> events;
  idx_t next = 0;
};

unique_ptr<FunctionData> FallbackLogBind(ClientContext&,
                                         TableFunctionBindInput&,
                                         vector<LogicalType>& return_types,
                                         vector<Identifier>& names)
{
  names        = {Identifier("query_id"),
                  Identifier("sql_prefix"),
                  Identifier("stage"),
                  Identifier("reason"),
                  Identifier("plan_generated"),
                  Identifier("ts")};
  return_types = {LogicalType::UBIGINT,
                  LogicalType::VARCHAR,
                  LogicalType::VARCHAR,
                  LogicalType::VARCHAR,
                  LogicalType::BOOLEAN,
                  LogicalType::TIMESTAMP};
  return make_uniq<TableFunctionData>();
}

unique_ptr<GlobalTableFunctionState> FallbackLogInit(ClientContext& context,
                                                     TableFunctionInitInput&)
{
  auto state    = make_uniq<FallbackLogState>();
  state->events = initialized_runtime(context, "sirius_fallback_log").get_fallback_log().snapshot();
  return std::move(state);
}

void FallbackLogFunction(ClientContext&, TableFunctionInput& input, DataChunk& output)
{
  auto& state = input.global_state->Cast<FallbackLogState>();
  idx_t count = 0;
  for (; state.next < state.events.size() && count < STANDARD_VECTOR_SIZE; ++state.next, ++count) {
    auto const& event = state.events[state.next];
    auto const micros =
      std::chrono::duration_cast<std::chrono::microseconds>(event.ts.time_since_epoch()).count();
    output.SetValue(0, count, Value::UBIGINT(event.query_id));
    output.SetValue(1, count, Value(event.sql_prefix));
    output.SetValue(2, count, Value(std::string(sirius::transparent::to_string(event.stage))));
    output.SetValue(3, count, Value(event.reason));
    output.SetValue(4, count, Value::BOOLEAN(event.plan_generated));
    output.SetValue(5, count, Value::TIMESTAMP(Timestamp::FromEpochMicroSeconds(micros)));
  }
  output.SetCardinality(count);
}

// ---- sirius_fallback_log_reset() ----

struct FallbackLogResetState : public GlobalTableFunctionState {
  bool done = false;
};

unique_ptr<FunctionData> FallbackLogResetBind(ClientContext&,
                                              TableFunctionBindInput&,
                                              vector<LogicalType>& return_types,
                                              vector<Identifier>& names)
{
  names        = {Identifier("cleared")};
  return_types = {LogicalType::UBIGINT};
  return make_uniq<TableFunctionData>();
}

unique_ptr<GlobalTableFunctionState> FallbackLogResetInit(ClientContext&, TableFunctionInitInput&)
{
  return make_uniq<FallbackLogResetState>();
}

void FallbackLogResetFunction(ClientContext& context, TableFunctionInput& input, DataChunk& output)
{
  auto& state = input.global_state->Cast<FallbackLogResetState>();
  if (state.done) { return; }
  state.done = true;
  auto& log  = initialized_runtime(context, "sirius_fallback_log_reset").get_fallback_log();
  auto const cleared = log.snapshot().size();
  log.reset();
  output.SetValue(0, 0, Value::UBIGINT(cleared));
  output.SetCardinality(1);
}

// ---- sirius_device_info() ----

struct DeviceInfoState : public GlobalTableFunctionState {
  bool done = false;
};

unique_ptr<FunctionData> DeviceInfoBind(ClientContext&,
                                        TableFunctionBindInput&,
                                        vector<LogicalType>& return_types,
                                        vector<Identifier>& names)
{
  names        = {Identifier("backend"), Identifier("device_count"), Identifier("numa_node_count")};
  return_types = {LogicalType::VARCHAR, LogicalType::INTEGER, LogicalType::INTEGER};
  return make_uniq<TableFunctionData>();
}

unique_ptr<GlobalTableFunctionState> DeviceInfoInit(ClientContext&, TableFunctionInitInput&)
{
  return make_uniq<DeviceInfoState>();
}

void DeviceInfoFunction(ClientContext& context, TableFunctionInput& input, DataChunk& output)
{
  auto& state = input.global_state->Cast<DeviceInfoState>();
  if (state.done) { return; }
  state.done         = true;
  auto& runtime      = initialized_runtime(context, "sirius_device_info");
  auto const& backend = runtime.get_device_backend();
  output.SetValue(0, 0, Value(std::string(backend.name())));
  output.SetValue(1, 0, Value::INTEGER(static_cast<int32_t>(backend.device_count())));
  output.SetValue(
    2, 0, Value::INTEGER(static_cast<int32_t>(runtime.get_hw_topology().numa_nodes.size())));
  output.SetCardinality(1);
}

// ---- pin_table() / unpin_table() ----

/// Pinning keeps a table resident in device memory, which only a backend with devices has.
[[noreturn]] void throw_no_device_for_pinning(ClientContext& context, char const* function)
{
  auto runtime = context.registered_state->Get<SiriusContext>("sirius_state");
  auto const backend =
    runtime && runtime->is_initialized() ? std::string(runtime->get_device_backend().name())
                                         : std::string("unavailable");
  throw NotImplementedException(
    "%s: no_device: pinning keeps a table in device memory, and device backend '%s' cannot pin "
    "tables",
    function,
    backend);
}

unique_ptr<FunctionData> PinTableBind(ClientContext& context,
                                      TableFunctionBindInput&,
                                      vector<LogicalType>&,
                                      vector<Identifier>&)
{
  throw_no_device_for_pinning(context, "pin_table");
}

unique_ptr<FunctionData> UnpinTableBind(ClientContext& context,
                                        TableFunctionBindInput&,
                                        vector<LogicalType>&,
                                        vector<Identifier>&)
{
  throw_no_device_for_pinning(context, "unpin_table");
}

void UnreachableTableFunction(ClientContext&, TableFunctionInput&, DataChunk&) {}

}  // namespace

void SiriusRegistration::RegisterGPUFunctions(DatabaseInstance& instance)
{
  auto transaction = CatalogTransaction::GetSystemTransaction(instance);
  auto& catalog    = Catalog::GetSystemCatalog(instance);

  TableFunction gpu_execution("gpu_execution",
                              {LogicalType::VARCHAR},
                              GPUExecutionFunction,
                              SiriusRegistration::GPUExecutionBind,
                              SiriusRegistration::GPUExecutionInitGlobal);
  gpu_execution.GetSignature().WithTypedKwargs("options", [](TypedKwargs& options) {
    options.Add(ENABLE_OPTIMIZER_PARAM_KEY, LogicalType::BOOLEAN);
  });
  CreateTableFunctionInfo gpu_execution_info(gpu_execution);
  catalog.CreateTableFunction(transaction, gpu_execution_info);

  TableFunction fallback_log(
    "sirius_fallback_log", {}, FallbackLogFunction, FallbackLogBind, FallbackLogInit);
  CreateTableFunctionInfo fallback_log_info(fallback_log);
  catalog.CreateTableFunction(transaction, fallback_log_info);

  TableFunction fallback_log_reset("sirius_fallback_log_reset",
                                   {},
                                   FallbackLogResetFunction,
                                   FallbackLogResetBind,
                                   FallbackLogResetInit);
  CreateTableFunctionInfo fallback_log_reset_info(fallback_log_reset);
  catalog.CreateTableFunction(transaction, fallback_log_reset_info);

  TableFunction device_info(
    "sirius_device_info", {}, DeviceInfoFunction, DeviceInfoBind, DeviceInfoInit);
  CreateTableFunctionInfo device_info_info(device_info);
  catalog.CreateTableFunction(transaction, device_info_info);

  sirius_duckdb::register_profiler_functions(catalog, transaction);

  // pin_table takes either a positional path (parquet) or no positional (duckdb,
  // where 'name' is the catalog table reference) — register both arities as a set.
  TableFunctionSet pin_table_set("pin_table");
  auto add_pin_table_overload = [&](vector<LogicalType> positional_args) {
    TableFunction pin_table(
      "pin_table", std::move(positional_args), UnreachableTableFunction, PinTableBind);
    pin_table.GetSignature().WithTypedKwargs("options", [](TypedKwargs& options) {
      options.Add("tier", LogicalType::VARCHAR);
      options.Add("name", LogicalType::VARCHAR);
      options.Add("cols", LogicalType::LIST(LogicalType::VARCHAR));
      options.Add("unique_cols", LogicalType::LIST(LogicalType::VARCHAR));
      options.Add("compression", LogicalType::BOOLEAN);
      options.Add("format", LogicalType::VARCHAR);
      options.Add("schema_name", LogicalType::VARCHAR);
    });
    pin_table_set.AddFunction(std::move(pin_table));
  };
  add_pin_table_overload({LogicalType::VARCHAR});
  add_pin_table_overload({});
  CreateTableFunctionInfo pin_table_info(pin_table_set);
  catalog.CreateTableFunction(transaction, pin_table_info);

  TableFunction unpin_table(
    "unpin_table", {LogicalType::VARCHAR}, UnreachableTableFunction, UnpinTableBind);
  CreateTableFunctionInfo unpin_table_info(unpin_table);
  catalog.CreateTableFunction(transaction, unpin_table_info);
}

// Process-global Config writes are refused once the Sirius runtime is
// latched unavailable (stable, session-preserving error). Connection-local
// settings (gpu_execution, enable_duckdb_fallback, fuse_merge_pipelines)
// and operator_params setters are not gated here; the latter use connection-local operator
// parameters instead.
static void throw_if_sirius_runtime_unavailable(ClientContext& context)
{
  if (auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
      sirius_ctx &&
      sirius_ctx->get_runtime_health() == duckdb::SiriusContext::runtime_health::UNAVAILABLE) {
    sirius_ctx->throw_runtime_unavailable();
  }
}

static void SetConnectionLocal(ClientContext& /*context*/,
                               SetScope /*scope*/,
                               Value& /*parameter*/)
{
  // No process-global mirror is kept. DuckDB stores the value per connection, and Sirius reads it
  // through ClientContext::TryGetCurrentSetting, so a SET on one connection stays scoped to it.
}

static sirius::operator_params* get_operator_params(ClientContext& context, SetScope scope)
{
  if (scope == SetScope::GLOBAL)
    throw InvalidInputException("Sirius query options are session settings");
  // Session state is created on demand; this returns a non-null pointer or throws.
  return &duckdb::session_operator_params(context);
}

/// A session operator option that holds a BOOLEAN.
template <bool sirius::operator_params::* field>
static void SetBooleanOperatorOption(ClientContext& context, SetScope scope, Value& parameter)
{
  if (parameter.IsNull()) { throw InvalidInputException("Sirius query options must not be NULL"); }
  get_operator_params(context, scope)->*field = BooleanValue::Get(parameter);
}

/// A session operator option that holds a byte count or other UBIGINT; @p nonzero refuses 0.
template <uint64_t sirius::operator_params::* field, bool nonzero>
static void SetUnsignedOperatorOption(ClientContext& context, SetScope scope, Value& parameter)
{
  if (parameter.IsNull()) { throw InvalidInputException("Sirius query options must not be NULL"); }
  auto const value = UBigIntValue::Get(parameter);
  if (nonzero && value == 0) {
    throw InvalidInputException("this Sirius query option must be greater than zero");
  }
  get_operator_params(context, scope)->*field = value;
}

static void SetLogBackend(ClientContext& context, SetScope scope, Value& parameter)
{
  std::lock_guard log_lock(Config::logging_mutex);
  throw_if_sirius_runtime_unavailable(context);
  auto backend = StringValue::Get(parameter);
  if (backend != "duckdb" && backend != "spdlog" && backend != "noop") {
    throw InvalidInputException("Unknown sirius_log_backend '%s' (expected: duckdb, spdlog, noop)",
                                backend);
  }
  auto const previous_backend = Config::LOG_BACKEND;
  Config::LOG_BACKEND         = std::move(backend);
  try {
    install_configured_log_sink(context.db.get());
  } catch (...) {
    Config::LOG_BACKEND = previous_backend;
    throw;
  }
  SIRIUS_LOG_DEBUG("Updated config LOG_BACKEND to {}", Config::LOG_BACKEND);
}

static void SetLogLevel(ClientContext& context, SetScope scope, Value& parameter)
{
  std::lock_guard log_lock(Config::logging_mutex);
  throw_if_sirius_runtime_unavailable(context);
  auto level_name   = StringValue::Get(parameter);
  auto parsed_level = sirius::log::string_to_enum(level_name);
  if (!parsed_level) {
    throw InvalidInputException(
      "sirius_log_level must be one of: trace, debug, info, warn, error, critical, off; got '%s'",
      level_name);
  }
  Config::LOG_LEVEL = std::move(level_name);
  // Only re-targets the current sink; no rebuild (the duckdb sink ignores the level).
  sirius::log::set_level(*parsed_level);
  SIRIUS_LOG_DEBUG("Updated config LOG_LEVEL to {}", Config::LOG_LEVEL);
}

static void SetLogDir(ClientContext& context, SetScope scope, Value& parameter)
{
  std::lock_guard log_lock(Config::logging_mutex);
  throw_if_sirius_runtime_unavailable(context);
  auto const previous_log_dir = Config::LOG_DIR;
  Config::LOG_DIR             = StringValue::Get(parameter);
  // log_dir only affects the spdlog backend; rebuild it when that one is active.
  try {
    if (Config::LOG_BACKEND == "spdlog") { install_configured_log_sink(context.db.get()); }
  } catch (...) {
    Config::LOG_DIR = previous_log_dir;
    throw;
  }
  SIRIUS_LOG_DEBUG("Updated config LOG_DIR to {}", Config::LOG_DIR);
}

static void SetLogFlushSeconds(ClientContext& context, SetScope scope, Value& parameter)
{
  std::lock_guard log_lock(Config::logging_mutex);
  throw_if_sirius_runtime_unavailable(context);
  auto const seconds = IntegerValue::Get(parameter);
  if (seconds < 0) {
    throw InvalidInputException(
      "sirius_log_flush_seconds must be non-negative; zero disables periodic flushing; got %d",
      seconds);
  }
  auto const previous_flush_seconds = Config::LOG_FLUSH_SECONDS;
  Config::LOG_FLUSH_SECONDS         = seconds;
  // The flush interval is fixed at spdlog-sink construction, so rebuild it (only
  // the spdlog backend uses it).
  try {
    if (Config::LOG_BACKEND == "spdlog") { install_configured_log_sink(context.db.get()); }
  } catch (...) {
    Config::LOG_FLUSH_SECONDS = previous_flush_seconds;
    throw;
  }
  SIRIUS_LOG_DEBUG("Updated config LOG_FLUSH_SECONDS to {}", Config::LOG_FLUSH_SECONDS);
}


void SiriusRegistration::InitialGPUConfigs(DBConfig& config,
                                           const sirius::operator_params& operator_defaults)
{
  std::lock_guard log_lock(Config::logging_mutex);

  config.AddExtensionOption(
    "gpu_execution",
    "Whether to transparently intercept SQL queries and execute them on a Sirius device",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(true),
    SetConnectionLocal);

  add_sirius_option(
    config,
    option_visibility::user,
    "enable_duckdb_fallback",
    "Allow intercepted statements to fall back to DuckDB on planning or execution failure; "
    "DuckDB-only statements are unaffected",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(true),  // literal default: never seed from a process-global that a
                           // prior connection's SET may have mutated
    SetConnectionLocal);

  // Logging configuration
  config.AddExtensionOption("sirius_log_backend",
                            "Logging backend for Sirius (duckdb, spdlog, noop)",
                            LogicalType::VARCHAR,
                            Value(Config::LOG_BACKEND),
                            SetLogBackend);
  config.AddExtensionOption("sirius_log_level",
                            "Log level for Sirius (trace, debug, info, warn, error, critical, off)",
                            LogicalType::VARCHAR,
                            Value(Config::LOG_LEVEL),
                            SetLogLevel);
  config.AddExtensionOption("sirius_log_dir",
                            "Directory for Sirius log files",
                            LogicalType::VARCHAR,
                            Value(Config::LOG_DIR),
                            SetLogDir);
  config.AddExtensionOption("sirius_log_flush_seconds",
                            "Interval in seconds between automatic log flushes (0 disables)",
                            LogicalType::INTEGER,
                            Value::INTEGER(Config::LOG_FLUSH_SECONDS),
                            SetLogFlushSeconds);

  config.AddExtensionOption(
    "hash_partition_bytes",
    "Target size in bytes per hash partition",
    LogicalType::UBIGINT,
    Value::UBIGINT(operator_defaults.hash_partition_bytes),
    SetUnsignedOperatorOption<&sirius::operator_params::hash_partition_bytes, true>);
  config.AddExtensionOption(
    "admission_bytes_per_gpu",
    "Target projected input bytes per device at admission; 0 disables the estimate and "
    "leaves the allocation to topology.gpus_per_query",
    LogicalType::UBIGINT,
    Value::UBIGINT(operator_defaults.admission_bytes_per_gpu),
    SetUnsignedOperatorOption<&sirius::operator_params::admission_bytes_per_gpu, false>);
  config.AddExtensionOption(
    "avg_variable_column_bytes",
    "Per-row width assumed for variable-width columns (VARCHAR, LIST, STRUCT) when "
    "estimating input bytes; must be greater than zero",
    LogicalType::UBIGINT,
    Value::UBIGINT(operator_defaults.avg_variable_column_bytes),
    SetUnsignedOperatorOption<&sirius::operator_params::avg_variable_column_bytes, true>);
  config.AddExtensionOption(
    "enable_runtime_size_estimation",
    "Let a grouped aggregation's PARTITION size itself from a projected input total instead of "
    "waiting for its whole input, turning that hard barrier into a partial one. Off by default",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.enable_runtime_size_estimation),
    SetBooleanOperatorOption<&sirius::operator_params::enable_runtime_size_estimation>);

  add_sirius_option(config,
                    option_visibility::internal,
                    "fuse_merge_pipelines",
                    "toggle merge pipeline fusion",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(true),
                    SetConnectionLocal);
  add_sirius_option(
    config,
    option_visibility::internal,
    "scan_task_batch_size",
    "override the internally derived scan batch target",
    LogicalType::UBIGINT,
    Value::UBIGINT(operator_defaults.scan_task_batch_size),
    SetUnsignedOperatorOption<&sirius::operator_params::scan_task_batch_size, false>);
  add_sirius_option(
    config,
    option_visibility::internal,
    "concat_batch_bytes",
    "override the internally derived CONCAT batch target",
    LogicalType::UBIGINT,
    Value::UBIGINT(operator_defaults.concat_batch_bytes),
    SetUnsignedOperatorOption<&sirius::operator_params::concat_batch_bytes, false>);
  add_sirius_option(
    config,
    option_visibility::internal,
    "enable_decimal_sum_stats_bound",
    "decide decimal SUM widening from base-table statistics at plan time; off measures every "
    "batch",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.enable_decimal_sum_stats_bound),
    SetBooleanOperatorOption<&sirius::operator_params::enable_decimal_sum_stats_bound>);
  add_sirius_option(
    config,
    option_visibility::internal,
    "enable_delim_aggregate_reuse",
    "compute decorrelated subquery aggregates from the delim CTE's outer rows",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.enable_delim_aggregate_reuse),
    SetBooleanOperatorOption<&sirius::operator_params::enable_delim_aggregate_reuse>);
  add_sirius_option(
    config,
    option_visibility::internal,
    "enable_equal_join_sharing",
    "compute two equal joins under one operator once, as a materialized CTE",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.enable_equal_join_sharing),
    SetBooleanOperatorOption<&sirius::operator_params::enable_equal_join_sharing>);
  add_sirius_option(
    config,
    option_visibility::internal,
    "enable_subquery_aggregate_reuse",
    "let the outer query reuse the aggregates an IN subquery computes",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.enable_subquery_aggregate_reuse),
    SetBooleanOperatorOption<&sirius::operator_params::enable_subquery_aggregate_reuse>);
  add_sirius_option(
    config,
    option_visibility::internal,
    "enable_exists_minmax_rewrite",
    "rewrite sibling EXISTS/NOT EXISTS on a key and a value inequality into one MIN/MAX scan",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.enable_exists_minmax_rewrite),
    SetBooleanOperatorOption<&sirius::operator_params::enable_exists_minmax_rewrite>);
  add_sirius_option(
    config,
    option_visibility::internal,
    "enable_subquery_key_carry",
    "carry a correlated subquery's keys to the tables an equality ties to them",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.enable_subquery_key_carry),
    SetBooleanOperatorOption<&sirius::operator_params::enable_subquery_key_carry>);
  add_sirius_option(
    config,
    option_visibility::internal,
    "enable_exists_from_aggregate",
    "answer a correlated EXISTS from a scalar aggregate subquery over the same rows",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.enable_exists_from_aggregate),
    SetBooleanOperatorOption<&sirius::operator_params::enable_exists_from_aggregate>);

  // Test injections, read by transparent::latch_replay_injections and the execution window.
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_gpu_task_oom",
                    "latched execution test injection",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(0));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_gpu_task_retry_limit",
                    "latched execution test injection",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(100));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_gpu_task_retry_backoff_ms",
                    "latched execution test injection",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(50));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_override_read_only",
                    "latched execution test injection",
                    LogicalType::BOOLEAN,
                    Value());
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_transaction_mismatch",
                    "latched execution test injection",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_interrupt_before_replay",
                    "latched execution test injection",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_non_rollbackable_state",
                    "latched execution test injection",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_transparent_gpu_error",
                    "force transparent device execution to fail at runtime with this message",
                    LogicalType::VARCHAR,
                    Value(""));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_internal_start_mode",
                    "component-only internal transaction start probe: read_only or read_write",
                    LogicalType::VARCHAR,
                    Value("read_only"));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_sync_cpu_replay",
                    "wait at the CPU replay test rendezvous after this window releases its slot",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_cleanup_failure",
                    "fail the per-query cleanup of the next execution window",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_mark_runtime_unavailable_before_window",
                    "latch runtime unavailability immediately before execution-window entry",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));
}

struct SiriusRuntimeReady : ObjectCacheEntry {
  static constexpr char const* KEY = "sirius_runtime_ready";
  std::string GetObjectType() override { return KEY; }
  optional_idx GetEstimatedCacheMemory() const override { return optional_idx(); }
};

// The optimizers whose output Sirius cannot plan are turned off once, database-wide, when Sirius
// loads: the set is read locklessly by every connection's optimizer, so it must not change per
// query.
static void publish_transparent_optimizer_mask(DBConfig& config)
{
  auto& live   = config.options.disabled_optimizers;
  auto updated = live;
  updated.insert(OptimizerType::IN_CLAUSE);
  updated.insert(OptimizerType::COMPRESSED_MATERIALIZATION);
  updated.insert(sirius::planner::unsupported_optimizers.begin(),
                 sirius::planner::unsupported_optimizers.end());
  updated.insert(OptimizerType::LATE_MATERIALIZATION);
  live.swap(updated);
}

static void LoadInternal(ExtensionLoader& loader)
{
  logging_load_transaction logging_transaction;
  sirius::util::install_segfault_backtrace_handler();

  auto& db     = loader.GetDatabaseInstance();
  auto& config = DBConfig::GetConfig(db);

  sirius::util::scoped_process_affinity const process_affinity;

  auto callback              = make_shared_ptr<duckdb::SiriusContextExtensionCallback>(&db);
  auto* callback_ptr         = callback.get();
  bool const sirius_disabled = callback_ptr->is_disabled();

  if (!sirius_disabled) { callback_ptr->initialize_context(); }
  config.GetCallbackManager().Register(std::move(callback));

  SiriusRegistration::InitialGPUConfigs(config, callback_ptr->get_operator_defaults());
  SiriusRegistration::RegisterGPUFunctions(db);

  OptimizerExtension opt_ext;
  opt_ext.pre_optimize_function = sirius::transparent::sirius_pre_optimizer_hook;
  opt_ext.optimize_function     = sirius::transparent::sirius_optimizer_hook;
  OptimizerExtension::Register(config, std::move(opt_ext));

  for (auto& ctx : ConnectionManager::Get(db).GetConnectionList()) {
    callback_ptr->OnConnectionOpened(*ctx);
  }

  if (!sirius_disabled) {
    publish_transparent_optimizer_mask(config);
    db.GetObjectCache().Put(SiriusRuntimeReady::KEY, make_shared_ptr<SiriusRuntimeReady>());
  }
  logging_transaction.commit();
}

}  // namespace duckdb

namespace sirius {

void register_duckdb_extension(duckdb::ExtensionLoader& loader) { duckdb::LoadInternal(loader); }

}  // namespace sirius
