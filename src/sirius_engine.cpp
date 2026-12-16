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

#include "sirius_engine.hpp"

#include "duckdb/execution/execution_context.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/settings.hpp"
#include "duckdb/parallel/thread_context.hpp"
#include "log/logging.hpp"
#include "op/sirius_physical_cte.hpp"
#include "op/sirius_physical_operator_type.hpp"
#include "op/sirius_physical_partition.hpp"
#include "op/sirius_physical_result_collector.hpp"
#include "pipeline/repository_wiring.hpp"
#include "pipeline/sirius_pipeline_converter.hpp"
#include "pipeline/sirius_plan_printer.hpp"
#include "planner/gpu_admission.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "sirius/exception.hpp"
#include "sirius_config.hpp"
#include "sirius_context.hpp"

#include "accel/memory_space.hpp"

#include <algorithm>
#include <chrono>
#include <future>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace sirius {

namespace {

duckdb::SiriusContext& runtime_for(duckdb::ClientContext& context)
{
  if (not context.registered_state) {
    throw invalid_input_exception("Sirius context is not registered.");
  }

  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (not sirius_ctx or not sirius_ctx->is_initialized()) {
    throw invalid_input_exception("Sirius context is not initialized.");
  }

  return *sirius_ctx;
}

sirius_engine::execution_inputs inputs_for(duckdb::ClientContext& context)
{
  return sirius_engine::execution_inputs{
    duckdb::query_operator_options(context),
    planner::sirius_physical_plan_generator::merge_fusion_enabled(context)};
}

sirius_engine::execution_inputs validated_inputs(sirius_engine::execution_inputs inputs)
{
  if (!inputs.operator_options)
    throw invalid_input_exception("execution requires operator options");
  return inputs;
}

}  // namespace

sirius_engine::sirius_engine(duckdb::ClientContext& context, sirius::query_id_t query_id)
  : sirius_engine(runtime_for(context), query_id, inputs_for(context))
{
}

sirius_engine::sirius_engine(const duckdb::SiriusContext::ActiveQuery& window,
                             execution_inputs inputs)
  : sirius_engine(window.runtime(), window.query_id(), std::move(inputs))
{
}

sirius_engine::sirius_engine(duckdb::SiriusContext& runtime,
                             query_id_t query_id,
                             execution_inputs inputs)
  : runtime_(runtime), inputs_(validated_inputs(std::move(inputs))), query_id_(query_id)
{
}

sirius_engine::~sirius_engine()
{
  // The engine is the execution owner of the physical plan. Retire asynchronous users here,
  // including partially initialized executions, before member destruction can release operators.
  if (runtime_.is_initialized()) {
    try {
      runtime_.retire_query_work(query_id_,
                                 duckdb::SiriusContext::query_retirement_mode::cancelled);
    } catch (...) {
      // The registry retains the plan if retirement fails. Do not free resources whose
      // borrowers cannot be proved idle; the shutdown path retires them after worker joins.
      runtime_.mark_runtime_unavailable();
    }
  }
}

void sirius_engine::quiesce_plan_users()
{
  if (plan_users_quiescent_) return;
  runtime_.retire_query_work(query_id_, duckdb::SiriusContext::query_retirement_mode::cancelled);
  // A late fatal finalize still affects runtime health after another query failure won.
  if (query_) {
    pipeline::report_finalize_failures(
      query_->get_pipelines(), runtime_.get_query_lifecycle_registry(), query_id_);
  }
  plan_users_quiescent_ = true;
}

void sirius_engine::reset()
{
  quiesce_plan_users();
  // Before the plan: the query indexes it, so it must not outlive a plan swap.
  query_.reset();
  sirius_physical_plan = nullptr;
  sirius_owned_plan.reset();
  sirius_root_pipelines.clear();
  root_pipeline_idx = 0;
  total_pipelines   = 0;
  sirius_pipelines.clear();
  new_scheduled.clear();
  repository_wirings.clear();
}

void sirius_engine::cancel_tasks()
{
  sirius_pipelines.clear();
  sirius_root_pipelines.clear();
}

bool sirius_engine::has_result_collector()
{
  return sirius_physical_plan->type == op::SiriusPhysicalOperatorType::RESULT_COLLECTOR;
}

duckdb::unique_ptr<duckdb::QueryResult> sirius_engine::get_result()
{
  D_ASSERT(has_result_collector());
  if (!sirius_physical_plan) { throw invalid_input_exception("sirius_physical_plan is NULL"); }

  auto& result_collector =
    sirius_physical_plan.get()->Cast<op::sirius_physical_materialized_collector>();
  duckdb::unique_ptr<duckdb::QueryResult> res = result_collector.get_result();
  return res;
}

void sirius_engine::initialize(duckdb::unique_ptr<op::sirius_physical_operator> plan)
{
  SIRIUS_LOG_DEBUG("Initializing sirius_engine");
  reset();
  sirius_owned_plan = std::shared_ptr<op::sirius_physical_operator>(plan.release());
  runtime_.get_query_lifecycle_registry().retain_resources(query_id_, sirius_owned_plan);
  initialize_internal(*sirius_owned_plan);
}

void sirius_engine::execute()
{
  // This query's completion signal. Owned here, shared down to every task via its pipeline's
  // global state, so no cross-query subsystem holds a "current query" handler.
  completion_handler_ = runtime_.window_completion(query_id_);
  if (!completion_handler_) {
    throw std::logic_error("execution requires a live window completion handler");
  }
  auto* registry                       = &runtime_.get_query_lifecycle_registry();
  completion_handler_->execution_owner = std::this_thread::get_id();
  auto future                          = completion_handler_->get_awaitable();

  plan_users_quiescent_ = false;
  // Create the query with the pipelines. It is owned here, alongside the plan it indexes.
  try {
    completion_handler_->run_startup([&] {
      if (completion_handler_->interrupted && completion_handler_->interrupted())
        throw duckdb::InterruptException();
      query_ = runtime_.create_query(
        std::move(new_scheduled), query_id_, completion_handler_, completion_handler_->interrupted);
      // create_query stamped the scheduler priorities the spill order reads; the scheduler starts
      // after this.
      if (auto repo_manager = runtime_.get_data_repository_manager(query_id_)) {
        runtime_.get_data_repository_registry().set_spill_order(
          query_id_,
          std::make_shared<const sirius::data::data_repository_manager_registry::spill_order_fn>(
            pipeline::make_spill_order(repository_wirings, *repo_manager)));
      }
      repository_wirings.clear();
      runtime_.get_task_scheduler().start_query(*query_);
    });
  } catch (...) {
    // Prepare/start failures and asynchronous failures compete for the same terminal winner.
    completion_handler_->report_error(std::current_exception());
  }
  try {
    // Poll cancellation and runtime health while the query runs. Either one fails the query
    // through its completion handler, so the first execution error is the one reported.
    while (future.wait_for(std::chrono::milliseconds(25)) != std::future_status::ready) {
      try {
        if (completion_handler_->interrupted && completion_handler_->interrupted())
          throw duckdb::InterruptException();
        if (runtime_.get_runtime_health() == duckdb::SiriusContext::runtime_health::UNAVAILABLE)
          runtime_.throw_runtime_unavailable();
      } catch (...) {
        completion_handler_->report_error(std::current_exception());
        break;
      }
    }
    future.get();
    if (runtime_.get_runtime_health() == duckdb::SiriusContext::runtime_health::UNAVAILABLE)
      runtime_.throw_runtime_unavailable();
    runtime_.retire_query_work(query_id_, duckdb::SiriusContext::query_retirement_mode::completed);
    // No finish transition is running past the work barrier. One that failed after success was
    // signalled had its report dropped, so it fails the query here.
    if (query_) { pipeline::rethrow_finalize_failure(query_->get_pipelines()); }
    plan_users_quiescent_ = true;
  } catch (const std::exception& e) {
    registry->report_failure(std::current_exception(), query_id_);
    log::log_noexcept([&] { SIRIUS_LOG_ERROR("Error executing query: {}", e.what()); });
    // Retire asynchronous borrowers before the execution window can release repositories.
    quiesce_plan_users();
    throw;
  } catch (...) {
    registry->report_failure(std::current_exception(), query_id_);
    log::log_noexcept([&] { SIRIUS_LOG_ERROR("Unknown error executing query"); });
    quiesce_plan_users();
    throw;
  }

  // All tasks completed — operators and pipelines are still alive here.
  // Warn about any intermediate operators that were never finalized.
  if (query_) {
    for (const auto& pipeline : query_->get_pipelines()) {
      for (const auto& op_ref : pipeline->get_operators()) {
        const auto& op = op_ref.get();
        if (!op.finalized.load()) {
          SIRIUS_LOG_WARN("[execute] operator '{}' (id={}) was not finalized",
                          op.get_name(),
                          op.get_operator_id());
        }
      }
    }
  }
}

void sirius_engine::initialize_internal(op::sirius_physical_operator& plan)
{
  sirius_physical_plan = &plan;

  // Admit the query here, before anything downstream is built, so that the build context and
  // partition->device routing both derive from this one list.
  auto const full_gpu_count       = planner::runtime_gpu_ids(runtime_).size();
  std::vector<int> active_gpu_ids = planner::admitted_gpu_ids(
    plan, planner::admission_candidate_gpu_ids(runtime_), *inputs_.operator_options);
  if (active_gpu_ids.empty()) {
    throw sirius::invalid_input_exception("no device is available to run query {}", query_id_);
  }
  runtime_.get_task_creator().set_active_gpu_ids(query_id_, active_gpu_ids, full_gpu_count);
  try {
    std::string gpu_list;
    for (auto id : active_gpu_ids) {
      if (!gpu_list.empty()) { gpu_list += ", "; }
      gpu_list += std::to_string(id);
    }
    SIRIUS_LOG_INFO(
      "[gpu_alloc] query allocated {} device(s): [{}]", active_gpu_ids.size(), gpu_list);
  } catch (...) {  // best-effort observability
  }

  // Create the plan-time context with one immutable snapshot of query policy.
  const pipeline::pipeline_build_context build_ctx{std::move(active_gpu_ids),
                                                   inputs_.operator_options};
  sirius::planner::sirius_physical_plan_generator::set_parent_ops(*sirius_physical_plan,
                                                                  /*parent=*/nullptr);
  sirius::planner::sirius_physical_plan_generator::mark_fusable_merge_pipelines(
    *sirius_physical_plan, inputs_.fuse_merges);

  // Build meta-pipeline tree from operator plan
  pipeline::sirius_pipeline_build_state state;
  auto root_pipeline = std::make_shared<pipeline::sirius_meta_pipeline>(build_ctx, state, nullptr);
  root_pipeline->build(*sirius_physical_plan);
  root_pipeline->ready();
  root_pipeline->get_pipelines(sirius_root_pipelines, false);
  root_pipeline_idx = 0;

  // Convert meta-pipelines into execution-ready pipelines
  pipeline::sirius_pipeline_converter converter(build_ctx);
  auto result = converter.convert(*root_pipeline);

  auto repo_manager = runtime_.get_data_repository_manager(query_id_);
  if (!repo_manager) {
    throw sirius::internal_exception(
      "sirius_engine::initialize_internal: no data repository manager registered for query {}; "
      "the engine must run inside a SiriusContext execution window",
      query_id_);
  }

  // Materialize plan-time wiring descriptors into runtime repositories and ports.
  pipeline::materialize_repository_wiring(result.repository_wirings, *repo_manager);

  new_scheduled      = std::move(result.scheduled_pipelines);
  repository_wirings = std::move(result.repository_wirings);
  total_pipelines    = result.meta_pipeline_count;

  // Collect all pipelines for progress tracking
  root_pipeline->get_pipelines(sirius_pipelines, true);
  SIRIUS_LOG_DEBUG("total_pipelines = {}", sirius_pipelines.size());

  // Auto-log the enriched query plan
  pipeline::sirius_plan_printer plan_printer(new_scheduled);
  SIRIUS_LOG_INFO("Query Plan:\n{}", plan_printer.render());
}

}  // namespace sirius
