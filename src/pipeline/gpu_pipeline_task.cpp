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


#include "pipeline/gpu_pipeline_task.hpp"

#include "accel/errors.hpp"
#include "accel/memory_space.hpp"
#include "data/data_batch_utils.hpp"
#include "log/logging.hpp"
#include "memory/size_arithmetic.hpp"
#include "pipeline/oom_reschedule_exception.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace sirius {
namespace pipeline {

namespace {

void log_operator_data(const op::sirius_physical_operator& op,
                       const op::operator_data& data,
                       const sirius_pipeline* pipeline,
                       uint64_t task_id,
                       const char* label,
                       const std::string& extra_info = "")
{
  std::string batch_rows = "";
  size_t total_bytes     = 0;
  size_t num_batches     = 0;

  if (auto* p_data = dynamic_cast<const op::pipelineable_operator_data*>(&data)) {
    const auto& batches = p_data->get_read_only_batches();
    num_batches         = batches.size();
    for (auto const& batch : batches) {
      auto const* data = batch.get_data();
      if (!data) { continue; }
      if (auto const rows = sirius::representation_num_rows(*data)) {
        batch_rows += std::to_string(*rows) + "  ";
      } else {
        batch_rows += "?  ";
      }
      total_bytes = memory::saturating_add(total_bytes, data->get_size_in_bytes());
    }
  } else {
    SIRIUS_LOG_TRACE("Pipeline {}: operator {} (id={}) task={} {} non-pipelineable data. {}",
                     pipeline->get_pipeline_id(),
                     op.get_name(),
                     op.get_operator_id(),
                     task_id,
                     label,
                     extra_info);
    return;
  }

  SIRIUS_LOG_TRACE(
    "Pipeline {}: operator {} (id={}) task={} {} {} batches, num rows: {}, "
    "size: {} bytes ({:.2f} MB). {}",
    pipeline->get_pipeline_id(),
    op.get_name(),
    op.get_operator_id(),
    task_id,
    label,
    num_batches,
    batch_rows,
    total_bytes,
    static_cast<double>(total_bytes) / (1024.0 * 1024.0),
    extra_info);
}

std::unique_ptr<op::operator_data> run_one_operator(op::sirius_physical_operator& op,
                                                    op::operator_data& operator_input_data,
                                                    const sirius_pipeline* pipeline,
                                                    uint64_t task_id,
                                                    op::delivery_metadata delivery,
                                                    std::size_t allocated_bytes)
{
  log_operator_data(op, operator_input_data, pipeline, task_id, "executing on");

  auto start = std::chrono::high_resolution_clock::now();
  std::unique_ptr<op::operator_data> operator_output_data;
  try {
    // Never trust delivery metadata inherited from an upstream task.
    operator_input_data.set_delivery(delivery);
    operator_output_data = op.execute(operator_input_data);
  } catch (const std::exception& ex) {
    SIRIUS_LOG_WARN("Pipeline {}: {} (id={}) threw during execute: {}",
                    pipeline->get_pipeline_id(),
                    op.get_name(),
                    op.get_operator_id(),
                    ex.what());
    throw;
  }
  auto end      = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

  std::string extra_info = std::format("execution time: {:.2f} ms, allocated: {} bytes ({:.2f} MB)",
                                       duration.count() / 1000.0,
                                       allocated_bytes,
                                       static_cast<double>(allocated_bytes) / (1024.0 * 1024.0));
  log_operator_data(op, *operator_output_data, pipeline, task_id, "produced", extra_info);
  return operator_output_data;
}

}  // namespace

std::size_t gpu_pipeline_task_local_state::get_estimated_bytes_to_materialize_input(
  const sirius::accel::memory_space* target_space) const
{
  std::size_t input_size   = 0;
  auto* pipelineable_input = dynamic_cast<const op::pipelineable_operator_data*>(_input_data.get());
  if (pipelineable_input) {
    for (const auto& ro : pipelineable_input->get_read_only_batches()) {
      if (!ro.get_data()) { continue; }
      const bool non_device  = ro.get_current_tier() != sirius::accel::tier::DEVICE;
      const bool cross_space = target_space != nullptr && ro.get_memory_space() != nullptr &&
                               ro.get_memory_space()->get_id() != target_space->get_id();
      if (non_device || cross_space) {
        input_size = memory::saturating_add(input_size, ro.get_data()->get_size_in_bytes());
      }
    }
  }
  return input_size;
}

gpu_pipeline_task::gpu_pipeline_task(
  uint64_t task_id,
  std::vector<sirius::accel::data_repository*> data_repos,
  std::unique_ptr<sirius_pipeline_task_local_state> local_state,
  std::shared_ptr<sirius_pipeline_task_global_state> global_state)
  : sirius_pipeline_itask(task_id, std::move(local_state), std::move(global_state)),
    _data_repos(std::move(data_repos))
{
  // Subscribe to all input data_batches
  auto& ls = _local_state->cast<gpu_pipeline_task_local_state>();
  if (ls._input_data) {
    auto* pipelineable_input =
      dynamic_cast<const op::pipelineable_operator_data*>(ls._input_data.get());
    if (pipelineable_input) {
      for (const auto& batch : pipelineable_input->get_data_batches()) {
        if (batch) {
          batch->subscribe();
          _subscribed_batches.push_back(batch);
        }
      }
    }
  }
  if (auto* pipeline = _global_state->cast<gpu_pipeline_task_global_state>().get_pipeline()) {
    pipeline->mark_task_created();
  }
}

gpu_pipeline_task::~gpu_pipeline_task()
{
  for (const auto& weak_batch : _subscribed_batches) {
    auto batch = weak_batch.lock();
    if (!batch) { continue; }
    try {
      batch->unsubscribe();
    } catch (...) {
      // The destructor must not throw; log if possible.
      SIRIUS_LOG_WARN("gpu_pipeline_task: unsubscribe failed for batch {}", batch->get_batch_id());
    }
  }
  _subscribed_batches.clear();

  if (_global_state == nullptr) { return; }
  auto* pipeline = _global_state->cast<gpu_pipeline_task_global_state>().get_pipeline();
  if (pipeline == nullptr) { return; }
  try {
    pipeline->mark_task_completed();
  } catch (...) {
    // Completing the last task finalizes the pipeline's operators, which can throw. An exception
    // leaving this destructor would terminate the process, so fail the task's query instead.
    auto error = std::current_exception();
    if (auto completion = get_completion_handler()) {
      completion->report_error(error, transparent::late_failure_cause::gpu_error);
    }
    log::log_noexcept([&] {
      try {
        std::rethrow_exception(error);
      } catch (std::exception const& e) {
        SIRIUS_LOG_ERROR("gpu_pipeline_task: completing task {} of pipeline {} failed: {}",
                         get_task_id(),
                         pipeline->get_pipeline_id(),
                         e.what());
      } catch (...) {
        SIRIUS_LOG_ERROR("gpu_pipeline_task: completing task {} of pipeline {} failed",
                         get_task_id(),
                         pipeline->get_pipeline_id());
      }
    });
  }
}

const sirius_pipeline* gpu_pipeline_task::get_pipeline() const
{
  return _global_state->cast<gpu_pipeline_task_global_state>().get_pipeline();
}

std::size_t gpu_pipeline_task::allocated_bytes() const noexcept
{
  return _reservation ? _reservation->allocated_bytes() : 0;
}

std::unique_ptr<op::operator_data> gpu_pipeline_task::compute_task()
{
  auto pipeline     = _global_state->cast<gpu_pipeline_task_global_state>().get_pipeline();
  auto& local_state = _local_state->cast<gpu_pipeline_task_local_state>();
  auto operator_input_output_data = std::move(local_state._input_data);
  if (not pipeline) { throw std::invalid_argument("task global state has null pipeline"); }
  op::delivery_metadata const delivery{local_state.original_task_id.value_or(get_task_id()),
                                       local_state.retry_count};
  auto operators   = pipeline->get_operators();
  auto start_index = local_state._start_operator_index;

  if (start_index > 0) {
    SIRIUS_LOG_INFO("Pipeline {}: resuming task {} from operator index {} (of {})",
                    pipeline->get_pipeline_id(),
                    get_task_id(),
                    start_index,
                    operators.size());
  }

  for (size_t i = start_index; i < operators.size(); i++) {
    auto& op = operators[i].get();
    try {
      if (auto completion = get_completion_handler(); completion && completion->injections) {
        auto const& inject = *completion->injections;
        if (inject.gpu_task_oom &&
            completion->injected_oom_attempts.fetch_add(1) < inject.gpu_task_oom)
          throw sirius::accel::out_of_memory("injected device task OOM");
      }
      operator_input_output_data = run_one_operator(
        op, *operator_input_output_data, pipeline, get_task_id(), delivery, allocated_bytes());
    } catch (const sirius::accel::out_of_memory& oom) {
      auto peak_bytes = allocated_bytes();
      // Exclude the bytes spent materializing the input, clamping to zero.
      auto const bytes_to_materialize_input =
        local_state.get_reservation_size_info()->bytes_to_materialize_input;
      peak_bytes = peak_bytes > bytes_to_materialize_input ? peak_bytes - bytes_to_materialize_input
                                                           : 0;
      auto const requested_bytes = oom.requested_bytes();
      std::optional<std::size_t> retry_requested_bytes;
      if (requested_bytes > 0) { retry_requested_bytes = requested_bytes; }
      size_t reservation_bytes =
        _local_state->cast<gpu_pipeline_task_local_state>().get_reservation_bytes();
      local_state.update_retry_reservation_floor_after_oom(
        reservation_bytes, allocated_bytes(), retry_requested_bytes);
      SIRIUS_LOG_WARN(
        "Pipeline {}: OOM at operator {} (id={}, index {}/{}), requested {} bytes, "
        "allocated {} bytes, reservation {} bytes, rescheduling task {}",
        pipeline->get_pipeline_id(),
        op.get_name(),
        op.get_operator_id(),
        i,
        operators.size(),
        requested_bytes,
        peak_bytes,
        reservation_bytes,
        get_task_id());

      auto const& res_info = local_state.get_reservation_size_info();
      if (!res_info->exclude_from_history) {
        auto& global = _global_state->cast<gpu_pipeline_task_global_state>();
        global.get_memory_history().record_on_failure(res_info->input_basis, peak_bytes);
      }

      throw oom_reschedule_exception(
        std::move(operator_input_output_data),
        i,
        "OOM at operator " + op.get_name() + " (index " + std::to_string(i) + ")");
    }
  }

  return operator_input_output_data;
}

void gpu_pipeline_task::publish_output(op::operator_data& output_data)
{
  auto pipeline       = _global_state->cast<gpu_pipeline_task_global_state>().get_pipeline();
  auto sink_operators = pipeline->get_sink();
  if (!sink_operators) { throw std::runtime_error("Sink operator not found"); }
  auto const sink_start = std::chrono::high_resolution_clock::now();
  sink_operators.get()->sink(output_data);
  auto const sink_duration = std::chrono::duration_cast<std::chrono::microseconds>(
    std::chrono::high_resolution_clock::now() - sink_start);
  SIRIUS_LOG_TRACE("Pipeline {}: operator {} (id={}) sink execution time: {:.2f} ms",
                   pipeline->get_pipeline_id(),
                   sink_operators->get_name(),
                   sink_operators->get_operator_id(),
                   sink_duration.count() / 1000.0);
}

void gpu_pipeline_task::execute()
{
  auto& local_state = _local_state->cast<gpu_pipeline_task_local_state>();
  auto pipeline     = _global_state->cast<gpu_pipeline_task_global_state>().get_pipeline();

  _reservation = local_state.release_reservation();
  if (!_reservation) { throw std::runtime_error("pipeline task requires a memory reservation"); }
  auto const reservation_bytes = _reservation->size();
  const auto* requested_memory_space = &_reservation->get_memory_space();

  if (!local_state._input_data) {
    throw std::runtime_error("gpu_pipeline_task::execute: input_data is null");
  }

  try {
    local_state._input_data->prepare_for_processing(requested_memory_space);
  } catch (const sirius::accel::out_of_memory& oom) {
    std::optional<std::size_t> retry_requested_bytes;
    if (oom.requested_bytes() > 0) { retry_requested_bytes = oom.requested_bytes(); }
    local_state.update_retry_reservation_floor_after_oom(
      reservation_bytes, allocated_bytes(), retry_requested_bytes);
    // Preparation allocates the materialized input, which the history excludes, so the attempt
    // records no operator peak.
    const auto& res_info = local_state.get_reservation_size_info();
    if (!res_info->exclude_from_history) {
      auto& global = _global_state->cast<gpu_pipeline_task_global_state>();
      global.get_memory_history().record_on_failure(res_info->input_basis, 0);
    }
    SIRIUS_LOG_ERROR("Pipeline {}: OOM preparing batches for processing",
                     pipeline->get_pipeline_id());
    throw oom_reschedule_exception(
      std::move(local_state._input_data),
      local_state._start_operator_index,
      std::string("OOM while preparing batches for processing: ") + oom.what());
  } catch (const std::exception& e) {
    SIRIUS_LOG_ERROR("Unknown error in prepare_for_processing for pipeline {}: {}",
                     pipeline->get_pipeline_id(),
                     e.what());
    throw;
  }

  auto input_basis = local_state.get_reservation_size_info()->input_basis;
  std::unique_ptr<op::operator_data> output_data = compute_task();
  if (!output_data) { return; }
  publish_output(*output_data);

  // Measured after publish_output so the history also covers what the sink allocated.
  auto peak_bytes = allocated_bytes();
  auto const bytes_to_materialize_input =
    local_state.get_reservation_size_info()->bytes_to_materialize_input;
  peak_bytes =
    peak_bytes > bytes_to_materialize_input ? peak_bytes - bytes_to_materialize_input : 0;
  std::size_t output_bytes = 0;
  if (auto* pipelineable_output =
        dynamic_cast<const op::pipelineable_operator_data*>(output_data.get())) {
    for (const auto& batch : pipelineable_output->get_read_only_batches()) {
      if (!batch.get_data()) { continue; }
      output_bytes = memory::saturating_add(output_bytes, batch.get_data()->get_size_in_bytes());
    }
  }
  auto& global = _global_state->cast<gpu_pipeline_task_global_state>();
  // Only a task that starts at operator 0 keeps the original input, so only it informs the ratio.
  bool const ratio_eligible = local_state._start_operator_index == 0;
  bool const peak_eligible  = !local_state.get_reservation_size_info()->exclude_from_history;
  global.get_memory_history().record(
    {input_basis, peak_bytes, output_bytes, ratio_eligible, peak_eligible});
  SIRIUS_LOG_TRACE(
    "Pipeline {}: memory history record - task={}, input_basis={}, output_bytes={}, "
    "reservation_bytes={}, peak_bytes={}",
    pipeline->get_pipeline_id(),
    _task_id,
    input_basis,
    output_bytes,
    reservation_bytes,
    peak_bytes);
}

std::size_t gpu_pipeline_task::get_input_size() const
{
  auto& local_state      = _local_state->cast<gpu_pipeline_task_local_state>();
  std::size_t input_size = 0;
  if (!local_state._input_data) { return 0; }
  auto* pipelineable_input =
    dynamic_cast<const op::pipelineable_operator_data*>(local_state._input_data.get());
  if (!pipelineable_input) { return 0; }
  for (const auto& batch : pipelineable_input->get_read_only_batches()) {
    if (!batch.get_data()) { continue; }
    input_size = memory::saturating_add(input_size, batch.get_data()->get_size_in_bytes());
  }
  return input_size;
}

pipeline::reservation_size_info gpu_pipeline_task::get_estimated_reservation_size_info(
  const sirius::accel::memory_space* target_space) const
{
  auto& ls                         = _local_state->cast<gpu_pipeline_task_local_state>();
  auto& gs                         = _global_state->cast<gpu_pipeline_task_global_state>();
  std::size_t input_basis          = ls.get_task_consumption_basis();
  std::size_t bytes_to_materialize = ls.get_estimated_bytes_to_materialize_input(target_space);
  // An input that excludes its task from the history is sized by the operators each time.
  const bool exclude_from_history = ls._input_data && ls._input_data->exclude_from_memory_history();
  std::optional<std::size_t> peak_opt;
  if (!exclude_from_history) {
    peak_opt = gs.get_memory_history().estimate_peak_memory(input_basis);
  }
  const auto input_type =
    ls._input_data ? ls._input_data->get_type() : op::operator_data_type::BASE;
  const bool input_resident = ls._input_data && ls._input_data->is_resident();

  std::size_t num_batches = 0;
  if (auto* pd = dynamic_cast<const op::pipelineable_operator_data*>(ls._input_data.get())) {
    num_batches = pd->get_data_batches().size();
  }
  const op::input_stats stats{.num_batches       = num_batches,
                              .bytes             = input_basis,
                              .type              = input_type,
                              .resident          = input_resident,
                              .working_set_bytes = input_basis};

  pipeline::reservation_size_info info;
  info.input_basis                = input_basis;
  info.bytes_to_materialize_input = bytes_to_materialize;
  info.retry_reservation_floor    = ls.get_retry_reservation_floor();
  info.had_history                = peak_opt.has_value();
  info.exclude_from_history       = exclude_from_history;

  if (peak_opt.has_value()) {
    info.peak_memory_estimate = *peak_opt;
  } else {
    std::size_t max_estimate = 0;
    if (auto* pipeline = gs.get_pipeline()) {
      for (auto& op_ref : pipeline->get_operators()) {
        max_estimate = std::max(max_estimate, op_ref.get().no_history_peak_memory_estimate(stats));
      }
    }
    // Fall back to twice the input when no operator supplies a positive estimate.
    info.peak_memory_estimate =
      (max_estimate > 0) ? max_estimate : memory::saturating_mul(input_basis, 2);
  }

  auto const normal_reservation =
    memory::saturating_add(info.peak_memory_estimate, bytes_to_materialize);
  info.reservation_size = std::max(normal_reservation, info.retry_reservation_floor);
  return info;
}

std::vector<op::sirius_physical_operator*> gpu_pipeline_task::get_output_consumers()
{
  std::vector<op::sirius_physical_operator*> output_consumers;
  if (_global_state == nullptr ||
      _global_state->cast<gpu_pipeline_task_global_state>().get_pipeline() == nullptr) {
    return output_consumers;
  }
  return _global_state->cast<gpu_pipeline_task_global_state>()
    .get_pipeline()
    ->get_output_consumers();
}

std::unique_ptr<gpu_pipeline_task> gpu_pipeline_task::create_rescheduled_task(
  uint64_t task_id, std::unique_ptr<sirius_pipeline_task_local_state> local_state)
{
  return std::make_unique<gpu_pipeline_task>(
    task_id, _data_repos, std::move(local_state), get_shared_global_state());
}

exec::index_keys index_keys_for(const sirius::parallel::itask& task)
{
  if (const auto* gpu_task = dynamic_cast<const gpu_pipeline_task*>(&task)) {
    const exec::queue_priority priority = gpu_task->get_priority();

    exec::query_key query_id         = 0;
    exec::operator_key operator_type = op::SiriusPhysicalOperatorType::INVALID;
    if (const auto* pipe = gpu_task->get_pipeline()) {
      query_id = static_cast<exec::query_key>(sirius::value_of(pipe->get_query_id()));
      if (auto source = pipe->get_source()) { operator_type = source->type; }
    }

    const auto pref = gpu_task->get_preferred_device_id();
    return exec::index_keys{priority,
                            operator_type,
                            query_id,
                            pref.has_value() ? pref.value() : exec::no_preferred_device};
  }

  return exec::index_keys{std::numeric_limits<exec::queue_priority>::max(),
                          op::SiriusPhysicalOperatorType::INVALID,
                          0,
                          exec::no_preferred_device};
}

}  // namespace pipeline
}  // namespace sirius
