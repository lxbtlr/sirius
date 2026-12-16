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

#include "planner/gpu_admission.hpp"

#include "log/logging.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_operator_type.hpp"
#include "op/sirius_physical_result_collector.hpp"
#include "op/sirius_physical_table_scan.hpp"
#include "sirius_config.hpp"
#include "sirius_context.hpp"

#include "accel/memory_space.hpp"
#include <duckdb/main/client_context.hpp>

#include <algorithm>
#include <exception>
#include <new>
#include <string>
#include <vector>

namespace sirius::planner {

namespace {

/// Visit every operator reachable from @p node whose type @p wanted accepts. The descent is
/// the one for_each_gpu_scan documents.
void for_each_operator_of(const op::sirius_physical_operator& node,
                          absl::FunctionRef<bool(op::SiriusPhysicalOperatorType)> wanted,
                          absl::FunctionRef<void(const op::sirius_physical_operator&)> visit)
{
  if (wanted(node.type)) { visit(node); }

  for (auto& child : node.children) {
    if (child) { for_each_operator_of(*child, wanted, visit); }
  }

  if (node.type == op::SiriusPhysicalOperatorType::RESULT_COLLECTOR) {
    auto& rc = node.Cast<op::sirius_physical_result_collector>();
    for_each_operator_of(rc.plan, wanted, visit);
  }
}

}  // namespace

void for_each_gpu_scan(const op::sirius_physical_operator& node,
                       absl::FunctionRef<void(const op::sirius_physical_operator&)> visit)
{
  for_each_operator_of(
    node,
    [](op::SiriusPhysicalOperatorType type) {
      return type == op::SiriusPhysicalOperatorType::TABLE_SCAN;
    },
    visit);
}

void collect_gpu_scans(const op::sirius_physical_operator& node,
                       std::vector<const op::sirius_physical_operator*>& out)
{
  for_each_gpu_scan(node,
                    [&out](const op::sirius_physical_operator& scan) { out.push_back(&scan); });
}

void collect_admission_inputs(const op::sirius_physical_operator& node,
                              std::vector<const op::sirius_physical_operator*>& out)
{
  for_each_operator_of(
    node,
    [](op::SiriusPhysicalOperatorType type) {
      return type == op::SiriusPhysicalOperatorType::TABLE_SCAN;
    },
    [&out](const op::sirius_physical_operator& input) { out.push_back(&input); });
}

std::vector<int> runtime_gpu_ids(duckdb::SiriusContext& runtime)
{
  std::vector<int> gpu_ids;
  for (auto const* space :
       runtime.get_memory_manager().get_memory_spaces_for_tier(sirius::accel::tier::DEVICE)) {
    if (space != nullptr) { gpu_ids.push_back(space->get_device_id()); }
  }
  std::ranges::sort(gpu_ids);
  gpu_ids.erase(std::unique(gpu_ids.begin(), gpu_ids.end()), gpu_ids.end());
  return gpu_ids;
}

std::vector<int> admission_candidate_gpu_ids(duckdb::SiriusContext& runtime)
{
  return apply_gpu_cap(runtime_gpu_ids(runtime), runtime.get_config().gpus_per_query());
}

std::vector<int> admitted_gpu_ids(const op::sirius_physical_operator& plan,
                                  std::vector<int> gpu_ids,
                                  const operator_params& op_params)
{
  auto const bpg    = op_params.admission_bytes_per_gpu;
  auto const n_gpus = static_cast<int>(gpu_ids.size());
  // On a single GPU the estimate cannot change the allocation, so it is computed only when DEBUG
  // logging is on: the `[gpu_alloc] estimated` line is how the estimate is checked against real
  // scan sizes, and single-GPU hosts are where that check usually runs.
  if (!admission_estimate_needed(
        bpg, gpu_ids.size(), sirius::log::get_sink()->should_log(sirius::log::level::debug))) {
    return gpu_ids;
  }

  std::vector<const op::sirius_physical_operator*> inputs;
  collect_admission_inputs(plan, inputs);
  std::vector<scan_estimate> estimates;
  estimates.reserve(inputs.size());
  for (auto const* input : inputs) {
    estimates.push_back(
      {static_cast<uint64_t>(input->estimated_cardinality),
       estimate_bytes_per_row(input->types, op_params.avg_variable_column_bytes)});
  }

  // nullopt means at least one input carried no usable row estimate; admit the full capped
  // fleet rather than size the query from what is left.
  auto const total_bytes = total_scan_bytes(estimates);
  if (!total_bytes.has_value()) {
    SIRIUS_LOG_DEBUG(
      "[gpu_alloc] not estimated: no scan, or a scan without a row count, among {} -> all {} "
      "device(s)",
      inputs.size(),
      n_gpus);
    return gpu_ids;
  }

  auto const k = gpu_count_for_bytes(*total_bytes, bpg, n_gpus);
  if (n_gpus > 1) {
    SIRIUS_LOG_INFO("[gpu_alloc] estimated {} MiB over {} scan(s) -> {} of {} device(s)",
                    *total_bytes / (1024 * 1024),
                    inputs.size(),
                    k,
                    n_gpus);
  } else {
    // Nothing was decided: the same line, as a diagnostic.
    SIRIUS_LOG_DEBUG("[gpu_alloc] estimated {} MiB over {} scan(s) -> {} of {} device(s)",
                     *total_bytes / (1024 * 1024),
                     inputs.size(),
                     k,
                     n_gpus);
  }
  if (static_cast<int>(gpu_ids.size()) > k) { gpu_ids.resize(static_cast<size_t>(k)); }
  return gpu_ids;
}

bool admission_estimate_needed(duckdb::ClientContext& context)
{
  if (!context.registered_state) { return false; }
  auto const sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  // No GPU memory spaces exist before the runtime is initialized, and no query runs on it.
  if (!sirius_ctx || !sirius_ctx->is_initialized()) { return false; }
  // This runs for every statement the optimizer sees, so the setting is read without creating
  // the session's overrides.
  auto const bytes_per_gpu =
    duckdb::current_operator_option(context, &sirius::operator_params::admission_bytes_per_gpu)
      .value_or(0);
  // Off is the common case: answer it before looking at the GPUs.
  if (bytes_per_gpu == 0) { return false; }
  return admission_estimate_needed(bytes_per_gpu,
                                   admission_candidate_gpu_ids(*sirius_ctx).size(),
                                   sirius::log::get_sink()->should_log(sirius::log::level::debug));
}

}  // namespace sirius::planner
