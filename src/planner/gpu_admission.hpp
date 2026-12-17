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

#include "helper/logical_type.hpp"

#include <absl/functional/function_ref.h>
#include <duckdb/function/table_function.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace duckdb {
class ClientContext;
class NodeStatistics;
class SiriusContext;
}  // namespace duckdb

namespace sirius {
struct operator_params;
}  // namespace sirius

namespace sirius::op {
class sirius_physical_operator;
class sirius_physical_table_scan;
}  // namespace sirius::op

namespace sirius::planner {

/**
 * @brief Visit every TABLE_SCAN operator reachable from @p node.
 *
 * Mirrors sirius_physical_plan_generator::set_parent_ops, the canonical full-tree descent.
 * RESULT_COLLECTOR holds its child in `plan`, outside `children[]`; missing it under-counts
 * scans and admits too few GPUs.
 * Allocates nothing, so cleanup paths that must not fail can use it.
 */
void for_each_gpu_scan(const op::sirius_physical_operator& node,
                       absl::FunctionRef<void(const op::sirius_physical_operator&)> visit);

/// @brief Collect every TABLE_SCAN operator reachable from @p node, in visit order.
void collect_gpu_scans(const op::sirius_physical_operator& node,
                       std::vector<const op::sirius_physical_operator*>& out);

/**
 * @brief Collect the operators admission sizes a plan from, in visit order: every TABLE_SCAN
 * reachable from @p node, by the same descent as for_each_gpu_scan.
 */
void collect_admission_inputs(const op::sirius_physical_operator& node,
                              std::vector<const op::sirius_physical_operator*>& out);

/**
 * @brief Narrow an active-GPU list to the first @p cap entries.
 *
 * @p cap is `topology.gpus_per_query`; 0, negative (rejected at config load), or a value
 * at or above the list size all mean "no cap", so asking for more GPUs than exist yields
 * every GPU rather than failing. Taking a prefix of the sorted list is stable and
 * reproducible but not NUMA-aware — a future allocator should prefer GPUs sharing a NUMA
 * domain over ids 0..k-1.
 */
inline std::vector<int> apply_gpu_cap(std::vector<int> gpu_ids, int cap)
{
  if (cap > 0 && static_cast<std::size_t>(cap) < gpu_ids.size()) {
    gpu_ids.resize(static_cast<std::size_t>(cap));
  }
  return gpu_ids;
}

/**
 * @brief Estimated device bytes per row of one column of type @p type.
 *
 * Fixed-width types defer to logical_type::fixed_width_byte_size(). A fixed-size ARRAY costs a
 * 4-byte list offset per row plus `array_size` elements, each sized by this same rule. Every other
 * variable-width type, and an ARRAY that records no element type or size, has no static width and
 * costs @p avg_var_bytes. Saturates instead of wrapping.
 */
inline uint64_t column_bytes_per_row(const sirius::logical_type& type, uint64_t avg_var_bytes)
{
  constexpr auto k_max        = std::numeric_limits<uint64_t>::max();
  constexpr uint64_t k_offset = 4;
  if (type.is_fixed_width()) { return uint64_t{type.fixed_width_byte_size()}; }
  if (!type.is_array() || !type.has_child() || type.array_size() == 0) { return avg_var_bytes; }
  auto const element  = column_bytes_per_row(type.array_child(), avg_var_bytes);
  auto const elements = uint64_t{type.array_size()};
  if (element != 0 && elements > (k_max - k_offset) / element) { return k_max; }
  return k_offset + elements * element;
}

/**
 * @brief Estimated GPU bytes per row for a projected column list: the sum of
 * column_bytes_per_row over @p types.
 *
 * Reads *logical* types, so it misses the narrower physical carriers compressed
 * materialization can install, over-charging those columns and biasing admission upward.
 */
inline uint64_t estimate_bytes_per_row(const std::vector<sirius::logical_type>& types,
                                       uint64_t avg_var_bytes)
{
  constexpr auto k_max = std::numeric_limits<uint64_t>::max();
  uint64_t total       = 0;
  for (const auto& t : types) {
    auto const width = column_bytes_per_row(t, avg_var_bytes);
    // A wide enough avg_var_bytes wraps the row width to something small, which reads as a
    // tiny query and admits it onto one GPU. Saturate, as the scan totals do.
    if (total > k_max - width) { return k_max; }
    total += width;
  }
  return total;
}

/**
 * @brief Add `rows * bytes_per_row` to @p running, saturating instead of wrapping.
 *
 * estimated_cardinality is a planner estimate with no bound, and a wrapped total would read
 * as a small query — admitting the largest onto one GPU. Saturate and let
 * gpu_count_for_bytes clamp to the full fleet instead.
 */
inline uint64_t accumulate_scan_bytes(uint64_t running, uint64_t rows, uint64_t bytes_per_row)
{
  constexpr auto k_max = std::numeric_limits<uint64_t>::max();
  if (rows == 0 || bytes_per_row == 0) { return running; }
  if (rows > k_max / bytes_per_row) { return k_max; }
  auto const scan_bytes = rows * bytes_per_row;
  if (running > k_max - scan_bytes) { return k_max; }
  return running + scan_bytes;
}

/// Size of one table scan of the plan: a row count and per-row width to estimate it from.
struct scan_estimate {
  uint64_t rows          = 0;
  uint64_t bytes_per_row = 0;
};

/**
 * @brief Total projected bytes the plan's scans decode, or nullopt when the plan cannot be sized.
 *
 * Zero rows is ambiguous — provably empty, or simply unestimated — and the two want
 * opposite treatments. Read it as "cannot size": one unsized input, or no inputs at all, makes
 * the whole estimate unavailable and admission keeps the full capped fleet rather than sizing
 * from partial information.
 */
inline std::optional<uint64_t> total_scan_bytes(const std::vector<scan_estimate>& scans)
{
  if (scans.empty()) { return std::nullopt; }
  uint64_t total = 0;
  for (auto const& s : scans) {
    if (s.rows == 0) { return std::nullopt; }
    total = accumulate_scan_bytes(total, s.rows, s.bytes_per_row);
  }
  return total;
}

/**
 * @brief Smallest GPU count that keeps @p total_bytes under @p bytes_per_gpu per GPU.
 *
 * Result is clamped to [1, @p n_gpus]: a query always gets at least one GPU and never
 * more than are available. Returns @p n_gpus when @p bytes_per_gpu is 0 (estimation
 * disabled) or when @p total_bytes is 0 (nothing to size against).
 */
inline int gpu_count_for_bytes(uint64_t total_bytes, uint64_t bytes_per_gpu, int n_gpus)
{
  if (bytes_per_gpu == 0 || total_bytes == 0 || n_gpus <= 1) { return std::max(n_gpus, 1); }
  // 1 + (x-1)/y rather than (x+y-1)/y: the latter wraps once x nears UINT64_MAX, and a
  // wrapped quotient narrowed to int can go negative and clamp down to a single GPU —
  // admitting the largest queries onto the least hardware. Clamp in 64-bit before narrowing.
  auto const required = 1ULL + (total_bytes - 1) / bytes_per_gpu;
  return static_cast<int>(std::min<uint64_t>(required, static_cast<uint64_t>(n_gpus)));
}

/// @brief Every GPU of @p runtime: one id per GPU memory space, ascending.
[[nodiscard]] std::vector<int> runtime_gpu_ids(duckdb::SiriusContext& runtime);

/// @brief The GPUs a query can be admitted to: runtime_gpu_ids capped by
/// `topology.gpus_per_query` (apply_gpu_cap). The engine admits from this list.
[[nodiscard]] std::vector<int> admission_candidate_gpu_ids(duckdb::SiriusContext& runtime);

/**
 * @brief Whether admission sizes a query at all, and so whether the per-scan facts it sizes from
 * are worth collecting at plan time.
 *
 * It does when `admission_bytes_per_gpu` is non-zero and the estimate can narrow the query's GPU
 * set, which takes more than one candidate GPU. With a single GPU the estimate decides nothing;
 * it is computed only for its DEBUG log line, which is how an estimate is checked against real
 * scan sizes on a single-GPU host.
 */
inline bool admission_estimate_needed(uint64_t bytes_per_gpu,
                                      std::size_t n_gpus,
                                      bool debug_logging)
{
  return bytes_per_gpu != 0 && (n_gpus > 1 || (n_gpus == 1 && debug_logging));
}

/// @brief admission_estimate_needed for a query planned in @p context: its
/// `admission_bytes_per_gpu`, the GPUs `topology.gpus_per_query` leaves it, and whether DEBUG
/// logging is on. False when Sirius is not registered on the connection.
[[nodiscard]] bool admission_estimate_needed(duckdb::ClientContext& context);

/**
 * @brief The GPUs the query of @p plan is admitted with: a prefix of @p gpu_ids, its candidates
 * (admission_candidate_gpu_ids).
 *
 * A non-zero `admission_bytes_per_gpu` narrows the candidates to the smallest count that keeps the
 * plan's estimated input bytes under it per GPU (gpu_count_for_bytes). The estimate reads each
 * table scan's planner row count and output types. Every candidate is kept when the setting is
 * `0`, when the plan cannot be sized (total_scan_bytes), or on a single device, where the
 * estimate is only logged at DEBUG.
 */
[[nodiscard]] std::vector<int> admitted_gpu_ids(const op::sirius_physical_operator& plan,
                                                std::vector<int> gpu_ids,
                                                const operator_params& op_params);

}  // namespace sirius::planner
