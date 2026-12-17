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
#include "op/sirius_physical_grouped_aggregate_merge.hpp"

#include "util/overloaded.hpp"
#include "accel/errors.hpp"
#include "log/logging.hpp"
#include "op/aggregate/aggregate_plan.hpp"
#include "pipeline/sirius_meta_pipeline.hpp"
#include "pipeline/sirius_pipeline.hpp"

#include <algorithm>
#include <limits>
#include <variant>

namespace sirius {
namespace op {

namespace {

// Target average rows per partition, leaving headroom below cuDF's 2^31 row limit.
// Hash skew can still put an individual partition over the limit.
constexpr uint64_t GROUPED_MERGE_TARGET_ROWS_PER_PARTITION = uint64_t{1} << 30;

// max(1, ceil(total_rows / target)), saturating at INT_MAX.
constexpr int grouped_merge_min_partitions_for_rows(uint64_t total_rows)
{
  uint64_t const parts = total_rows / GROUPED_MERGE_TARGET_ROWS_PER_PARTITION +
                         (total_rows % GROUPED_MERGE_TARGET_ROWS_PER_PARTITION != 0 ? 1 : 0);
  uint64_t const clamped = std::max<uint64_t>(
    1, std::min<uint64_t>(parts, static_cast<uint64_t>(std::numeric_limits<int>::max())));
  return static_cast<int>(clamped);
}

}  // namespace

// Helpers create_group_chunk_types / copy_expressions were used by the original grouping-sets
// initialization path (now dead) and by the merge clone-from-parent ctor (which now takes pre-
// converted cuDF definitions instead of DuckDB expressions). Both helpers have no remaining
// callers in Super Sirius and have been removed.

// Helper to convert vector<vector<idx_t>> to vector<unsafe_vector<idx_t>>
[[maybe_unused]] static duckdb::vector<duckdb::unsafe_vector<std::size_t>>
convert_grouping_functions(const duckdb::vector<duckdb::vector<std::size_t>>& src)
{
  duckdb::vector<duckdb::unsafe_vector<std::size_t>> result;
  result.reserve(src.size());
  for (const auto& inner : src) {
    duckdb::unsafe_vector<std::size_t> converted;
    for (auto val : inner) {
      converted.push_back(val);
    }
    result.push_back(std::move(converted));
  }
  return result;
}

void sirius_physical_grouped_aggregate_merge::build_pipelines(
  pipeline::sirius_pipeline& current, pipeline::sirius_meta_pipeline& meta_pipeline)
{
  // The child sink still creates the upstream pipeline boundary.
  if (fuse_into_parent()) {
    D_ASSERT(children.size() == 1);
    meta_pipeline.get_state().add_pipeline_operator(current, *this);
    children[0]->build_pipelines(current, meta_pipeline);
    return;
  }
  sirius_physical_operator::build_pipelines(current, meta_pipeline);
}

sirius_physical_grouped_aggregate_merge::sirius_physical_grouped_aggregate_merge(
  sirius_physical_grouped_aggregate* grouped_aggregate, uint64_t hash_partition_bytes)
  : sirius_physical_grouped_aggregate_merge(grouped_aggregate->types,
                                            grouped_aggregate->group_idx,
                                            grouped_aggregate->aggregate_kinds,
                                            grouped_aggregate->aggregate_input_idx,
                                            grouped_aggregate->aggregate_struct_col_indices,
                                            grouped_aggregate->aggregate_slots,
                                            grouped_aggregate->has_avg,
                                            grouped_aggregate->has_count_distinct,
                                            grouped_aggregate->estimated_cardinality)
{
  _hash_partition_bytes = hash_partition_bytes;
  num_grouping_set_columns =
    grouped_aggregate->num_output_group_columns() - grouped_aggregate->group_idx.size();
}

sirius_physical_grouped_aggregate_merge::sirius_physical_grouped_aggregate_merge(
  duckdb::vector<sirius::logical_type> types,
  std::vector<int> group_idx,
  std::vector<aggregate_kind> aggregate_kinds,
  std::vector<int> aggregate_input_idx,
  std::vector<std::vector<int>> aggregate_struct_col_indices,
  std::vector<aggregate_slot> aggregate_slots,
  bool has_avg,
  bool has_count_distinct,
  std::size_t estimated_cardinality)
  : sirius_physical_partition_consumer_operator(
      SiriusPhysicalOperatorType::MERGE_GROUP_BY, std::move(types), estimated_cardinality),
    group_idx(std::move(group_idx)),
    aggregate_kinds(std::move(aggregate_kinds)),
    aggregate_input_idx(std::move(aggregate_input_idx)),
    aggregate_struct_col_indices(std::move(aggregate_struct_col_indices)),
    aggregate_slots(std::move(aggregate_slots)),
    has_avg(has_avg),
    has_count_distinct(has_count_distinct),
    aggregate_is_wide_integer_sum(
      wide_integer_sum_mask(this->aggregate_slots, this->aggregate_kinds.size()))
{
}

sirius_physical_grouped_aggregate_merge::sirius_physical_grouped_aggregate_merge(
  duckdb::vector<sirius::logical_type> types,
  duckdb::vector<std::unique_ptr<sirius::ast::node>> expressions,
  duckdb::vector<std::unique_ptr<sirius::ast::node>> groups_p,
  std::size_t estimated_cardinality)
  : sirius_physical_grouped_aggregate_merge(std::move(types),
                                            std::move(expressions),
                                            std::move(groups_p),
                                            {},
                                            {},
                                            estimated_cardinality,
                                            duckdb::TupleDataValidityType::CAN_HAVE_NULL_VALUES,
                                            duckdb::TupleDataValidityType::CAN_HAVE_NULL_VALUES)
{
}

// The parameters, as for the sirius_physical_grouped_aggregate constructor:
// - expressions: the aggregates, each over bound_ref expressions to its input columns
// - groups_p: the group by keys, each a bound_ref expression
// - grouping_sets_p: the grouping sets, each a set of positions in groups_p
// - grouping_functions_p: unused
// This constructor supports a single grouping set. A merge for several grouping sets is
// constructed from its sirius_physical_grouped_aggregate.
sirius_physical_grouped_aggregate_merge::sirius_physical_grouped_aggregate_merge(
  duckdb::vector<sirius::logical_type> types,
  duckdb::vector<std::unique_ptr<sirius::ast::node>> expressions,
  duckdb::vector<std::unique_ptr<sirius::ast::node>> groups_p,
  duckdb::vector<duckdb::GroupingSet> grouping_sets_p,
  duckdb::vector<duckdb::unsafe_vector<std::size_t>> /*grouping_functions_p*/,
  std::size_t estimated_cardinality,
  duckdb::TupleDataValidityType /*group_validity*/,
  duckdb::TupleDataValidityType /*distinct_validity*/)
  : sirius_physical_partition_consumer_operator(
      SiriusPhysicalOperatorType::MERGE_GROUP_BY, std::move(types), estimated_cardinality),
    grouping_sets(std::move(grouping_sets_p))
{
  // Plan the partial aggregates BEFORE moving the inputs
  auto defs                    = plan_aggregates(groups_p, expressions);
  group_idx                    = std::move(defs.group_idx);
  aggregate_kinds              = std::move(defs.aggregate_kinds);
  aggregate_input_idx          = std::move(defs.aggregate_input_idx);
  aggregate_struct_col_indices = std::move(defs.aggregate_struct_col_indices);
  aggregate_slots              = std::move(defs.aggregate_slots);
  has_avg                      = defs.has_avg;
  has_count_distinct           = defs.has_count_distinct;
  aggregate_is_wide_integer_sum =
    wide_integer_sum_mask(aggregate_slots, aggregate_kinds.size());
}

partition_strategy sirius_physical_grouped_aggregate_merge::get_partition_strategy(
  const partition_sizing_input& in)
{
  int const natural = natural_num_partitions(in.total_bytes, _hash_partition_bytes, num_gpus());
  // The merge concatenates its partition's input and a cuDF column holds fewer than 2^31 rows.
  // Raise the byte-based count to target at most 2^30 rows per partition on average. This is a
  // sizing safeguard for large byte targets, not a per-partition bound under hash skew.
  int const count = std::max(natural, grouped_merge_min_partitions_for_rows(in.total_rows));
  if (count > natural) {
    SIRIUS_LOG_DEBUG(
      "merge_group_by raised the partition count from {} to {} for {} estimated rows, targeting "
      "at most {} rows per partition on average",
      natural,
      count,
      in.total_rows,
      GROUPED_MERGE_TARGET_ROWS_PER_PARTITION);
  }
  // Pre-size this merge's single input repository so every partition slot exists before batches
  // arrive (grouping is never broadcast / build-probe). Guarded on strictly-greater to respect the
  // repository's set_num_partitions contract.
  if (count > 1) {
    std::lock_guard<std::mutex> lg(lock);
    if (!ports.empty()) {
      auto& repo = ports.begin()->second->repo;
      if (repo != nullptr && static_cast<std::size_t>(count) > repo->num_partitions()) {
        repo->set_num_partitions(static_cast<std::size_t>(count));
      }
    }
  }
  return partition_strategy{count,
                            /*broadcast=*/false,
                            /*build_probe=*/false,
                            count == 1 ? partition_placement::unpinned(1)
                                       : partition_placement::round_robin(
                                           static_cast<std::size_t>(count), active_gpu_ids())};
}

std::unique_ptr<operator_data> sirius_physical_grouped_aggregate_merge::get_next_task_input_data()
{
  // we need to lock, then pull all the batches from one partition and return them, and increment
  // the partition index
  std::lock_guard<std::mutex> lg(lock);
  if (current_partition_index < ports.begin()->second->repo->num_partitions()) {
    std::vector<::std::shared_ptr<::sirius::accel::data_batch>> input_batch;
    bool found_batch       = true;
    auto this_partition_id = current_partition_index;
    while (found_batch) {
      auto batch = ports.begin()->second->repo->pop_next_data_batch(current_partition_index);
      if (batch) {
        input_batch.push_back(std::move(batch));
      } else {
        found_batch = false;
      }
    }
    current_partition_index++;
    if (input_batch.empty()) { return nullptr; }
    // Each partition is drained into one task; its merge state is task-local. A lone partition
    // follows input locality, while multiple partitions retain round-robin placement.
    auto const placement = this->placement();
    return std::make_unique<partitioned_operator_data>(
      std::move(input_batch), this_partition_id, *placement);
  } else {
    return nullptr;
  }
}

std::unique_ptr<operator_data> sirius_physical_grouped_aggregate_merge::execute(
  const operator_data& input_data)
{
  auto& input               = dynamic_cast<const pipelineable_operator_data&>(input_data);
  const auto& input_batches = input.get_read_only_batches();
  if (input_batches.size() == 0) {
    throw std::runtime_error(
      "We expect at least one input batch for grouped aggregate merge operator");
  }
  throw sirius::not_supported_on_device("sirius_physical_grouped_aggregate_merge::execute");
}
}  // namespace op
}  // namespace sirius
