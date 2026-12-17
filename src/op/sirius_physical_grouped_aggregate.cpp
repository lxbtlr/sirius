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

#include "op/sirius_physical_grouped_aggregate.hpp"

#include "duckdb/common/assert.hpp"
#include "accel/errors.hpp"
#include "op/aggregate/aggregate_plan.hpp"
#include "sirius_config.hpp"

#include <algorithm>
#include <variant>

namespace sirius {
namespace op {

sirius_physical_grouped_aggregate::sirius_physical_grouped_aggregate(
  duckdb::vector<sirius::logical_type> types,
  duckdb::vector<std::unique_ptr<sirius::ast::node>> expressions,
  duckdb::vector<std::unique_ptr<sirius::ast::node>> groups_p,
  std::size_t estimated_cardinality)
  : sirius_physical_grouped_aggregate(std::move(types),
                                      std::move(expressions),
                                      std::move(groups_p),
                                      {},
                                      {},
                                      estimated_cardinality,
                                      duckdb::TupleDataValidityType::CAN_HAVE_NULL_VALUES,
                                      duckdb::TupleDataValidityType::CAN_HAVE_NULL_VALUES)
{
}

// The parameters for `SELECT a, b, sum(v), GROUPING(a) ... GROUP BY ROLLUP(a, b)`:
// - expressions: the aggregates, each over bound_ref expressions to its input columns.
//   Here `sum(v)`
// - groups_p: the group by keys, each a bound_ref expression. Here `a` and `b`
// - grouping_sets_p: the grouping sets, each a set of positions in groups_p.
//   Here `{0, 1}`, `{0}` and `{}`. A plain GROUP BY has one set with all keys
// - grouping_functions_p: the GROUPING() functions, each the list of its arguments as
//   positions in groups_p. Here `[0]`. Empty when the query has no GROUPING()
sirius_physical_grouped_aggregate::sirius_physical_grouped_aggregate(
  duckdb::vector<sirius::logical_type> types,
  duckdb::vector<std::unique_ptr<sirius::ast::node>> expressions,
  duckdb::vector<std::unique_ptr<sirius::ast::node>> groups_p,
  duckdb::vector<duckdb::GroupingSet> grouping_sets_p,
  duckdb::vector<duckdb::unsafe_vector<duckdb::ProjectionIndex>> grouping_functions_p,
  std::size_t estimated_cardinality,
  duckdb::TupleDataValidityType /*group_validity*/,
  duckdb::TupleDataValidityType /*distinct_validity*/,
  std::vector<std::optional<std::uint64_t>> aggregate_input_max_abs)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::HASH_GROUP_BY, std::move(types), estimated_cardinality),
    grouping_sets(std::move(grouping_sets_p))
{
  for (auto const& set : grouping_sets) {
    grouping_set_keys.emplace_back(set.begin(), set.end());
  }
  for (auto const& function : grouping_functions_p) {
    grouping_functions.emplace_back(function.begin(), function.end());
  }
  auto defs                    = plan_aggregates(groups_p, expressions);
  group_idx                    = std::move(defs.group_idx);
  aggregate_kinds              = std::move(defs.aggregate_kinds);
  aggregate_input_idx          = std::move(defs.aggregate_input_idx);
  aggregate_struct_col_indices = std::move(defs.aggregate_struct_col_indices);
  aggregate_slots              = std::move(defs.aggregate_slots);
  local_types                  = std::move(defs.local_types);
  has_avg                      = defs.has_avg;
  has_count_distinct           = defs.has_count_distinct;
  // `create_plan(LogicalAggregate&)` refuses FIRST over several grouping sets or beside GROUPING().
  D_ASSERT(!(has_first() && has_grouping_sets()));
  // Grouping-set expansion inserts the set id and GROUPING() values before the partial
  // aggregate carriers. Keep their types from the planner's final schema; AVG may expand
  // the aggregate suffix, and STDDEV_SAMP / COUNT(DISTINCT) replace its scalar carriers.
  if (has_grouping_sets()) {
    auto const keys_end   = static_cast<std::ptrdiff_t>(group_idx.size());
    auto const groups_end = static_cast<std::ptrdiff_t>(num_output_group_columns());
    local_types.insert(local_types.begin() + keys_end,
                       this->types.begin() + keys_end,
                       this->types.begin() + groups_end);
  }
  // A bound belongs to the aggregate's SUM slot; AVG's COUNT_VALID slot (sum_idx + 1) needs none.
  aggregate_input_max_abs.assign(aggregate_kinds.size(), std::nullopt);
  auto const bounded_idx = [](aggregate_slot const& slot) -> std::optional<std::size_t> {
    if (auto const* plain = std::get_if<plain_slot>(&slot)) { return plain->partial_idx; }
    if (auto const* avg = std::get_if<avg_slot>(&slot)) { return avg->sum_idx; }
    if (auto const* stddev = std::get_if<stddev_samp_slot>(&slot)) { return stddev->partial_idx; }
    return std::nullopt;
  };
  for (size_t i = 0; i < aggregate_slots.size() && i < aggregate_input_max_abs.size(); ++i) {
    auto const idx = bounded_idx(aggregate_slots[i]);
    if (aggregate_input_max_abs[i] && idx) {
      aggregate_input_max_abs[*idx] = aggregate_input_max_abs[i];
    }
  }
  aggregate_is_wide_integer_sum = wide_integer_sum_mask(aggregate_slots, aggregate_kinds.size());
}

duckdb::vector<sirius::logical_type>
sirius_physical_grouped_aggregate::get_count_distinct_local_output_types() const
{
  auto const aggregate_offset = num_output_group_columns();
  if (!has_count_distinct || has_avg || has_first() ||
      types.size() != aggregate_offset + aggregate_slots.size()) {
    throw std::runtime_error(
      "COUNT(DISTINCT) local schema requires a non-AVG, non-FIRST one-slot-per-aggregate layout");
  }

  auto local_types = types;
  for (size_t slot_idx = 0; slot_idx < aggregate_slots.size(); ++slot_idx) {
    if (std::holds_alternative<count_distinct_slot>(aggregate_slots[slot_idx])) {
      local_types[aggregate_offset + slot_idx] = sirius::logical_type::make(sirius::type_id::LIST);
    }
  }
  return local_types;
}

bool sirius_physical_grouped_aggregate::has_stddev_samp() const
{
  return has_slot<stddev_samp_slot>(aggregate_slots);
}

std::set<std::size_t> sirius_physical_grouped_aggregate::value_read_inputs() const
{
  std::set<std::size_t> inputs;
  auto const read = [&](int idx) {
    if (idx >= 0) { inputs.insert(static_cast<std::size_t>(idx)); }
  };
  for (std::size_t i = 0; i < aggregate_kinds.size(); ++i) {
    if (aggregate_kinds[i] == aggregate_kind::COUNT_ALL ||
        aggregate_kinds[i] == aggregate_kind::COUNT_VALID) {
      continue;
    }
    if (i < aggregate_input_idx.size()) { read(aggregate_input_idx[i]); }
    if (i < aggregate_struct_col_indices.size()) {
      for (auto const idx : aggregate_struct_col_indices[i]) {
        read(idx);
      }
    }
  }
  for (auto const idx : make_carried_block_layout(aggregate_slots).inputs) {
    read(idx);
  }
  return inputs;
}

std::unique_ptr<operator_data> sirius_physical_grouped_aggregate::execute(
  const operator_data& input_data)
{
  auto& input = dynamic_cast<const pipelineable_operator_data&>(input_data);
  if (input.get_data_batches().empty()) { return std::make_unique<pipelineable_operator_data>(); }
  throw sirius::not_supported_on_device("sirius_physical_grouped_aggregate::execute");
}

}  // namespace op
}  // namespace sirius
