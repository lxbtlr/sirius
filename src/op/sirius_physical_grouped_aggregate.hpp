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

#include "duckdb/execution/operator/aggregate/distinct_aggregate_data.hpp"
#include "duckdb/execution/operator/aggregate/grouped_aggregate_data.hpp"
#include "duckdb/execution/operator/aggregate/physical_hash_aggregate.hpp"
#include "duckdb/execution/physical_operator.hpp"
#include "duckdb/execution/radix_partitioned_hashtable.hpp"
#include "duckdb/parser/group_by_node.hpp"
#include "duckdb/storage/data_table.hpp"
#include "expression/ast/node.hpp"
#include "op/aggregate/aggregate_plan.hpp"
#include "op/sirius_physical_operator.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <vector>

namespace sirius {
namespace op {

class sirius_physical_grouped_aggregate : public sirius_physical_operator {
 public:
  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }

  static constexpr const SiriusPhysicalOperatorType TYPE =
    SiriusPhysicalOperatorType::HASH_GROUP_BY;

 public:
  sirius_physical_grouped_aggregate(duckdb::vector<sirius::logical_type> types,
                                    duckdb::vector<std::unique_ptr<sirius::ast::node>> expressions,
                                    duckdb::vector<std::unique_ptr<sirius::ast::node>> groups,
                                    std::size_t estimated_cardinality);

  sirius_physical_grouped_aggregate(
    duckdb::vector<sirius::logical_type> types,
    duckdb::vector<std::unique_ptr<sirius::ast::node>> expressions,
    duckdb::vector<std::unique_ptr<sirius::ast::node>> groups,
    duckdb::vector<duckdb::GroupingSet> grouping_sets,
    duckdb::vector<duckdb::unsafe_vector<duckdb::ProjectionIndex>> grouping_functions,
    std::size_t estimated_cardinality,
    duckdb::TupleDataValidityType group_validity,
    duckdb::TupleDataValidityType distinct_validity,
    std::vector<std::optional<std::uint64_t>> aggregate_input_max_abs = {});

  duckdb::vector<duckdb::GroupingSet> grouping_sets;

  /// The grouping sets as positions in `group_idx`, and the arguments of each GROUPING()
  /// function. Used when the aggregate computes several grouping sets or GROUPING().
  std::vector<std::set<std::size_t>> grouping_set_keys;
  std::vector<std::vector<std::size_t>> grouping_functions;

  // The partial aggregates the operator computes
  std::vector<int> group_idx;
  std::vector<aggregate_kind> aggregate_kinds;
  std::vector<int> aggregate_input_idx;
  std::vector<std::vector<int>> aggregate_struct_col_indices;
  /// Parallel to aggregate_kinds: the plan-time bound on |unscaled value| of a decimal or wide
  /// integer SUM input (planner::resolve_sum_input_bounds); nullopt when unproven.
  std::vector<std::optional<std::uint64_t>> aggregate_input_max_abs;
  /// Parallel to aggregate_kinds: true for the SUM of a wide integer SUM or AVG
  /// (see wide_integer_sum_mask), whose partial result may be DECIMAL128.
  std::vector<bool> aggregate_is_wide_integer_sum;

  // Partial aggregate layout and finalization metadata
  std::vector<aggregate_slot> aggregate_slots;
  duckdb::vector<sirius::logical_type> local_types;
  bool has_avg            = false;
  bool has_count_distinct = false;

 public:
  [[nodiscard]] bool has_first() const { return has_slot<first_slot>(aggregate_slots); }

  [[nodiscard]] grouped_aggregate_layout partial_layout() const
  {
    return {num_output_group_columns(), aggregate_kinds.size(), aggregate_slots};
  }

  /// Whether the aggregate computes several grouping sets or GROUPING() functions. The local
  /// output then has a set id column and one column per GROUPING() function after the keys.
  [[nodiscard]] bool has_grouping_sets() const noexcept
  {
    return grouping_sets.size() > 1 || !grouping_functions.empty();
  }

  /// Number of leading output columns that the merge groups by.
  [[nodiscard]] std::size_t num_output_group_columns() const noexcept
  {
    return group_idx.size() + (has_grouping_sets() ? 1 + grouping_functions.size() : 0);
  }

  std::vector<int> get_output_grouping_indices() const
  {
    std::vector<int> indices(num_output_group_columns());
    std::iota(indices.begin(), indices.end(), 0);
    return indices;
  }

  //! Runtime schema of the local COUNT(DISTINCT) accumulator. The local aggregate and PARTITION
  //! carry LIST sets; MERGE_GROUP_BY later converts those sets to the declared BIGINT count.
  [[nodiscard]] duckdb::vector<sirius::logical_type> get_count_distinct_local_output_types() const;

  [[nodiscard]] bool has_stddev_samp() const;

  //! The input columns an aggregate or carried slot reads by value. COUNT(*) holds a placeholder
  //! input index and COUNT reads only the validity mask, so neither is a value read.
  [[nodiscard]] std::set<std::size_t> value_read_inputs() const;

  // Source interface
  bool is_source() const override { return true; }

  // Sink interface
  bool is_sink() const override { return true; }

  std::unique_ptr<operator_data> execute(const operator_data& input_data) override;
};

}  // namespace op
}  // namespace sirius
