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

#include "duckdb/common/vector.hpp"
#include "expression/aggregate_id.hpp"
#include "expression/ast/node.hpp"
#include "expression/ast/order_modifier.hpp"
#include "helper/logical_type.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <variant>
#include <vector>

namespace sirius {
namespace op {

/// The per-group computation one partial-aggregate column holds. A device backend maps each to
/// its own kernels.
enum class aggregate_kind : std::uint8_t {
  SUM,
  MIN,
  MAX,
  COUNT_VALID,  ///< Rows whose input is not NULL
  COUNT_ALL,    ///< Every row
  M2,           ///< A count/mean/M2 STRUCT, for STDDEV_SAMP
  COLLECT_LIST,
  COLLECT_SET,  ///< The distinct values, for COUNT(DISTINCT)
};

std::optional<aggregate_kind> to_aggregate_kind(sirius::aggregate_id id);

/// Whether @p id over an input of type @p input_type is a SUM that DuckDB accumulates in HUGEINT
/// (128 bits) from an INTEGER or BIGINT column: `sum` or `avg` over INTEGER or BIGINT. Its total
/// can exceed INT64 even when every input fits. `sum_no_overflow` is excluded: DuckDB's statistics
/// propagation already proved that the total fits in INT64.
bool is_wide_integer_sum(sirius::aggregate_id id, sirius::logical_type const& input_type);

/** @brief An aggregate answered by one partial whose value is also its output. */
struct plain_slot {
  std::size_t partial_idx{};  ///< Index in aggregate_kinds
  /// True if this is a wide integer SUM (is_wide_integer_sum).
  bool is_wide_integer_sum = false;
  /// True if the aggregate's DuckDB result is HUGEINT.
  bool returns_hugeint = false;
  /// True if this SUM reads a HUGEINT input.
  bool sums_hugeint_input = false;
};

/** @brief AVG: SUM at `sum_idx` and COUNT_VALID at `sum_idx + 1`, divided at the merge. */
struct avg_slot {
  std::size_t sum_idx{};             ///< Index of the SUM in aggregate_kinds
  sirius::logical_type output_type;  ///< Quotient type: DOUBLE or DECIMAL
  bool is_wide_integer_sum = false;  ///< True if the SUM is a wide integer SUM, as in plain_slot
  bool sums_hugeint_input  = false;  ///< True if the SUM reads a HUGEINT input
};

/** @brief COUNT(DISTINCT): COLLECT_SET locally and merged as sets, then counted. */
struct count_distinct_slot {
  std::size_t partial_idx{};  ///< Index in aggregate_kinds
};

/** @brief STDDEV_SAMP: a count/mean/M2 STRUCT, merged and finalized after the merge. */
struct stddev_samp_slot {
  std::size_t partial_idx{};  ///< Index in aggregate_kinds
};

/** @brief One ORDER BY key of an ordered FIRST: the child column and how it sorts. */
struct order_key {
  int input_idx{-1};          ///< Child column of the key
  ast::order_modifier order;  ///< Direction and NULL placement of the key
  bool operator==(order_key const&) const = default;
};

/** @brief FIRST: no partial; child column `input_idx` is carried at `carried_idx`. */
struct first_slot {
  int input_idx{-1};             ///< Child column whose value this slot carries
  std::size_t carried_idx{};     ///< Position in the carried block that follows the partials
  std::vector<order_key> order;  ///< Row order that picks the carried row; empty: any row
};

/**
 * @brief Mapping from one original DuckDB aggregate expression to its position(s) in the expanded
 * aggregate_kinds vector. AVG is decomposed into SUM + COUNT_VALID (two entries), FIRST uses none,
 * all others use one.
 */
using aggregate_slot =
  std::variant<plain_slot, avg_slot, count_distinct_slot, stddev_samp_slot, first_slot>;

/** @brief The row order that picks the carried row of ordered FIRSTs. */
struct carried_row_order {
  std::vector<int> positions;                ///< Key columns, as carried-block positions
  std::vector<ast::order_modifier> order;    ///< Direction and NULL placement of each key

  [[nodiscard]] bool empty() const noexcept { return positions.empty(); }
  bool operator==(carried_row_order const&) const = default;
};

/** @brief The columns a grouped aggregate carries after its partials, and the order that picks them */
struct carried_block_layout {
  /// Child column at each carried position: each FIRST input at its `carried_idx`, then the keys of
  /// `order`
  std::vector<int> inputs;
  /// The row order of the ordered FIRSTs, over positions in `inputs`; empty when none is ordered
  carried_row_order order;
};

/**
 * @brief The layout of the carried block of @p aggregate_slots
 *
 * @throw sirius::internal_exception if two `first_slot`s carry different non-empty orders
 */
carried_block_layout make_carried_block_layout(std::span<aggregate_slot const> aggregate_slots);

/**
 * @brief Column positions shared by grouped aggregation, merge, and finalization
 *
 * Partial batches contain group keys, the expanded partials, then the carried block that
 * `make_carried_block_layout` describes.
 */
class grouped_aggregate_layout {
 public:
  grouped_aggregate_layout(std::size_t num_keys, std::size_t num_partials, std::size_t num_carried)
    : _num_keys(num_keys), _num_partials(num_partials), _num_carried(num_carried)
  {
  }

  grouped_aggregate_layout(std::size_t num_keys,
                           std::size_t num_partials,
                           std::span<aggregate_slot const> slots);

  [[nodiscard]] std::size_t num_keys() const noexcept { return _num_keys; }
  [[nodiscard]] std::size_t num_partials() const noexcept { return _num_partials; }
  [[nodiscard]] std::size_t num_carried() const noexcept { return _num_carried; }
  [[nodiscard]] std::size_t partial_column(std::size_t index) const noexcept
  {
    return _num_keys + index;
  }
  [[nodiscard]] std::size_t carried_column(std::size_t index) const noexcept
  {
    return partial_column(_num_partials) + index;
  }
  [[nodiscard]] std::size_t num_columns() const noexcept { return carried_column(_num_carried); }

  /// Whether final slot order and types need no post-merge projection.
  [[nodiscard]] bool matches_output(std::span<aggregate_slot const> slots) const noexcept;

 private:
  std::size_t _num_keys;
  std::size_t _num_partials;
  std::size_t _num_carried;
};

/**
 * @brief The partial aggregates that compute a set of DuckDB aggregate expressions.
 */
struct aggregate_definitions {
  std::vector<int> group_idx;                   ///< Column indices for GROUP BY keys
  std::vector<aggregate_kind> aggregate_kinds;  ///< Expanded: 2 entries per AVG
  std::vector<int> aggregate_input_idx;         ///< Input column of each partial (expanded)

  /// For COLLECT_SET partials only: when non-empty, the input is a struct of these columns
  /// (multi-column COUNT DISTINCT). Parallel to aggregate_kinds.
  std::vector<std::vector<int>> aggregate_struct_col_indices;

  /// One entry per original DuckDB aggregate expression.
  std::vector<aggregate_slot> aggregate_slots;
  /// Partial schema: group keys, expanded partials, then the carried block.
  duckdb::vector<sirius::logical_type> local_types;
  bool has_avg            = false;  ///< True if any aggregate is AVG
  bool has_count_distinct = false;  ///< True if any aggregate is COUNT(DISTINCT col)
};

/// Parallel to an aggregate_kinds vector of @p num_partials entries: true at the SUM entry of
/// every wide integer SUM or AVG among @p slots.
std::vector<bool> wide_integer_sum_mask(std::vector<aggregate_slot> const& slots,
                                        std::size_t num_partials);

/// Whether every slot is a plain_slot.
bool all_slots_plain(std::vector<aggregate_slot> const& aggregate_slots);

/// Whether any of @p aggregate_slots is a @p Kind (one of the aggregate_slot alternatives).
template <typename Kind>
[[nodiscard]] bool has_slot(std::vector<aggregate_slot> const& aggregate_slots)
{
  return std::ranges::any_of(
    aggregate_slots, [](aggregate_slot const& slot) { return std::holds_alternative<Kind>(slot); });
}

/**
 * @brief Plan the partial aggregates of DuckDB GROUP BY keys @p groups_p and aggregate
 * expressions @p expressions.
 *
 * @throws std::runtime_error if an unsupported aggregate function is encountered
 */
aggregate_definitions plan_aggregates(
  const duckdb::vector<std::unique_ptr<sirius::ast::node>>& groups_p,
  const duckdb::vector<std::unique_ptr<sirius::ast::node>>& expressions);

}  // namespace op
}  // namespace sirius
