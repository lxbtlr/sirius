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

#include "op/aggregate/aggregate_plan.hpp"

#include "duckdb/common/assert.hpp"
#include "sirius/exception.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>

namespace sirius {
namespace op {

namespace {

// Single place that builds the "Unsupported aggregate function: <name>" diagnostic so the
// message (and the aggregate_id -> name lookup) is not repeated at every rejection site.
[[noreturn]] void throw_unsupported_aggregate(sirius::aggregate_id fid,
                                              std::string_view detail = {})
{
  auto const name = sirius::to_duckdb_aggregate_name(fid);
  throw std::runtime_error(detail.empty()
                             ? std::format("Unsupported aggregate function: {}", name)
                             : std::format("Unsupported aggregate function: {} {}", name, detail));
}

// The width of make_carried_block_layout(slots).inputs, without building it.
std::size_t carried_column_count(std::span<aggregate_slot const> slots) noexcept
{
  std::size_t count    = 0;
  std::size_t num_keys = 0;
  for (auto const& slot : slots) {
    if (auto const* first = std::get_if<first_slot>(&slot)) {
      ++count;
      if (num_keys == 0) { num_keys = first->order.size(); }
    }
  }
  return count + num_keys;
}

/// The type a SUM over @p input accumulates in: integers widen to 64 bits, and a decimal one
/// storage width (DECIMAL(18) for precisions up to 9, DECIMAL(38) up to 18).
sirius::logical_type sum_type_of(sirius::logical_type input)
{
  switch (input.id()) {
    case sirius::type_id::TINYINT:
    case sirius::type_id::SMALLINT:
    case sirius::type_id::INTEGER: return sirius::logical_type::make(sirius::type_id::BIGINT);
    case sirius::type_id::UTINYINT:
    case sirius::type_id::USMALLINT:
    case sirius::type_id::UINTEGER: return sirius::logical_type::make(sirius::type_id::UBIGINT);
    case sirius::type_id::DECIMAL:
      if (input.decimal_precision() <= 9) {
        return sirius::logical_type::make_decimal(18, input.decimal_scale());
      }
      if (input.decimal_precision() <= 18) {
        return sirius::logical_type::make_decimal(38, input.decimal_scale());
      }
      return input;
    default: return input;
  }
}

}  // namespace

std::optional<aggregate_kind> to_aggregate_kind(sirius::aggregate_id id)
{
  switch (id) {
    case sirius::aggregate_id::sum:
    case sirius::aggregate_id::sum_no_overflow: return aggregate_kind::SUM;
    case sirius::aggregate_id::count: return aggregate_kind::COUNT_VALID;
    case sirius::aggregate_id::count_star: return aggregate_kind::COUNT_ALL;
    case sirius::aggregate_id::min: return aggregate_kind::MIN;
    case sirius::aggregate_id::max: return aggregate_kind::MAX;
    case sirius::aggregate_id::stddev_samp: return aggregate_kind::M2;
    case sirius::aggregate_id::list: return aggregate_kind::COLLECT_LIST;
    case sirius::aggregate_id::avg:
    case sirius::aggregate_id::first: return std::nullopt;
  }
  return std::nullopt;
}

bool is_wide_integer_sum(sirius::aggregate_id id, sirius::logical_type const& input_type)
{
  if (id != sirius::aggregate_id::sum && id != sirius::aggregate_id::avg) { return false; }
  switch (input_type.id()) {
    case sirius::type_id::INTEGER:
    case sirius::type_id::BIGINT: return true;
    default: return false;
  }
}

grouped_aggregate_layout::grouped_aggregate_layout(std::size_t num_keys,
                                                   std::size_t num_partials,
                                                   std::span<aggregate_slot const> slots)
  : grouped_aggregate_layout(num_keys, num_partials, carried_column_count(slots))
{
}

bool grouped_aggregate_layout::matches_output(std::span<aggregate_slot const> slots) const noexcept
{
  std::size_t plain_count = 0;
  std::size_t first_count = 0;
  for (auto const& slot : slots) {
    if (auto const* plain = std::get_if<plain_slot>(&slot)) {
      if (first_count > 0 || plain->partial_idx != plain_count++) { return false; }
    } else if (auto const* first = std::get_if<first_slot>(&slot)) {
      if (first->carried_idx != first_count++) { return false; }
    } else {
      return false;
    }
  }
  return plain_count == num_partials() && first_count == num_carried();
}

aggregate_definitions plan_aggregates(
  const duckdb::vector<std::unique_ptr<sirius::ast::node>>& groups_p,
  const duckdb::vector<std::unique_ptr<sirius::ast::node>>& expressions)
{
  aggregate_definitions result;
  duckdb::vector<sirius::logical_type> carried_types;
  duckdb::vector<sirius::logical_type> order_key_types;

  for (const auto& group : groups_p) {
    auto const& ref = sirius::ast::require_reference(group.get(), "plan_aggregates group");
    result.group_idx.push_back(static_cast<int>(ref.column_index));
    result.local_types.push_back(group->return_type());
  }

  for (const auto& aggregate : expressions) {
    auto const& aggr = sirius::ast::require_aggregate(aggregate.get(), "plan_aggregates aggregate");
    auto const fid       = aggr.function();
    auto const& children = aggr.arguments();
    bool const wide = !children.empty() && is_wide_integer_sum(fid, children[0]->return_type());
    bool const sums_hugeint =
      (fid == sirius::aggregate_id::sum || fid == sirius::aggregate_id::avg) && !children.empty() &&
      children[0]->return_type().id() == sirius::type_id::HUGEINT;

    if (fid == sirius::aggregate_id::stddev_samp && aggr.distinct()) {
      throw_unsupported_aggregate(fid, "with DISTINCT");
    }
    if (fid == sirius::aggregate_id::list && aggr.distinct()) {
      throw_unsupported_aggregate(fid, "with DISTINCT");
    }
    if (fid != sirius::aggregate_id::first && !aggr.order().empty()) {
      throw_unsupported_aggregate(fid, "with an ORDER BY");
    }

    // AVG expands into SUM + COUNT_VALID.
    if (fid == sirius::aggregate_id::avg) {
      D_ASSERT(children.size() == 1);
      D_ASSERT(children[0]->is_reference());
      auto col_idx = static_cast<int>(children[0]->as_reference().column_index);

      std::size_t const sum_position = result.aggregate_kinds.size();
      result.aggregate_kinds.push_back(aggregate_kind::SUM);
      result.aggregate_input_idx.push_back(col_idx);
      result.aggregate_struct_col_indices.push_back({});
      result.aggregate_kinds.push_back(aggregate_kind::COUNT_VALID);
      result.aggregate_input_idx.push_back(col_idx);
      result.aggregate_struct_col_indices.push_back({});
      result.aggregate_slots.push_back(avg_slot{.sum_idx             = sum_position,
                                                .output_type         = aggr.return_type(),
                                                .is_wide_integer_sum = wide,
                                                .sums_hugeint_input  = sums_hugeint});
      result.local_types.push_back(sum_type_of(children[0]->return_type()));
      result.local_types.push_back(sirius::logical_type::make(sirius::type_id::BIGINT));
      result.has_avg = true;
      continue;
    }

    // COUNT(DISTINCT col) and COUNT(DISTINCT (col1, col2, ...)): collect the distinct values
    // locally, merge the sets, then count them. A multi-column input is a struct of its columns.
    if (aggr.distinct() && fid == sirius::aggregate_id::count) {
      D_ASSERT(children.size() == 1);
      auto const& child             = *children[0];
      std::size_t const position    = result.aggregate_kinds.size();
      result.aggregate_kinds.push_back(aggregate_kind::COLLECT_SET);

      if (child.is_reference()) {
        result.aggregate_input_idx.push_back(static_cast<int>(child.as_reference().column_index));
        result.aggregate_struct_col_indices.push_back({});
      } else {
        // The child is a struct_pack of column references.
        D_ASSERT(child.is_function_call());
        auto const& func_expr = child.as_function_call();
        std::vector<int> struct_indices;
        for (auto const& arg : func_expr.arguments()) {
          D_ASSERT(arg->is_reference());
          struct_indices.push_back(static_cast<int>(arg->as_reference().column_index));
        }
        D_ASSERT(!struct_indices.empty());
        result.aggregate_input_idx.push_back(-1);  // sentinel: the input is the struct
        result.aggregate_struct_col_indices.push_back(std::move(struct_indices));
      }

      result.aggregate_slots.push_back(count_distinct_slot{.partial_idx = position});
      result.local_types.push_back(sirius::logical_type::make(sirius::type_id::LIST));
      result.has_count_distinct = true;
      continue;
    }

    // FIRST adds no partial; it reads input_idx into the carried block.
    if (fid == sirius::aggregate_id::first) {
      auto const& modifiers = aggr.order();
      if (children.size() != 1 + modifiers.size() ||
          !std::ranges::all_of(children, [](auto const& child) { return child->is_reference(); })) {
        throw_unsupported_aggregate(fid, "over anything but column references");
      }
      auto const column = [&](std::size_t i) {
        return static_cast<int>(children[i]->as_reference().column_index);
      };
      first_slot slot{.input_idx = column(0), .carried_idx = carried_types.size()};
      for (std::size_t i = 0; i < modifiers.size(); ++i) {
        slot.order.push_back(order_key{.input_idx = column(i + 1), .order = modifiers[i]});
      }
      // One ordered FIRST's keys are appended; make_carried_block_layout checks the others match.
      if (order_key_types.empty()) {
        for (std::size_t i = 1; i < children.size(); ++i) {
          order_key_types.push_back(children[i]->return_type());
        }
      }
      result.aggregate_slots.push_back(std::move(slot));
      carried_types.push_back(aggr.return_type());
      continue;
    }

    auto const agg_kind = to_aggregate_kind(fid);
    if (!agg_kind) { throw_unsupported_aggregate(fid); }
    std::size_t const current_position = result.aggregate_kinds.size();
    result.aggregate_kinds.push_back(*agg_kind);

    if (children.empty()) {
      // COUNT(*) has no input; COUNT_ALL ignores the placeholder.
      if (fid != sirius::aggregate_id::count_star) {
        throw_unsupported_aggregate(fid, "with no children");
      }
      result.aggregate_input_idx.push_back(0);
    } else if (children.size() == 1) {
      D_ASSERT(children[0]->is_reference());
      result.aggregate_input_idx.push_back(
        static_cast<int>(children[0]->as_reference().column_index));
    } else {
      throw_unsupported_aggregate(fid, "with " + std::to_string(children.size()) + " children");
    }
    result.aggregate_struct_col_indices.push_back({});
    if (fid == sirius::aggregate_id::stddev_samp) {
      result.aggregate_slots.push_back(stddev_samp_slot{.partial_idx = current_position});
      result.local_types.push_back(sirius::logical_type::make(sirius::type_id::STRUCT));
    } else {
      result.aggregate_slots.push_back(
        plain_slot{.partial_idx         = current_position,
                   .is_wide_integer_sum = wide,
                   .returns_hugeint     = aggr.return_type().id() == sirius::type_id::HUGEINT,
                   .sums_hugeint_input  = sums_hugeint});
      result.local_types.push_back(aggr.return_type());
    }
  }
  // Throws for FIRSTs under different orders, so the operator refuses them when it is built.
  [[maybe_unused]] auto const block = make_carried_block_layout(result.aggregate_slots);
  carried_types.insert(carried_types.end(), order_key_types.begin(), order_key_types.end());
  D_ASSERT(carried_types.size() == block.inputs.size());
  auto const layout = grouped_aggregate_layout{
    result.group_idx.size(), result.aggregate_kinds.size(), result.aggregate_slots};
  D_ASSERT(result.local_types.size() == layout.carried_column(0));
  result.local_types.insert(
    result.local_types.begin() + static_cast<std::ptrdiff_t>(layout.carried_column(0)),
    carried_types.begin(),
    carried_types.end());
  D_ASSERT(result.local_types.size() == layout.num_columns());

  return result;
}

carried_block_layout make_carried_block_layout(std::span<aggregate_slot const> aggregate_slots)
{
  carried_block_layout block;
  std::vector<order_key> const* order = nullptr;
  for (auto const& slot : aggregate_slots) {
    auto const* first = std::get_if<first_slot>(&slot);
    if (first == nullptr) { continue; }
    D_ASSERT(first->carried_idx == block.inputs.size());
    block.inputs.push_back(first->input_idx);
    if (first->order.empty()) { continue; }
    if (order == nullptr) {
      order = &first->order;
    } else if (first->order != *order) {
      throw sirius::internal_exception(
        "make_carried_block_layout: two FIRSTs carry different ORDER BYs in one aggregate");
    }
  }
  if (order != nullptr) {
    for (auto const& key : *order) {
      block.order.positions.push_back(static_cast<int>(block.inputs.size()));
      block.order.order.push_back(key.order);
      block.inputs.push_back(key.input_idx);
    }
  }
  return block;
}

bool all_slots_plain(std::vector<aggregate_slot> const& aggregate_slots)
{
  return std::ranges::all_of(aggregate_slots, [](aggregate_slot const& slot) {
    return std::holds_alternative<plain_slot>(slot);
  });
}

std::vector<bool> wide_integer_sum_mask(std::vector<aggregate_slot> const& slots,
                                        std::size_t num_partials)
{
  std::vector<bool> mask(num_partials, false);
  for (auto const& slot : slots) {
    if (auto const* plain = std::get_if<plain_slot>(&slot); plain && plain->is_wide_integer_sum) {
      mask[plain->partial_idx] = true;
    } else if (auto const* avg = std::get_if<avg_slot>(&slot); avg && avg->is_wide_integer_sum) {
      mask[avg->sum_idx] = true;
    }
  }
  return mask;
}

}  // namespace op
}  // namespace sirius
