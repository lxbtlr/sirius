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

#include "op/sirius_physical_ungrouped_aggregate.hpp"

#include "accel/errors.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "expression/aggregate_id.hpp"
#include "expression/ast/aggregate.hpp"
#include "expression/ast/node.hpp"
#include "expression/ast/reference.hpp"
#include "expression/ast/utils.hpp"
#include "helper/type_conversions.hpp"
#include "op/aggregate/aggregate_plan.hpp"
#include "op/input_free_operator_data.hpp"
#include "op/sirius_physical_ungrouped_aggregate_merge.hpp"
#include "pipeline/sirius_pipeline.hpp"  // IWYU pragma: keep
#include "sirius/exception.hpp"

#include "accel/data_batch.hpp"

#include <limits>
#include <optional>

namespace sirius {
namespace op {

sirius_physical_ungrouped_aggregate::sirius_physical_ungrouped_aggregate(
  duckdb::vector<sirius::logical_type> types,
  duckdb::vector<std::unique_ptr<sirius::ast::node>> expressions,
  std::size_t estimated_cardinality,
  duckdb::TupleDataValidityType /*distinct_validity*/,
  std::vector<std::optional<std::uint64_t>> aggregate_input_max_abs_p)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::UNGROUPED_AGGREGATE, std::move(types), estimated_cardinality),
    aggregates(std::move(expressions)),
    aggregate_input_max_abs(std::move(aggregate_input_max_abs_p))
{
  // COUNT(DISTINCT) uses COLLECT_SET. DistinctAggregateCollectionInfo and DistinctAggregateData
  // are not populated.
}

namespace {

/// How the merge combines one partial column.
enum class merge_kind { SUM, MIN, MAX, M2, MERGE_LISTS, MERGE_SETS, NTH_ELEMENT };

enum class ungrouped_kind {
  SUM,
  MIN,
  MAX,
  COUNT,
  COUNT_DISTINCT,
  LIST,
  COUNT_STAR,
  AVG,
  FIRST,
  STDDEV_SAMP
};

struct aggregate_spec {
  ungrouped_kind kind;
  int input_idx;
  duckdb::LogicalType return_type;
  size_t local_sum_idx;
  size_t local_count_idx;
  /// SUM or AVG that DuckDB accumulates in HUGEINT (is_wide_integer_sum). Its one-row partial
  /// sum is DECIMAL128 with scale 0 so that the merge cannot overflow INT64.
  bool wide_integer_sum = false;
  /// The DuckDB result is HUGEINT, carried as DECIMAL128 with scale 0. An integer input reduced in
  /// INT64 has its one-row partial widened to that carrier, so the merge sums DECIMAL128 partials.
  bool returns_hugeint = false;
  /// SUM or AVG over HUGEINT: its DECIMAL128 partials can approach 2^127, so the merge checks their
  /// total cannot pass it.
  bool sums_hugeint_input = false;
};

struct aggregate_layout {
  std::vector<aggregate_spec> aggregates;
  std::vector<duckdb::LogicalType> local_types;
  std::vector<merge_kind> merge_kinds;
  std::vector<std::optional<int>>
    merge_nth_index;  // when merge_kinds[i] == NTH_ELEMENT
  bool has_first          = false;
  bool has_avg            = false;
  bool has_count_distinct = false;
  bool has_stddev         = false;
};

/// The local (partial) sum type of a wide integer SUM or AVG: DECIMAL(38, 0).
duckdb::LogicalType wide_integer_partial_type()
{
  return duckdb::LogicalType::DECIMAL(duckdb::Decimal::MAX_WIDTH_DECIMAL, 0);
}

aggregate_layout build_aggregate_layout(
  const duckdb::vector<std::unique_ptr<sirius::ast::node>>& aggregates)
{
  aggregate_layout layout;
  size_t local_idx = 0;
  layout.aggregates.reserve(aggregates.size());

  for (size_t i = 0; i < aggregates.size(); ++i) {
    auto const& agg = sirius::ast::require_aggregate(aggregates[i].get(), "ungrouped aggregate");
    auto const& children = agg.arguments();
    // FIRST here is NTH_ELEMENT(0) in row order, which no ORDER BY can steer.
    if (!agg.order().empty()) {
      throw not_implemented_exception(
        "Aggregates with an ORDER BY are not supported in the ungrouped GPU aggregate");
    }
    if (children.size() > 1) {
      throw not_implemented_exception("Aggregates with multiple children not supported yet");
    }
    if (agg.distinct() && (agg.function() != sirius::aggregate_id::count || children.empty() ||
                           !children[0]->is_reference())) {
      throw not_implemented_exception(
        "Distinct aggregates other than COUNT(DISTINCT col) "
        "not supported in GPU path yet");
    }

    if (agg.function() == sirius::aggregate_id::list &&
        (children.size() != 1 || !children[0]->is_reference())) {
      throw not_implemented_exception("list() requires one column argument");
    }
    // Sirius's flat LIST type does not carry the element type. Reconstruct the local
    // one-row partial's schema from the argument, which still has its element type.
    auto agg_return_type =
      agg.function() == sirius::aggregate_id::list
        ? duckdb::LogicalType::LIST(sirius::to_duckdb(children[0]->return_type()))
        : sirius::to_duckdb(agg.return_type());
    auto child_ref_index = [&]() { return children[0]->as_reference().column_index; };

    aggregate_spec spec;
    spec.input_idx       = -1;
    spec.return_type     = agg_return_type;
    spec.local_sum_idx   = std::numeric_limits<size_t>::max();
    spec.local_count_idx = std::numeric_limits<size_t>::max();
    spec.wide_integer_sum =
      !children.empty() && is_wide_integer_sum(agg.function(), children[0]->return_type());
    spec.returns_hugeint    = agg_return_type.id() == duckdb::LogicalTypeId::HUGEINT;
    spec.sums_hugeint_input = (agg.function() == sirius::aggregate_id::sum ||
                               agg.function() == sirius::aggregate_id::avg) &&
                              !children.empty() &&
                              children[0]->return_type().id() == sirius::type_id::HUGEINT;

    switch (agg.function()) {
      case sirius::aggregate_id::count_star:
        spec.kind          = ungrouped_kind::COUNT_STAR;
        spec.return_type   = duckdb::LogicalType::BIGINT;
        spec.local_sum_idx = local_idx++;
        layout.local_types.push_back(duckdb::LogicalType::BIGINT);
        layout.merge_kinds.push_back(merge_kind::SUM);
        layout.merge_nth_index.push_back(std::nullopt);
        break;
      case sirius::aggregate_id::count:
        if (children.empty()) {
          throw not_implemented_exception("count() without arguments not supported");
        }
        spec.return_type   = duckdb::LogicalType::BIGINT;
        spec.input_idx     = child_ref_index();
        spec.local_sum_idx = local_idx++;
        layout.merge_nth_index.push_back(std::nullopt);
        if (agg.distinct()) {
          // Each batch collects its distinct values into a one-row LIST, the merge unions the
          // lists and the finalize step counts the elements.
          spec.kind = ungrouped_kind::COUNT_DISTINCT;
          layout.local_types.push_back(
            duckdb::LogicalType::LIST(sirius::to_duckdb(children[0]->return_type())));
          layout.merge_kinds.push_back(merge_kind::MERGE_SETS);
          layout.has_count_distinct = true;
        } else {
          spec.kind = ungrouped_kind::COUNT;
          layout.local_types.push_back(duckdb::LogicalType::BIGINT);
          layout.merge_kinds.push_back(merge_kind::SUM);
        }
        break;
      case sirius::aggregate_id::list:
        spec.kind          = ungrouped_kind::LIST;
        spec.input_idx     = child_ref_index();
        spec.local_sum_idx = local_idx++;
        layout.local_types.push_back(agg_return_type);
        layout.merge_kinds.push_back(merge_kind::MERGE_LISTS);
        layout.merge_nth_index.push_back(std::nullopt);
        break;
      case sirius::aggregate_id::sum:
      case sirius::aggregate_id::sum_no_overflow:
        if (children.empty()) {
          throw not_implemented_exception("sum() without arguments not supported");
        }
        spec.kind          = ungrouped_kind::SUM;
        spec.input_idx     = child_ref_index();
        spec.local_sum_idx = local_idx++;
        layout.local_types.push_back(spec.wide_integer_sum ? wide_integer_partial_type()
                                                           : agg_return_type);
        layout.merge_kinds.push_back(merge_kind::SUM);
        layout.merge_nth_index.push_back(std::nullopt);
        break;
      case sirius::aggregate_id::min:
        if (children.empty()) {
          throw not_implemented_exception("min() without arguments not supported");
        }
        spec.kind          = ungrouped_kind::MIN;
        spec.input_idx     = child_ref_index();
        spec.local_sum_idx = local_idx++;
        layout.local_types.push_back(agg_return_type);
        layout.merge_kinds.push_back(merge_kind::MIN);
        layout.merge_nth_index.push_back(std::nullopt);
        break;
      case sirius::aggregate_id::max:
        if (children.empty()) {
          throw not_implemented_exception("max() without arguments not supported");
        }
        spec.kind          = ungrouped_kind::MAX;
        spec.input_idx     = child_ref_index();
        spec.local_sum_idx = local_idx++;
        layout.local_types.push_back(agg_return_type);
        layout.merge_kinds.push_back(merge_kind::MAX);
        layout.merge_nth_index.push_back(std::nullopt);
        break;
      case sirius::aggregate_id::avg: {
        if (children.empty()) {
          throw not_implemented_exception("avg() without arguments not supported");
        }
        spec.kind          = ungrouped_kind::AVG;
        spec.input_idx     = child_ref_index();
        spec.local_sum_idx = local_idx++;
        // AVG's local carrier is the input type, not AVG's final return type. Execution widens
        // signed 8/16-bit inputs to INT64, DECIMAL inputs to DECIMAL(38, scale) and INTEGER,
        // BIGINT and HUGEINT inputs (wide integer sums) to DECIMAL(38, 0) before or after
        // reducing, so partial sums cannot overflow and merge without a cross-type reduction;
        // keep the declared local schema on the same rule.
        auto local_sum_type = sirius::to_duckdb(children[0]->return_type());
        if (spec.wide_integer_sum) {
          local_sum_type = wide_integer_partial_type();
        } else if (local_sum_type.id() == duckdb::LogicalTypeId::TINYINT ||
                   local_sum_type.id() == duckdb::LogicalTypeId::SMALLINT) {
          local_sum_type = duckdb::LogicalType::BIGINT;
        } else if (local_sum_type.id() == duckdb::LogicalTypeId::DECIMAL) {
          local_sum_type = duckdb::LogicalType::DECIMAL(
            duckdb::Decimal::MAX_WIDTH_DECIMAL, duckdb::DecimalType::GetScale(local_sum_type));
        }
        layout.local_types.push_back(std::move(local_sum_type));
        layout.merge_kinds.push_back(merge_kind::SUM);
        layout.merge_nth_index.push_back(std::nullopt);
        spec.local_count_idx = local_idx++;
        layout.local_types.push_back(duckdb::LogicalType::BIGINT);
        layout.merge_kinds.push_back(merge_kind::SUM);
        layout.merge_nth_index.push_back(std::nullopt);
        layout.has_avg = true;
        break;
      }
      case sirius::aggregate_id::stddev_samp:
        if (children.empty()) throw not_implemented_exception("stddev_samp() requires an argument");
        spec.kind          = ungrouped_kind::STDDEV_SAMP;
        spec.input_idx     = child_ref_index();
        spec.local_sum_idx = local_idx++;
        layout.local_types.push_back(duckdb::LogicalType::STRUCT({}));
        layout.merge_kinds.push_back(merge_kind::M2);
        layout.merge_nth_index.push_back(std::nullopt);
        layout.has_stddev = true;
        break;
      case sirius::aggregate_id::first:
        spec.kind          = ungrouped_kind::FIRST;
        spec.input_idx     = child_ref_index();
        spec.local_sum_idx = local_idx++;
        layout.local_types.push_back(agg_return_type);
        layout.merge_kinds.push_back(merge_kind::NTH_ELEMENT);
        layout.merge_nth_index.push_back(0);  // first element
        // A NULL first row is a value; an empty partial has no first row.
        spec.local_count_idx = local_idx++;
        layout.local_types.push_back(duckdb::LogicalType::BIGINT);
        layout.merge_kinds.push_back(merge_kind::SUM);
        layout.merge_nth_index.push_back(std::nullopt);
        layout.has_first = true;
        break;
      default:
        throw not_implemented_exception(
          "Aggregate not supported: {}",
          std::string{sirius::to_duckdb_aggregate_name(agg.function())});
    }

    layout.aggregates.push_back(std::move(spec));
  }

  return layout;
}

}  // namespace

duckdb::vector<sirius::logical_type> sirius_physical_ungrouped_aggregate::get_local_output_types()
  const
{
  aggregate_layout layout;
  try {
    layout = build_aggregate_layout(aggregates);
  } catch (const not_implemented_exception&) {
    // Keep unsupported aggregates on their established runtime-fallback path. Their local output
    // is never consumed, so retaining the declared schema here avoids turning a runtime fallback
    // into an earlier planning refusal merely to describe an output that will not be produced.
    return types;
  }
  duckdb::vector<sirius::logical_type> local_types;
  local_types.reserve(layout.local_types.size());
  for (auto const& type : layout.local_types) {
    local_types.push_back(sirius::from_duckdb(type));
  }
  return local_types;
}

std::size_t sirius_physical_ungrouped_aggregate::no_history_peak_memory_estimate(
  const input_stats& stats) const
{
  // Empty inputs still allocate scalar results, validity masks and partial states.
  // Allow sixteen 256-byte-aligned allocations per aggregate and input batch for fixed-width
  // states, including STDDEV's three scalar states and temporary columns.
  constexpr std::size_t allocation_alignment_bytes = 256;
  constexpr std::size_t scalar_state_bytes             = 16 * allocation_alignment_bytes;
  std::size_t state_units                              = aggregates.size();
  // Account for offsets and child buffers as in the merge's empty-input estimate.
  // Inspect local types: COUNT(DISTINCT) returns an integer but carries a LIST partial.
  for (auto const& type : get_local_output_types()) {
    if (type.is_varchar() || type.is_array() || type.id() == sirius::type_id::LIST) {
      state_units = memory::saturating_add(state_units, std::size_t{2});
    }
  }
  auto const partials =
    memory::saturating_mul(state_units, std::max(stats.num_batches, std::size_t{1}));
  return std::max(sirius_physical_operator::no_history_peak_memory_estimate(stats),
                  memory::saturating_mul(partials, scalar_state_bytes));
}

std::unique_ptr<operator_data> sirius_physical_ungrouped_aggregate::execute(
  const operator_data& input_data)
{
  auto& input               = dynamic_cast<const pipelineable_operator_data&>(input_data);
  const auto& input_batches = input.get_read_only_batches();
  if (aggregates.empty()) {
    return std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<sirius::accel::data_batch>>{});
  }
  throw sirius::not_supported_on_device("sirius_physical_ungrouped_aggregate::execute");
}

// Helper to deep copy the aggregate AST expressions (used by the merge overload below).
static duckdb::vector<std::unique_ptr<sirius::ast::node>> copy_expressions(
  const duckdb::vector<std::unique_ptr<sirius::ast::node>>& src)
{
  duckdb::vector<std::unique_ptr<sirius::ast::node>> result;
  result.reserve(src.size());
  for (const auto& expr : src) {
    // Deep-clone the move-only expression tree, including aggregate children.
    if (expr == nullptr) {
      throw not_implemented_exception("copy_expressions: cannot clone a null aggregate expression");
    }
    result.push_back(sirius::ast::clone(*expr));
  }
  return result;
}

sirius_physical_ungrouped_aggregate_merge::sirius_physical_ungrouped_aggregate_merge(
  sirius_physical_ungrouped_aggregate* ungrouped_aggregate)
  : sirius_physical_ungrouped_aggregate_merge(
      ungrouped_aggregate->types,                         // copied by value
      copy_expressions(ungrouped_aggregate->aggregates),  // deep copy
      ungrouped_aggregate->estimated_cardinality,
      duckdb::TupleDataValidityType::CAN_HAVE_NULL_VALUES)  // default - not stored in source
{
}

sirius_physical_ungrouped_aggregate_merge::sirius_physical_ungrouped_aggregate_merge(
  duckdb::vector<sirius::logical_type> types,
  duckdb::vector<std::unique_ptr<sirius::ast::node>> expressions,
  std::size_t estimated_cardinality,
  duckdb::TupleDataValidityType /*distinct_validity*/)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::MERGE_AGGREGATE, std::move(types), estimated_cardinality),
    aggregates(std::move(expressions))
{
}

std::unique_ptr<operator_data> sirius_physical_ungrouped_aggregate_merge::execute(
  const operator_data& input_data)
{
  if (aggregates.empty()) {
    return std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<sirius::accel::data_batch>>{});
  }
  throw sirius::not_supported_on_device("sirius_physical_ungrouped_aggregate_merge::execute");
}

std::optional<task_creation_hint> sirius_physical_ungrouped_aggregate_merge::get_next_task_hint()
{
  if (ports.empty() || _task_claimed.load(std::memory_order_acquire)) { return std::nullopt; }
  for (auto const& [name, port] : ports) {
    if (port->src_pipeline && !port->src_pipeline->is_pipeline_finished()) {
      auto source    = port->src_pipeline->get_source();
      auto* producer = source ? source.get() : &port->src_pipeline->get_operators().front().get();
      return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA, producer};
    }
  }
  bool expected = false;
  if (!_task_claimed.compare_exchange_strong(expected, true)) { return std::nullopt; }
  return task_creation_hint{TaskCreationHint::READY, this};
}

bool sirius_physical_ungrouped_aggregate_merge::all_ports_empty()
{
  return _input_handed_out.load(std::memory_order_acquire);
}

std::unique_ptr<operator_data> sirius_physical_ungrouped_aggregate_merge::get_next_task_input_data()
{
  std::lock_guard<std::mutex> guard(lock);
  if (!_task_claimed.load(std::memory_order_acquire) ||
      _input_handed_out.load(std::memory_order_acquire) || !is_source_pipeline_finished()) {
    return nullptr;
  }
  std::vector<std::shared_ptr<sirius::accel::data_batch>> batches;
  for (auto const& [name, port] : ports) {
    if (!port->repo) { continue; }
    while (auto batch = port->repo->pop_next_data_batch()) {
      batches.push_back(std::move(batch));
    }
  }
  std::unique_ptr<operator_data> input;
  if (batches.empty()) {
    input = std::make_unique<input_free_operator_data>(empty_input_size_estimate());
  } else {
    input = std::make_unique<pipelineable_operator_data>(std::move(batches));
  }
  _input_handed_out.store(true, std::memory_order_release);
  return input;
}

std::size_t sirius_physical_ungrouped_aggregate_merge::empty_input_size_estimate() const
{
  // Per-column allowance includes masks, nested offsets, and allocation rounding.
  std::size_t columns = types.size();
  for (auto const& type : types) {
    if (type.is_array() || type.is_varchar()) { columns = memory::saturating_add(columns, 2); }
  }
  return std::max(memory::saturating_mul(columns, std::size_t{4096}), std::size_t{1} << 20);
}

std::size_t sirius_physical_ungrouped_aggregate_merge::no_history_peak_memory_estimate(
  input_stats const& stats) const
{
  auto const ordinary = sirius_physical_operator::no_history_peak_memory_estimate(stats);
  return stats.type == operator_data_type::INPUT_FREE
           ? std::max(ordinary, empty_input_size_estimate())
           : ordinary;
}

}  // namespace op
}  // namespace sirius
