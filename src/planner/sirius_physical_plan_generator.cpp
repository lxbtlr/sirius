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


#include "planner/sirius_physical_plan_generator.hpp"

#include "duckdb/common/type_visitor.hpp"
#include "duckdb/execution/column_binding_resolver.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/query_profiler.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/operator/list.hpp"
#include "expression/function_id.hpp"
#include "log/logging.hpp"
#include "op/partition/consumer_partition_policy.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_grouped_aggregate_merge.hpp"
#include "op/sirius_physical_limit.hpp"
#include "op/sirius_physical_partition.hpp"
#include "op/sirius_physical_passthrough_sink.hpp"
#include "op/sirius_physical_result_collector.hpp"
#include "op/sirius_physical_ungrouped_aggregate.hpp"
#include "op/sirius_physical_ungrouped_aggregate_merge.hpp"
#include "op/sirius_physical_union.hpp"
#include "planner/sirius_plan_projection_utils.hpp"
#include "planner/unsupported_operator.hpp"
#include "sirius_config.hpp"
#include "sirius_context.hpp"

#include <string>
#include <utility>
#include <vector>

namespace sirius::planner {

namespace {

bool is_nested_logical_type(duckdb::LogicalType const& type)
{
  auto const id = type.id();
  return duckdb::StructType::IsStruct(id) || id == duckdb::LogicalTypeId::LIST ||
         id == duckdb::LogicalTypeId::MAP;
}


//! Insert `factory(std::move(parent.children[i]))` between `parent` and its i-th child. The
//! factory takes ownership of the original child and must return a wrapper subtree that
//! already holds the original as a descendant.
template <typename WrapperFactory>
void wrap_child(sirius::op::sirius_physical_operator& parent,
                std::size_t i,
                WrapperFactory&& factory)
{
  auto original      = std::move(parent.children[i]);
  auto wrapper       = std::forward<WrapperFactory>(factory)(std::move(original));
  parent.children[i] = std::move(wrapper);
}

//! Replace the operator at `slot` with `factory(std::move(slot))`: used for sink-wrap rewrites
//! where the original operator becomes a descendant of the wrapper that now occupies its slot.
template <typename WrapperFactory>
void wrap_above(duckdb::unique_ptr<sirius::op::sirius_physical_operator>& slot,
                WrapperFactory&& factory)
{
  auto original = std::move(slot);
  slot          = std::forward<WrapperFactory>(factory)(std::move(original));
}

//! Replace a HASH_GROUP_BY slot with `GROUPED_AGGREGATE_MERGE → PARTITION → HASH_GROUP_BY →
//! original_input`: the original stays the per-thread sink, PARTITION buckets for the merge.
void wrap_hash_group_by(duckdb::unique_ptr<sirius::op::sirius_physical_operator>& slot,
                        const sirius::operator_params& op_params,
                        duckdb::SiriusContext* observer)
{
  wrap_above(slot, [&](duckdb::unique_ptr<sirius::op::sirius_physical_operator> hgb_op) {
    auto* hgb_ptr = hgb_op.get();

    // Construct the merge while the child still carries the final SQL schema. COUNT(DISTINCT)
    // emits LIST sets locally and only becomes BIGINT after merge post-processing;
    // STDDEV_SAMP emits count/mean/M2 STRUCT states and only becomes DOUBLE after merge; the local
    // schema puts FIRST columns after the partials.
    auto merge = duckdb::make_uniq<sirius::op::sirius_physical_grouped_aggregate_merge>(
      &hgb_ptr->Cast<sirius::op::sirius_physical_grouped_aggregate>(),
      op_params.hash_partition_bytes);

    auto& grouped = hgb_ptr->Cast<sirius::op::sirius_physical_grouped_aggregate>();
    bool const has_supported_count_distinct_layout =
      grouped.has_count_distinct && !grouped.has_avg && !grouped.has_first() &&
      hgb_ptr->types.size() == grouped.num_output_group_columns() + grouped.aggregate_slots.size();
    if (grouped.has_stddev_samp() || grouped.has_first()) {
      hgb_ptr->types = grouped.local_types;
    } else if (has_supported_count_distinct_layout) {
      hgb_ptr->types = grouped.get_count_distinct_local_output_types();
    }

    // Only aggregate-fanout partitions use runtime size estimation.
    auto partition = duckdb::make_uniq<sirius::op::sirius_physical_partition>(
      hgb_ptr->types,
      hgb_ptr->estimated_cardinality,
      sirius::op::partition_spec{grouped.get_output_grouping_indices(), {}, true},
      sirius::op::MemoryBarrierType::FULL,
      observer,
      op_params.enable_runtime_size_estimation);
    auto* partition_ptr = partition.get();
    partition->children.push_back(std::move(hgb_op));

    // Bind merge sizing independently of the local aggregate's explicit key description.
    sirius::op::bind_partition_input(*merge, *partition_ptr);
    merge->children.push_back(std::move(partition));
    return merge;
  });
}

//! Replace an UNGROUPED_AGGREGATE slot with `UNGROUPED_AGGREGATE_MERGE → UNGROUPED_AGGREGATE →
//! original_input`. No PARTITION: the merge consumes the single per-thread accumulator directly.
void wrap_ungrouped_aggregate(duckdb::unique_ptr<sirius::op::sirius_physical_operator>& slot)
{
  wrap_above(slot, [&](duckdb::unique_ptr<sirius::op::sirius_physical_operator> ungrouped_op) {
    auto* ungrouped_ptr = ungrouped_op.get();
    auto merge          = duckdb::make_uniq<sirius::op::sirius_physical_ungrouped_aggregate_merge>(
      &ungrouped_ptr->Cast<sirius::op::sirius_physical_ungrouped_aggregate>());
    // MERGE_AGGREGATE keeps the final SQL schema copied above. The child emits per-task
    // accumulator carriers instead: AVG is SUM + COUNT, so its runtime width is larger than the
    // final width.
    ungrouped_ptr->types = ungrouped_ptr->Cast<sirius::op::sirius_physical_ungrouped_aggregate>()
                             .get_local_output_types();
    merge->children.push_back(std::move(ungrouped_op));
    return merge;
  });
}

//! Terminate one UNION arm with a `PASSTHROUGH_SINK`, which forwards each batch unchanged and
//! unpartitioned into UNION's `"union_{child_idx}"` port. The sink owns that port name — the wiring
//! descriptor and the upstream `next_port_info` both retain a `string_view` into it.
void wrap_union_child(sirius::op::sirius_physical_operator& union_op, std::size_t child_idx)
{
  D_ASSERT(union_op.type == sirius::op::SiriusPhysicalOperatorType::UNION);
  wrap_child(
    union_op, child_idx, [&](duckdb::unique_ptr<sirius::op::sirius_physical_operator> child_orig) {
      auto est_card = child_orig->estimated_cardinality;
      // The binder has already cast every arm to the union's schema.
      auto sink = duckdb::make_uniq<sirius::op::sirius_physical_passthrough_sink>(
        union_op.types, est_card, sirius::op::sirius_physical_union::port_label(child_idx));
      sink->children.push_back(std::move(child_orig));
      return sink;
    });
}

//! Wrap every UNION arm. `wrap_child` replaces the slot in place rather than resizing `children`,
//! so indexing over the original size is safe.
void wrap_union(sirius::op::sirius_physical_operator& union_op)
{
  D_ASSERT(union_op.children.size() >= 2);
  const auto num_children = union_op.children.size();
  for (std::size_t i = 0; i < num_children; i++) {
    wrap_union_child(union_op, i);
  }
}

//! Post-order recursive walk over the plan tree: children are rewritten before the dispatch on
//! `slot->type`, so freshly-inserted wrapper subtrees are never re-visited and no node can be
//! double-wrapped.
void insert_pipeline_operators_recursive(
  duckdb::unique_ptr<sirius::op::sirius_physical_operator>& slot,
  const sirius::operator_params& op_params,
  duckdb::SiriusContext* observer)
{
  if (!slot) { return; }

  for (auto& child_slot : slot->children) {
    insert_pipeline_operators_recursive(child_slot, op_params, observer);
  }

  switch (slot->type) {
    case sirius::op::SiriusPhysicalOperatorType::HASH_GROUP_BY:
      wrap_hash_group_by(slot, op_params, observer);
      break;
    case sirius::op::SiriusPhysicalOperatorType::UNGROUPED_AGGREGATE:
      wrap_ungrouped_aggregate(slot);
      break;
    case sirius::op::SiriusPhysicalOperatorType::STREAMING_LIMIT: {
      auto const has_inline_replicate = [](sirius::op::sirius_physical_operator const& input) {
        auto const* current = &input;
        while (!current->is_source()) {
          if (current->type == sirius::op::SiriusPhysicalOperatorType::REPLICATE) { return true; }
          if (current->children.size() != 1) { break; }
          current = current->children.front().get();
        }
        return false;
      };
      // REPLICATE can return several batches in one task, including through projection/filter.
      // The barrier publishes them separately so LIMIT's one-batch claims remain valid.
      if (slot->children.at(0)->output_order() == sirius::OrderPreservationType::NO_ORDER &&
          !has_inline_replicate(*slot->children.at(0))) {
        auto& limit      = slot->Cast<sirius::op::sirius_physical_streaming_limit>();
        auto replacement = duckdb::make_uniq<sirius::op::sirius_physical_unordered_streaming_limit>(
          limit.types,
          std::move(limit.limit_val),
          std::move(limit.offset_val),
          limit.estimated_cardinality,
          limit.parallel);
        replacement->children = std::move(limit.children);
        slot                  = std::move(replacement);
        break;
      }
      // Claims require complete, position-addressable input before any limit task executes.
      wrap_child(*slot, 0, [](duckdb::unique_ptr<sirius::op::sirius_physical_operator> child) {
        auto sink = duckdb::make_uniq<sirius::op::sirius_physical_passthrough_sink>(
          child->types, child->estimated_cardinality, "default");
        sink->children.push_back(std::move(child));
        return sink;
      });
      break;
    }
    case sirius::op::SiriusPhysicalOperatorType::UNION: wrap_union(*slot); break;
    default: break;
  }
}

bool has_delim_join(duckdb::LogicalOperator const& op)
{
  if (op.type == duckdb::LogicalOperatorType::LOGICAL_DELIM_JOIN) { return true; }
  for (auto const& child : op.children) {
    if (has_delim_join(*child)) { return true; }
  }
  return false;
}

//! Whether a sink's input semantics permit merge fusion. Only sinks with special multi-input
//! wiring, and partition sinks, which need complete upstream input in a single task, are excluded.
bool terminal_sink_supports_fusion(const sirius::op::sirius_physical_operator& sink)
{
  using T = sirius::op::SiriusPhysicalOperatorType;
  switch (sink.type) {
    case T::CTE:
    case T::PARTITION: return false;
    default: return true;
  }
}

//! Whether the path to the first downstream sink is unary, streaming, and safe to fuse.
bool merge_downstream_is_streaming_dead_end(const sirius::op::sirius_physical_operator& merge)
{
  for (auto* cur = merge.get_parent_op(); cur != nullptr; cur = cur->get_parent_op()) {
    if (cur->is_sink()) { return terminal_sink_supports_fusion(*cur); }
    if (cur->is_source() || cur->children.size() != 1) { return false; }
  }
  return false;
}

}  // namespace

void sirius_physical_plan_generator::reject_nested_column_operation(duckdb::Expression const& expr,
                                                                    std::string_view operation)
{
  // A nested-typed BOUND_REF names the offending column directly.
  if (is_nested_logical_type(expr.GetReturnType()) &&
      expr.GetExpressionClass() == duckdb::ExpressionClass::BOUND_REF) {
    auto name = expr.GetName().GetIdentifierName();
    if (name.empty()) { name = expr.ToString(); }
    throw std::runtime_error("nested column operation on column '" + name + "' (" +
                             expr.GetReturnType().ToString() + ") is unsupported in " +
                             std::string(operation) +
                             ": Sirius reads and projects nested columns but cannot operate on "
                             "them yet");
  }

  // Recurse first so a column reference wins over a constructed nested value.
  duckdb::ExpressionIterator::EnumerateChildren(expr,
                                                [&operation](duckdb::Expression const& child) {
                                                  reject_nested_column_operation(child, operation);
                                                });

  // Constructed nested values (struct_pack, list constructors, ...) cannot run
  // on the GPU path either.
  if (is_nested_logical_type(expr.GetReturnType())) {
    throw std::runtime_error("nested column operation on '" + expr.ToString() + "' (" +
                             expr.GetReturnType().ToString() + ") is unsupported in " +
                             std::string(operation));
  }
}

bool sirius_physical_plan_generator::reads_case_mapping(duckdb::Expression const& expression,
                                                        duckdb::LogicalOperator const& child)
{
  if (expression.GetExpressionClass() == duckdb::ExpressionClass::BOUND_FUNCTION) {
    auto const& function = expression.Cast<duckdb::BoundFunctionExpression>();
    auto const id        = sirius::from_duckdb_function_name(
      function.Function().GetName().GetIdentifierName(), function.GetChildren().size());
    if (id == sirius::function_id::lower || id == sirius::function_id::upper) { return true; }
  }
  if (expression.GetExpressionClass() == duckdb::ExpressionClass::BOUND_REF &&
      child.type == duckdb::LogicalOperatorType::LOGICAL_PROJECTION) {
    auto const& projection = child.Cast<duckdb::LogicalProjection>();
    auto const index       = expression.Cast<duckdb::BoundReferenceExpression>().Index();
    return index < projection.expressions.size() &&
           reads_case_mapping(*projection.expressions[index], *projection.children[0]);
  }
  bool found = false;
  duckdb::ExpressionIterator::EnumerateChildren(expression, [&](duckdb::Expression const& term) {
    found = found || reads_case_mapping(term, child);
  });
  return found;
}

void sirius_physical_plan_generator::reject_nested_column_type(duckdb::LogicalType const& type,
                                                               std::string_view column_name,
                                                               std::string_view operation)
{
  if (is_nested_logical_type(type)) {
    throw std::runtime_error("nested column operation on column '" + std::string(column_name) +
                             "' (" + type.ToString() + ") is unsupported in " +
                             std::string(operation) +
                             ": Sirius reads and projects nested columns but cannot operate on "
                             "them yet");
  }
}

sirius_physical_plan_generator::sirius_physical_plan_generator(duckdb::ClientContext& context)
  : context(context)
{
}

sirius_physical_plan_generator::~sirius_physical_plan_generator() {}

void sirius_physical_plan_generator::set_parent_ops(sirius::op::sirius_physical_operator& op,
                                                    sirius::op::sirius_physical_operator* parent)
{
  op.set_parent_op(parent);

  // CTE is transparent on its consumer side: children[0] materializes into the CTE while
  // children[1]'s result is the CTE's tree output. Assign the CTE's
  // own parent to children[1] so the tree-parent wiring never emits
  // consumer_sink -> CTE_pipeline edges, which would close a cycle with the CTE sink's own
  // CTE_pipeline -> consumer emissions.
  if (op.type == sirius::op::SiriusPhysicalOperatorType::CTE) {
    D_ASSERT(op.children.size() == 2);
    set_parent_ops(*op.children[0], &op);
    set_parent_ops(*op.children[1], parent);
    return;
  }

  for (auto& child : op.children) {
    if (child) { set_parent_ops(*child, &op); }
  }
  // RESULT_COLLECTOR keeps its tree child in `plan` (a reference, outside `children[]`) —
  // it's the engine-injected root wrapper. Without descending, the wrapped sink's `_parent_op`
  // stays null and the wiring silently leaves the RESULT_COLLECTOR pipeline with no input
  // source — runtime hang.
  if (op.type == sirius::op::SiriusPhysicalOperatorType::RESULT_COLLECTOR) {
    auto& rc = op.Cast<sirius::op::sirius_physical_result_collector>();
    set_parent_ops(rc.plan, &op);
  }
}

void sirius_physical_plan_generator::mark_fusable_merge_pipelines(
  duckdb::ClientContext& context, sirius::op::sirius_physical_operator& op)
{
  mark_fusable_merge_pipelines(op, merge_fusion_enabled(context));
}

bool sirius_physical_plan_generator::merge_fusion_enabled(duckdb::ClientContext& context)
{
  // Merge fusion is the engine-owned production policy. Unit tests can expose a guarded setting
  // to exercise the unfused reference path without making that implementation detail a user knob.
  duckdb::Value setting;
  bool fusion_enabled = true;
  if (context.TryGetCurrentSetting("fuse_merge_pipelines", setting) && !setting.IsNull()) {
    fusion_enabled = setting.GetValue<bool>();
  }
  return fusion_enabled;
}

void sirius_physical_plan_generator::mark_fusable_merge_pipelines(
  sirius::op::sirius_physical_operator& op, bool fusion_enabled)
{
  // Ungrouped aggregate merges use a different partial-result handoff.
  if (op.type == sirius::op::SiriusPhysicalOperatorType::MERGE_GROUP_BY) {
    op.Cast<sirius::op::sirius_physical_grouped_aggregate_merge>().set_fuse_into_parent(
      fusion_enabled && merge_downstream_is_streaming_dead_end(op));
  }

  for (auto& child : op.children) {
    if (child) { mark_fusable_merge_pipelines(*child, fusion_enabled); }
  }
  // The result collector stores its subtree outside children[].
  if (op.type == sirius::op::SiriusPhysicalOperatorType::RESULT_COLLECTOR) {
    mark_fusable_merge_pipelines(op.Cast<sirius::op::sirius_physical_result_collector>().plan,
                                 fusion_enabled);
  }
}

void sirius_physical_plan_generator::insert_pipeline_operators(
  duckdb::unique_ptr<sirius::op::sirius_physical_operator>& plan)
{
  // Sink wraps use resolved sizing params, or defaults without a context.
  auto sirius_ctx = context.registered_state
                      ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                      : nullptr;
  auto op_params =
    sirius_ctx
      ? *duckdb::query_operator_options(context)
      : sirius::operator_params::with_batch_size(sirius::config::derived_default_batch_size());
  insert_pipeline_operators_recursive(plan, op_params, sirius_ctx.get());
}

duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::create_plan(duckdb::unique_ptr<duckdb::LogicalOperator> op)
{
  // Sirius plans a correlated subquery only as the CTE DuckDB makes of it by default. With
  // `delim_join_as_cte = false` (deprecated in DuckDB) a subquery DuckDB cannot flatten arrives as
  // a delim join instead, which is declined here before any pass reads it.
  if (has_delim_join(*op)) { throw_unsupported_operator("DELIM_JOIN"); }

  auto& profiler = duckdb::QueryProfiler::Get(context);
  {
    auto timer = profiler.StartTimer<duckdb::MetricPhysicalPlannerResolveTypes>();
    op->ResolveOperatorTypes();
  }
  {
    auto timer = profiler.StartTimer<duckdb::MetricPhysicalPlannerColumnBinding>();
    duckdb::ColumnBindingResolver resolver;
    resolver.VisitOperator(*op);
  }
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan;
  {
    auto timer = profiler.StartTimer<duckdb::MetricPhysicalPlannerCreatePlan>();
    plan       = create_plan(*op);
  }

  plan = fold_adjacent_projections(std::move(plan));
  plan->verify();

  // Rewrite the plan tree to contain the pipeline operators so the converter becomes a pure
  // topology pass over `build_pipelines` virtuals; `set_parent_ops` then derives every
  // `_parent_op` from the final tree for the tree-parent-lookup wiring.
  insert_pipeline_operators(plan);
  set_parent_ops(*plan, /*parent=*/nullptr);
  return plan;
}

duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::create_plan(duckdb::LogicalOperator& op)
{
  SIRIUS_LOG_DEBUG("Creating sirius physical plan for logical operator type: {}",
                   duckdb::LogicalOperatorToString(op.type));
  op.estimated_cardinality                                      = op.EstimateCardinality(context);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan = nullptr;

  // SQLNULL-typed columns (e.g. an uncast NULL in VALUES) have no device representation. Reject
  // the plan here so transparent execution falls back to DuckDB CPU.
  for (const auto& type : op.types) {
    if (duckdb::TypeVisitor::Contains(type, duckdb::LogicalTypeId::SQLNULL)) {
      throw_unsupported_operator("SQLNULL_COLUMN");
    }
  }


  switch (op.type) {
    case duckdb::LogicalOperatorType::LOGICAL_GET:
      plan = create_plan(op.Cast<duckdb::LogicalGet>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_PROJECTION:
      plan = create_plan(op.Cast<duckdb::LogicalProjection>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_EMPTY_RESULT:
      plan = create_plan(op.Cast<duckdb::LogicalEmptyResult>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_FILTER:
      plan = create_plan(op.Cast<duckdb::LogicalFilter>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
      plan = create_plan(op.Cast<duckdb::LogicalAggregate>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_LIMIT:
      plan = create_plan(op.Cast<duckdb::LogicalLimit>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_ORDER_BY:
      plan = create_plan(op.Cast<duckdb::LogicalOrder>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_TOP_N:
      plan = create_plan(op.Cast<duckdb::LogicalTopN>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_DUMMY_SCAN:
      plan = create_plan(op.Cast<duckdb::LogicalDummyScan>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_ANY_JOIN:
      plan = create_plan(op.Cast<duckdb::LogicalAnyJoin>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
      plan = create_plan(op.Cast<duckdb::LogicalComparisonJoin>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
      plan = create_plan(op.Cast<duckdb::LogicalCrossProduct>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_UNION:
    case duckdb::LogicalOperatorType::LOGICAL_EXCEPT:
    case duckdb::LogicalOperatorType::LOGICAL_INTERSECT:
      plan = create_plan(op.Cast<duckdb::LogicalSetOperation>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_CHUNK_GET:
      plan = create_plan(op.Cast<duckdb::LogicalColumnDataGet>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_EXPRESSION_GET:
      plan = create_plan(op.Cast<duckdb::LogicalExpressionGet>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_DISTINCT:
      plan = create_plan(op.Cast<duckdb::LogicalDistinct>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
      plan = create_plan(op.Cast<duckdb::LogicalMaterializedCTE>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_CTE_REF:
      plan = create_plan(op.Cast<duckdb::LogicalCTERef>());
      break;
    default: throw_unsupported_operator(duckdb::LogicalOperatorToString(op.type));
  }
  if (!plan) { throw duckdb::InternalException("Physical plan generator - no plan generated"); }

  plan->estimated_cardinality = op.estimated_cardinality;

  return plan;
}

}  // namespace sirius::planner
