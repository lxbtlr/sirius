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

#include "duckdb/catalog/dependency_list.hpp"
#include "duckdb/common/common.hpp"
#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/common/unordered_map.hpp"
#include "duckdb/common/unordered_set.hpp"
#include "expression/ast/order_modifier.hpp"
#include "op/sirius_physical_operator.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sirius::op {
class sirius_physical_table_scan;
}  // namespace sirius::op

namespace duckdb {
class ClientContext;
class Expression;
class FunctionData;
class LogicalType;
struct TableColumn;
class Value;
class LogicalOperator;
class LogicalAggregate;
class LogicalAnyJoin;
class LogicalColumnDataGet;
class LogicalComparisonJoin;
class LogicalCrossProduct;
class LogicalCopyToFile;
class LogicalDistinct;
class LogicalDummyScan;
class LogicalEmptyResult;
class LogicalExpressionGet;
class LogicalFilter;
class LogicalGet;
class LogicalLimit;
class LogicalOrder;
class LogicalTopN;
class LogicalWindow;
class LogicalProjection;
class LogicalSetOperation;
class LogicalMaterializedCTE;
class LogicalCTERef;
class TableFilterSet;
class Binder;
}  // namespace duckdb

namespace sirius::planner {

struct plan_description;

/// Rewrite nested decorrelated `[NOT] EXISTS (... WHERE t.k = outer.k AND t.x <> outer.x)`
/// subqueries over the same table in the optimized, unresolved plan into one scan of `t`: the outer
/// rows become a CTE, LEFT JOINed against `MIN(t.x), MAX(t.x) GROUP BY k` per subquery over `t`
/// restricted to the CTE's distinct keys, plus a filter. Operators above that read the outer rows'
/// columns are repointed to the CTE's scan. Returns the number of subqueries rewritten.
std::size_t rewrite_correlated_inequality_exists(duckdb::ClientContext& context,
                                                 duckdb::Binder& binder,
                                                 duckdb::unique_ptr<duckdb::LogicalOperator>& plan);


//! Bind unpushed filters to output positions; the scan projection must include their columns.
duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> extract_unpushed_scan_filters(
  duckdb::LogicalGet const& op, duckdb::TableFilterSet& table_filters);

//! The physical plan generator generates a physical execution plan from a
//! logical query plan
class sirius_physical_plan_generator {
 public:
  explicit sirius_physical_plan_generator(duckdb::ClientContext& context);
  ~sirius_physical_plan_generator();

  duckdb::LogicalDependencyList dependencies;
  //! The CTE_SCANs planned so far for each materialized CTE, keyed by the CTE's table index.
  duckdb::unordered_map<
    duckdb::TableIndex,
    duckdb::vector<duckdb::const_reference<sirius::op::sirius_physical_operator>>>
    materialized_ctes;

 public:
  //! Creates a plan from the logical operator. This involves resolving column bindings and
  //! generating physical operator nodes.
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::unique_ptr<duckdb::LogicalOperator> logical);

  //! Throws sirius::not_implemented_exception (CPU fallback) unless each @p planned column is its
  //! @p declared type; @p subject names the input in the message.
  static void require_planned_schema(std::span<sirius::logical_type const> planned,
                                     duckdb::vector<duckdb::LogicalType> const& declared,
                                     std::string_view subject);

 protected:
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalOperator& op);

  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalAggregate& op);
  //! Plan an INNER ANY join as a cross product filtered by its condition; other join types throw.
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalAnyJoin& op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalColumnDataGet& op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalComparisonJoin& op);
  // create_plan(duckdb::LogicalCopyDatabase &op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalCreate
  // &op); duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  // create_plan(duckdb::LogicalCreateTable &op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalCreateIndex
  // &op); duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  // create_plan(duckdb::LogicalCreateSecret &op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalCrossProduct& op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalDelete
  // &op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalDistinct& op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalDummyScan& expr);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalEmptyResult& op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalExpressionGet& op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalExport
  // &op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalFilter& op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalGet& op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalLimit& op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalOrder& op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalTopN& op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  // create_plan(duckdb::LogicalPositionalJoin &op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalProjection& op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalInsert
  // &op); duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  // create_plan(duckdb::LogicalCopyToFile &op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalExplain
  // &op);
  //! Dispatches a set operation on its type.
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalSetOperation& op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalUpdate
  // &op); duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  // create_plan(duckdb::LogicalPrepare &expr);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalWindow
  // &expr); duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  // create_plan(duckdb::LogicalExecute &op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalPragma
  // &op); duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  // create_plan(duckdb::LogicalSample &op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalSet &op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalReset &op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalSimple
  // &op); duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  // create_plan(duckdb::LogicalVacuum &op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalUnnest
  // &op); duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  // create_plan(duckdb::LogicalRecursiveCTE &op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalMaterializedCTE& op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalCTERef& op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalPivot &op);

  //! Lowers distinct EXCEPT / INTERSECT to full-row deduplication over a null-safe ANTI / SEMI hash
  //! join, and their ALL forms to tag, UNION ALL, per-group tag sums, and
  //! `sirius_physical_replicate`.
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan_except_intersect(
    duckdb::LogicalSetOperation& op);

  duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan_union(
    duckdb::LogicalSetOperation& op);

  //! One key of the row order under which `plan_dedup` carries each group's row.
  struct dedup_order_key {
    duckdb::idx_t column;                  //!< Child column of the key
    sirius::ast::order_modifier modifier;  //!< Direction and NULL placement
  };

  //! A grouped aggregate over @p child keyed on its @p key_columns, in that order, carrying each of
  //! @p carried_columns through a FIRST; its output is the keys, then the carried columns. Every
  //! carried column comes from each group's first row under @p order, or from any row when it is
  //! empty.
  static duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan_dedup(
    duckdb::unique_ptr<sirius::op::sirius_physical_operator> child,
    std::span<duckdb::idx_t const> key_columns,
    std::span<duckdb::idx_t const> carried_columns,
    std::span<dedup_order_key const> order,
    duckdb::idx_t estimated_cardinality);

  //! `plan_dedup` keyed on every column of @p child, in order, with nothing carried: the
  //! deduplication a distinct `UNION`, `EXCEPT` or `INTERSECT` applies to its result.
  static duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan_full_row_dedup(
    duckdb::unique_ptr<sirius::op::sirius_physical_operator> child,
    duckdb::idx_t estimated_cardinality);

  //! Whether `plan_union` / `plan_except_intersect` end the plan of @p op with
  //! `plan_full_row_dedup`, so its rows are already distinct. A `LogicalDistinct` over such a set
  //! operation emits no second deduplication.
  static bool set_operation_deduplicates(duckdb::LogicalSetOperation const& op) noexcept;

  //! Whether every row @p op produces is distinct because, below any identity projections, it is
  //! a set operation for which `set_operation_deduplicates` holds.
  static bool input_rows_are_distinct(duckdb::LogicalOperator const& op);

  // Sirius reads and projects nested (STRUCT/LIST/MAP) columns but cannot operate
  // on them yet: WHERE / GROUP BY / DISTINCT / JOIN ON over a nested column must fail with a
  // clear error naming the column instead of crashing or returning wrong results.
  // @p operation names the context, e.g. "a filter predicate".
  static void reject_nested_column_operation(duckdb::Expression const& expr,
                                             std::string_view operation);

  // Whether @p expression calls a device lower() or upper(), directly or through a column of the
  // projections below @p child, where DuckDB can move it. NOCASE collates a key as lower(key).
  static bool reads_case_mapping(duckdb::Expression const& expression,
                                 duckdb::LogicalOperator const& child);

  // Same check when only a column type + name are available (e.g. a predicate
  // pushed into LogicalGet::table_filters).
  static void reject_nested_column_type(duckdb::LogicalType const& type,
                                        std::string_view column_name,
                                        std::string_view operation);

 public:
  duckdb::ClientContext& context;

 public:
  //! Recursive post-pass that derives each operator's `_parent_op` from the final tree after
  //! rewrites finish. The engine calls it again after adding the RESULT_COLLECTOR wrapper to
  //! update the wrapped child's parent for tree-parent wiring.
  static void set_parent_ops(sirius::op::sirius_physical_operator& op,
                             sirius::op::sirius_physical_operator* parent);

  //! Mark eligible merge operators for downstream pipeline fusion.
  static void mark_fusable_merge_pipelines(duckdb::ClientContext& context,
                                           sirius::op::sirius_physical_operator& op);

  static bool merge_fusion_enabled(duckdb::ClientContext& context);
  static void mark_fusable_merge_pipelines(sirius::op::sirius_physical_operator& op,
                                           bool fusion_enabled);

  //! Walk the plan tree and insert the pipeline operators (PARTITION, merge operators, union and
  //! limit sinks) so the tree carries the full execution structure before the pipeline converter
  //! runs. Public so wrap-contract tests can drive the rewrite over hand-built operator trees.
  void insert_pipeline_operators(
    duckdb::unique_ptr<sirius::op::sirius_physical_operator>& plan);
};
}  // namespace sirius::planner
