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


#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "exec/stream_bind_catalog.hpp"
#include "exec/stream_plan_bindings.hpp"
#include "expression/ast/from_duckdb.hpp"
#include "expression/ast/node.hpp"
#include "helper/type_conversions.hpp"
#include "log/logging.hpp"
#include "op/sirius_physical_filter.hpp"
#include "op/sirius_physical_table_scan.hpp"
#include "planner/scan_returned_types.hpp"
#include "planner/scan_source_names.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "planner/sirius_plan_projection_utils.hpp"
#include "planner/unsupported_operator.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace sirius::planner {

namespace {

// Pushed-down filters bypass LogicalFilter, so validate the remaining predicate at plan
// time. The runtime translates again because it resolves references against
// batch-relative positions.
void reject_untranslatable_table_filter(duckdb::TableFilter const& filter,
                                        duckdb::LogicalType const& column_type,
                                        std::string const& column_name)
{
  if (duckdb::ExpressionFilter::IsOptionalFilter(filter)) { return; }
  auto column_ref = duckdb::make_uniq<duckdb::BoundReferenceExpression>(column_type, 0);
  auto expression = filter.ToExpression(*column_ref);
  if (sirius::ast::from_duckdb(*expression) == nullptr) {
    throw duckdb::NotImplementedException("Unsupported filter predicate on column '" + column_name +
                                          "' (falling back to CPU): " + expression->ToString());
  }
}

}  // namespace

duckdb::unique_ptr<duckdb::TableFilterSet> create_table_filter_set(
  duckdb::TableFilterSet& table_filters, const duckdb::vector<duckdb::ColumnIndex>& column_ids)
{
  // V2 filter indexes already address column_ids, including multi-column references.
  auto table_filter_set = table_filters.Copy();
  for (auto const& entry : *table_filter_set) {
    if (entry.GetIndex().GetIndex() >= column_ids.size()) {
      throw duckdb::InternalException("Table filter index is outside scan columns");
    }
  }

  return table_filter_set;
}


duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::create_streaming_source_plan(duckdb::LogicalGet& op)
{
  auto const* bind = dynamic_cast<sirius::exec::stream_source_bind_data const*>(op.bind_data.get());
  if (bind == nullptr) {
    throw duckdb::InternalException("sirius_stream_source is missing its stream bind data");
  }

  auto catalog        = sirius::exec::catalog_for(context);
  auto const& binding = catalog->get(bind->stream_id);

  // Projection pushdown is off; a narrowed column list here would disagree with the binder.
  auto column_ids = op.GetColumnIds();
  if (column_ids.size() != binding.types.size()) {
    throw duckdb::NotImplementedException(
      "sirius_stream_source: column projection into a stream read is not supported (stream "
      "declares %llu columns, plan requests %llu)",
      static_cast<unsigned long long>(binding.types.size()),
      static_cast<unsigned long long>(column_ids.size()));
  }

  auto source =
    duckdb::make_uniq<sirius::op::sirius_physical_streaming_source>(binding.types,
                                                                    op.EstimateCardinality(context),
                                                                    binding.repository,
                                                                    binding.expected_senders);

  // Admission sizes the stream from the declared count; the cardinality above is one row
  // for a stream that declared none.
  source->set_declared_rows(binding.estimated_rows);

  // Plan owns op; catalog.built back-pointer for session registration.
  catalog->set_built(bind->stream_id, source.get());
  return source;
}

duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> extract_unpushed_scan_filters(
  duckdb::LogicalGet const& op, duckdb::TableFilterSet& table_filters)
{
  if (!op.function.supports_pushdown_type) { return {}; }
  auto const& column_ids     = op.GetColumnIds();
  auto const& projection_ids = op.projection_ids;
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> select_list;
  duckdb::unordered_set<std::size_t> to_remove;
  for (auto& entry : table_filters) {
    auto column_id = column_ids[entry.GetIndex()].GetPrimaryIndex();
    auto& type     = op.returned_types[column_id];

    // If the table function doesn't support pushdown for this column type,
    // create a separate filter operator for it
    if (!op.function.supports_pushdown_type(*op.bind_data, column_id)) {
      auto const pos = std::find(projection_ids.begin(), projection_ids.end(), entry.GetIndex());
      if (!projection_ids.empty() && pos == projection_ids.end()) {
        throw duckdb::InternalException("Filter column is missing from the scan projection");
      }
      std::size_t column_id_filter = projection_ids.empty()
                                       ? entry.GetIndex().GetIndex()
                                       : static_cast<std::size_t>(pos - projection_ids.begin());
      auto column = duckdb::make_uniq<duckdb::BoundReferenceExpression>(type, column_id_filter);
      select_list.push_back(entry.Filter().ToExpression(*column));
      to_remove.insert(entry.GetIndex());
    }
  }
  for (auto& col : to_remove) {
    table_filters.RemoveFilterByColumnIndex(duckdb::ProjectionIndex(col));
  }
  return select_list;
}

duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::create_plan(duckdb::LogicalGet& op)
{
  if (op.has_pushed_projection) {
    throw duckdb::NotImplementedException(
      "Expressions pushed into a scan are not supported in Sirius");
  }
  auto column_ids = op.GetColumnIds();
  for (auto const& column : column_ids) {
    if (column.IsPushdownExtract()) {
      throw duckdb::NotImplementedException(
        "Nested field extraction pushed into a scan is not supported in Sirius");
    }
  }

  if (!op.children.empty()) {
    throw duckdb::NotImplementedException("Table Input Output functions are not supported yet");
  }

  if (!op.projected_input.empty()) {
    throw duckdb::InternalException(
      "LogicalGet::project_input can only be set for table-in-out functions");
  }

  // STREAMING_SOURCE leaf: fragment-declared repo + senders, not a file scan.
  if (op.function.GetName() == sirius::exec::kStreamSourceFunctionName) {
    return create_streaming_source_plan(op);
  }

  // Only DuckDB's own tables are scanned by Sirius; every other table function (Parquet, Iceberg,
  // the httpfs readers) is read by DuckDB itself.
  auto const function_name = op.function.GetName().GetIdentifierName();
  auto const* native_bind  = dynamic_cast<duckdb::TableScanBindData const*>(op.bind_data.get());
  if (function_name != "seq_scan" || native_bind == nullptr || !native_bind->table.IsDuckTable()) {
    throw_unsupported_operator(function_name);
  }

  duckdb::unique_ptr<duckdb::TableFilterSet> table_filters;
  if (op.table_filters.HasFilters() || op.table_filters.HasMultiColumnFilters()) {
    table_filters = create_table_filter_set(op.table_filters, column_ids);
    // Predicates pushed into table_filters bypass the LogicalFilter guard —
    // reject nested columns here too (e.g. `WHERE items IS NULL`).
    for (auto const& entry : *table_filters) {
      auto const column_id      = column_ids[entry.GetIndex()].GetPrimaryIndex();
      auto const virtual_column = op.virtual_columns.find(column_id);
      if (virtual_column != op.virtual_columns.end()) {
        reject_nested_column_type(virtual_column->second.type,
                                  virtual_column->second.name.GetIdentifierName(),
                                  "a filter predicate");
        reject_untranslatable_table_filter(entry.Filter(),
                                           virtual_column->second.type,
                                           virtual_column->second.name.GetIdentifierName());
      } else if (column_id < op.returned_types.size()) {
        auto const column_name = column_id < op.names.size()
                                   ? op.names[column_id].GetIdentifierName()
                                   : std::to_string(column_id);
        reject_nested_column_type(op.returned_types[column_id], column_name, "a filter predicate");
        reject_untranslatable_table_filter(
          entry.Filter(), op.returned_types[column_id], column_name);
      }
    }
    for (auto const& filter : table_filters->GetMultiColumnFilters()) {
      auto const& expression =
        duckdb::ExpressionFilter::GetExpressionFilter(*filter, "scan planning");
      for (auto index : expression.column_indexes) {
        if (index.GetIndex() >= column_ids.size()) {
          throw duckdb::InternalException("Multi-column filter index is outside scan columns");
        }
        auto const primary = column_ids[index].GetPrimaryIndex();
        if (primary < op.returned_types.size()) {
          auto const column_name = primary < op.names.size() ? op.names[primary].GetIdentifierName()
                                                             : std::to_string(primary);
          reject_nested_column_type(op.returned_types[primary], column_name, "a filter predicate");
        }
      }
      if (!duckdb::ExpressionFilter::IsOptionalFilter(expression) &&
          sirius::ast::from_duckdb(*expression.expr) == nullptr) {
        throw duckdb::NotImplementedException(
          "Unsupported multi-column scan predicate (falling back to CPU): %s",
          expression.expr->ToString());
      }
    }
  }

  if (op.function.dependency) { op.function.dependency(dependencies, op.bind_data.get()); }

  duckdb::unique_ptr<sirius::op::sirius_physical_operator> filter;
  auto& projection_ids = op.projection_ids;

  // Sirius applies the pushed-down filters itself, so every filter column must be in both
  // column_ids and projection_ids. Empty projection_ids means all column_ids are already read and
  // emitted; do not turn that into an explicit projection containing only filter columns.
  // The original types are saved first, because widening projection_ids changes what
  // ResolveOperatorTypes() reports.
  duckdb::vector<duckdb::LogicalType> original_types = op.types;
  auto const projected_output_count                  = original_types.size();

  if (table_filters && !projection_ids.empty()) {
    auto include_column = [&](duckdb::ProjectionIndex index) {
      if (index.GetIndex() >= column_ids.size()) {
        throw duckdb::InternalException("Table filter index is outside scan columns");
      }
      if (std::find(projection_ids.begin(), projection_ids.end(), index) == projection_ids.end()) {
        projection_ids.push_back(index);
      }
    };
    for (auto const& entry : *table_filters) {
      include_column(entry.GetIndex());
    }
    for (auto const& filter : table_filters->GetMultiColumnFilters()) {
      auto const& expr_filter =
        duckdb::ExpressionFilter::GetExpressionFilter(*filter, "scan projection");
      for (auto const index : expr_filter.column_indexes) {
        include_column(index);
      }
    }
  }

  // Handle cases where table function doesn't support pushdown for specific column types
  if (table_filters && op.function.supports_pushdown_type) {
    auto select_list = extract_unpushed_scan_filters(op, *table_filters);

    if (!select_list.empty()) {
      duckdb::vector<duckdb::LogicalType> filter_types;
      for (auto& c : projection_ids) {
        auto column_id = column_ids[c].GetPrimaryIndex();
        filter_types.push_back(op.returned_types[column_id]);
      }
      // sirius_physical_filter owns a single expression; AND-merge predicates when there are many.
      duckdb::unique_ptr<duckdb::Expression> combined;
      if (select_list.size() > 1) {
        auto conjunction = duckdb::make_uniq<duckdb::BoundConjunctionExpression>(
          duckdb::ExpressionType::CONJUNCTION_AND);
        for (auto& expr : select_list) {
          conjunction->GetChildrenMutable().push_back(std::move(expr));
        }
        combined = std::move(conjunction);
      } else {
        combined = std::move(select_list[0]);
      }
      auto unpushed =
        duckdb::make_uniq<sirius::op::sirius_physical_filter>(sirius::from_duckdb_vec(filter_types),
                                                              sirius::ast::from_duckdb(*combined),
                                                              op.estimated_cardinality);
      // These are table filters of the scan, which DuckDB runs in an order of its own.
      unpushed->is_filter_set = true;
      filter                  = std::move(unpushed);
    }
  }
  op.ResolveOperatorTypes();
  auto source_names = scan_source_names(op);
  if (!op.function.projection_pushdown) {
    throw duckdb::InternalException("seq_scan without projection pushdown");
  }

  auto node = duckdb::make_uniq<sirius::op::sirius_physical_table_scan>(
    sirius::from_duckdb_vec(original_types),  // Use original types, not modified
    op.function,
    std::move(op.bind_data),
    scan_returned_types(op.returned_types, column_ids),
    column_ids,
    duckdb::vector<std::size_t>(op.projection_ids.begin(), op.projection_ids.end()),
    std::move(source_names),
    std::move(table_filters),
    op.estimated_cardinality,
    std::move(op.extra_info),
    std::move(op.parameters),
    std::move(op.virtual_columns),
    projected_output_count,
    original_types);
  node->named_parameters = std::move(op.named_parameters);
  node->table_index      = op.table_index.index;
  planned_scan_sources.insert_or_assign(node.get(), &op);
  if (filter) {
    filter->children.push_back(std::move(node));
    return filter;
  }
  return std::move(node);
}

}  // namespace sirius::planner
