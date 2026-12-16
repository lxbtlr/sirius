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

#include "sirius_interface.hpp"

#include "duckdb/main/prepared_statement_data.hpp"
#include "duckdb/main/query_result.hpp"
#include "duckdb/main/settings.hpp"
#include "sirius_context.hpp"

#include <absl/cleanup/cleanup.h>

namespace sirius {
sirius_prepared_statement_data::sirius_prepared_statement_data(
  duckdb::shared_ptr<duckdb::PreparedStatementData> prepared_p,
  duckdb::unique_ptr<op::sirius_physical_operator> sirius_physical_plan_p)
  : sirius_physical_plan(std::move(sirius_physical_plan_p)), prepared(std::move(prepared_p))
{
}

sirius_interface::sirius_interface(duckdb::ClientContext& client_context)
  : client_context(client_context)
{
}

void sirius_interface::sirius_process_error(duckdb::ErrorData& error,
                                            const duckdb::string& query) const
{
  error.FinalizeError();
  if (duckdb::Settings::Get<duckdb::ErrorsAsJSONSetting>(client_context)) {
    error.ConvertErrorToJSON();
  } else {
    error.AddErrorLocation(query);
  }
}

void sirius_interface::cleanup_internal() { sirius_active_query.reset(); }

duckdb::unique_ptr<duckdb::QueryResult> sirius_interface::sirius_execute_query(
  duckdb::ClientContext& context,
  const duckdb::string& query,
  duckdb::shared_ptr<sirius_prepared_statement_data> statement,
  sirius::query_id_t query_id)
{
  D_ASSERT(!sirius_active_query);
  try {
    absl::Cleanup cleanup                = [this] { cleanup_internal(); };
    sirius_active_query                  = duckdb::make_uniq<sirius_active_query_context>();
    sirius_active_query->query           = query;
    sirius_active_query->sirius_prepared = std::move(statement);
    auto& prepared                       = *sirius_active_query->sirius_prepared;
    duckdb::identifier_map_t<duckdb::BoundParameterData> empty_parameters;
    prepared.prepared->Bind(context, empty_parameters);

    sirius_active_query->engine = duckdb::make_uniq<sirius_engine>(context, query_id);
    auto& engine                = *sirius_active_query->engine;
    auto collector =
      duckdb::make_uniq<op::sirius_physical_materialized_collector>(prepared, context);
    D_ASSERT(collector->result_column_types == prepared.prepared->types);
    engine.initialize(std::move(collector));
    engine.execute();
    // Detach the materialized result before releasing the plan and executor.
    return engine.get_result();
  } catch (duckdb::SiriusBeginWindowFailureException&) {
    // Preserve the dynamic type: a partially mutated runtime must not fall back.
    throw;
  } catch (duckdb::SiriusRuntimeUnavailableException&) {
    // The caller routes this typed error to the transaction-preserving fallback.
    throw;
  } catch (std::exception& e) {
    if (auto runtime = context.registered_state->Get<duckdb::SiriusContext>("sirius_state"))
      runtime->get_query_lifecycle_registry().report_failure(std::current_exception(), query_id);
    duckdb::ErrorData error(e);
    sirius_process_error(error, query);
    return duckdb::make_uniq<duckdb::QueryResult>(std::move(error));
  }
}

}  // namespace sirius
