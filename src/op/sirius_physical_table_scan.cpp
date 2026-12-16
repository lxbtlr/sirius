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

#include "op/sirius_physical_table_scan.hpp"

#include "accel/data_batch.hpp"
#include "accel/errors.hpp"
#include "sirius_config.hpp"

#include <utility>

namespace sirius {
namespace op {
sirius_physical_table_scan::~sirius_physical_table_scan() = default;

uint64_t get_chunk_data_byte_size(sirius::logical_type type, std::size_t cardinality)
{
  return cardinality * type.fixed_width_byte_size();
}

sirius_physical_table_scan::sirius_physical_table_scan(
  duckdb::vector<sirius::logical_type> types,
  duckdb::BoundTableFunction function_p,
  duckdb::unique_ptr<duckdb::FunctionData> bind_data_p,
  duckdb::vector<sirius::logical_type> returned_types_p,
  duckdb::vector<duckdb::ColumnIndex> column_ids_p,
  duckdb::vector<std::size_t> projection_ids_p,
  duckdb::vector<std::string> names_p,
  duckdb::unique_ptr<duckdb::TableFilterSet> table_filters_p,
  std::size_t estimated_cardinality,
  duckdb::ExtraOperatorInfo extra_info,
  duckdb::vector<duckdb::Value> parameters_p,
  duckdb::virtual_column_map_t virtual_columns_p,
  std::size_t projected_output_count_p,
  duckdb::vector<duckdb::LogicalType> duckdb_types_p)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::TABLE_SCAN, std::move(types), estimated_cardinality),
    function(std::move(function_p)),
    duckdb_types(std::move(duckdb_types_p)),
    bind_data(std::move(bind_data_p)),
    returned_types(std::move(returned_types_p)),
    column_ids(std::move(column_ids_p)),
    projection_ids(std::move(projection_ids_p)),
    projected_output_count(projected_output_count_p),
    names(std::move(names_p)),
    table_filters(std::move(table_filters_p)),
    extra_info(std::move(extra_info)),
    parameters(std::move(parameters_p)),
    virtual_columns(std::move(virtual_columns_p))
{
}

std::unique_ptr<operator_data> sirius_physical_table_scan::get_next_task_input_data()
{
  // Coalesce multiple small scan batches into a single task to reduce per-task
  // overhead and improve GPU utilization. The batches are concatenated into one
  // table in execute().
  D_ASSERT(ports.size() == 1);
  auto& [port_name, port_ptr] = *ports.begin();

  std::vector<std::shared_ptr<sirius::accel::data_batch>> input_batch;
  std::optional<std::size_t> position;
  uint64_t accumulated_bytes = 0;
  size_t batch_count         = 0;
  // Cap per-task batch count to avoid grabbing too many compressed batches
  // whose representation bytes understate their actual GPU processing cost.
  constexpr size_t max_batches_per_task = 32;
  while (true) {
    auto [batch, batch_position] = port_ptr->repo->pop_next_data_batch_with_position();
    position                     = batch_position;
    if (!batch) { break; }
    uint64_t batch_bytes = 0;
    {
      auto ro = batch->to_read_only();
      if (ro.get_data()) { batch_bytes = ro.get_data()->get_size_in_bytes(); }
    }
    accumulated_bytes += batch_bytes;
    input_batch.push_back(std::move(batch));
    ++batch_count;
    if (position) { break; }
    if (accumulated_bytes >= config::DEFAULT_SCAN_TASK_BATCH_SIZE ||
        batch_count >= max_batches_per_task) {
      break;
    }
  }
  if (input_batch.empty()) { return nullptr; }
  return std::make_unique<pipelineable_operator_data>(input_batch, position);
}

std::unique_ptr<operator_data> sirius_physical_table_scan::execute(const operator_data& input_data)
{
  auto& input = dynamic_cast<const pipelineable_operator_data&>(input_data);
  if (passthrough) {
    return std::make_unique<pipelineable_operator_data>(input.get_data_batches(),
                                                        input.get_position());
  }
  if (input.get_data_batches().empty()) { return std::make_unique<pipelineable_operator_data>(); }
  throw sirius::not_supported_on_device("sirius_physical_table_scan::execute");
}

}  // namespace op
}  // namespace sirius
