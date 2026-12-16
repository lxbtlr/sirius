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

#include "op/sirius_physical_projection.hpp"

#include "accel/errors.hpp"
#include "data/data_batch_utils.hpp"
#include "expression/ast/reference.hpp"
#include "sirius/exception.hpp"

#include "accel/data_batch.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace sirius {
namespace op {

namespace {

/// Where an output column of the projection comes from.
enum class projection_source { passthrough, evaluated };

/// Per-output-column plan: a pure BOUND_REF passthrough (index = input column index) or an
/// evaluated expression (index = position within the evaluated output table).
struct projection_column_plan {
  projection_source kind;
  std::uint32_t index;
};

}  // namespace

sirius_physical_projection::sirius_physical_projection(
  duckdb::vector<sirius::logical_type> types,
  duckdb::vector<std::unique_ptr<sirius::ast::node>> select_list,
  std::size_t estimated_cardinality)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::PROJECTION, std::move(types), estimated_cardinality),
    select_list(std::move(select_list))
{
  if (this->select_list.empty()) {
    throw invalid_input_exception("[sirius_physical_projection] select_list must not be empty.");
  }
}

std::unique_ptr<operator_data> sirius_physical_projection::execute(const operator_data& input_data)
{
  auto& input = dynamic_cast<const pipelineable_operator_data&>(input_data);
  if (input.get_data_batches().empty()) {
    return std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<sirius::accel::data_batch>>{}, input.get_position());
  }
  throw sirius::not_supported_on_device("sirius_physical_projection::execute");
}

}  // namespace op
}  // namespace sirius
