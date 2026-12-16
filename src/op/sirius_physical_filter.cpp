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

#include "op/sirius_physical_filter.hpp"

#include "accel/data_batch.hpp"
#include "accel/errors.hpp"

namespace sirius {
namespace op {

sirius_physical_filter::sirius_physical_filter(duckdb::vector<sirius::logical_type> types,
                                               std::unique_ptr<sirius::ast::node> expression_p,
                                               std::size_t estimated_cardinality,
                                               std::vector<int> output_indices_p)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::FILTER, std::move(types), estimated_cardinality),
    expression(std::move(expression_p))
{
  D_ASSERT(expression != nullptr);
  if (output_indices_p.empty()) {
    output_columns = passthrough{};
  } else {
    output_columns = std::move(output_indices_p);
  }
}

sirius_physical_filter::sirius_physical_filter(duckdb::vector<sirius::logical_type> types,
                                               std::unique_ptr<sirius::ast::node> expression_p,
                                               std::size_t estimated_cardinality)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::FILTER, std::move(types), estimated_cardinality),
    expression(std::move(expression_p)),
    output_columns(passthrough{})
{
  D_ASSERT(expression != nullptr);
}

std::unique_ptr<operator_data> sirius_physical_filter::execute(const operator_data& input_data)
{
  const auto& input         = dynamic_cast<const pipelineable_operator_data&>(input_data);
  if (input.get_data_batches().empty()) {
    return std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<sirius::accel::data_batch>>{}, input.get_position());
  }
  throw sirius::not_supported_on_device("sirius_physical_filter::execute");
}

}  // namespace op
}  // namespace sirius
