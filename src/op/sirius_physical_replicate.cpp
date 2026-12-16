/*
 * Copyright 2026, Sirius Contributors.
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

#include "op/sirius_physical_replicate.hpp"

#include "accel/errors.hpp"
#include "data/data_batch_utils.hpp"
#include "sirius/exception.hpp"

#include "accel/representations.hpp"
#include "accel/data_batch.hpp"

#include <vector>

namespace sirius {
namespace op {

sirius_physical_replicate::sirius_physical_replicate(duckdb::vector<sirius::logical_type> types,
                                                     replicate_limits output_limits,
                                                     std::size_t estimated_cardinality)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::REPLICATE, std::move(types), estimated_cardinality),
    _output_limits(output_limits)
{
  // A table with no columns has no row count to repeat.
  if (this->types.empty()) { throw internal_exception("REPLICATE: no output columns"); }
  if (output_limits.max_rows <= 0 || output_limits.max_bytes == 0) {
    throw internal_exception("REPLICATE: output limits must be positive");
  }
}

std::string sirius_physical_replicate::params_to_string() const
{
  return " (max_rows=" + std::to_string(_output_limits.max_rows) +
         ", max_bytes=" + std::to_string(_output_limits.max_bytes) + ")";
}

std::unique_ptr<operator_data> sirius_physical_replicate::execute(const operator_data& input_data)
{
  auto const& input         = dynamic_cast<const pipelineable_operator_data&>(input_data);
  if (input.get_data_batches().empty()) { return std::make_unique<pipelineable_operator_data>(); }
  throw sirius::not_supported_on_device("sirius_physical_replicate::execute");
}

}  // namespace op
}  // namespace sirius
