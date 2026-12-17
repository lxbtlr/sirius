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
#include "transparent/gpu_plan_validation.hpp"

#include "log/logging.hpp"
#include "planner/sirius_physical_plan_generator.hpp"

#include <duckdb/main/client_context.hpp>
#include <duckdb/planner/logical_operator.hpp>

#include <utility>

namespace sirius::transparent {

validated_gpu_plan validate_gpu_plan(duckdb::ClientContext& context,
                                     duckdb::unique_ptr<duckdb::LogicalOperator>&& validation_plan)
{
  planner::sirius_physical_plan_generator planner(context);
  // Hand the validated plan over instead of discarding it, so the first execution can skip an
  // identical rebuild.
  auto plan = planner.create_plan(std::move(validation_plan));
  SIRIUS_LOG_INFO("Transparent execution: Sirius physical plan generated successfully");
  return {std::move(plan)};
}

}  // namespace sirius::transparent
