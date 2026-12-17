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

#include "op/sirius_physical_operator.hpp"

#include <cstdint>

namespace duckdb {
class ClientContext;
class LogicalOperator;
}  // namespace duckdb

namespace sirius::transparent {

/// Where the logical plan a Sirius plan is built from came from: a copy of the plan the optimizer
/// hook captured, or the statement planned again from its SQL.
enum class candidate_origin : uint8_t { copy, replan };

struct validated_gpu_plan {
  duckdb::unique_ptr<op::sirius_physical_operator> plan;
};

/// Build the Sirius plan of @p validation_plan. Throws, typically a NotImplementedException naming
/// the `unsupported_operator:<name>` that declined it, when Sirius cannot plan the statement.
/// The caller holds the planning permit through validation and installation.
validated_gpu_plan validate_gpu_plan(duckdb::ClientContext& context,
                                     duckdb::unique_ptr<duckdb::LogicalOperator>&& validation_plan);

}  // namespace sirius::transparent
