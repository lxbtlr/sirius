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

#include "duckdb/planner/operator/logical_any_join.hpp"
#include "duckdb/planner/operator/logical_cross_product.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "planner/unsupported_operator.hpp"

namespace sirius::planner {

// No device backend has a nested loop join, which both of these lower to.
duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::create_plan(duckdb::LogicalCrossProduct& /*op*/)
{
  throw_unsupported_operator("CROSS_PRODUCT");
}

duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::create_plan(duckdb::LogicalAnyJoin& /*op*/)
{
  throw_unsupported_operator("ANY_JOIN");
}

}  // namespace sirius::planner
