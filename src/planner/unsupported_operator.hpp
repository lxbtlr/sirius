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

#pragma once

#include <duckdb/common/exception.hpp>

#include <optional>
#include <string>
#include <string_view>

namespace sirius::planner {

/// Prefix of the reason a plan is declined for an operator Sirius does not implement.
inline constexpr std::string_view unsupported_operator_prefix = "unsupported_operator:";

/// Decline the plan: the statement needs DuckDB operator or table function @p name, which Sirius
/// does not implement. NotImplementedException is the planner's fallback signal, so DuckDB runs the
/// statement instead.
[[noreturn]] inline void throw_unsupported_operator(std::string_view name)
{
  throw duckdb::NotImplementedException(std::string(unsupported_operator_prefix) +
                                        std::string(name));
}

/// The `unsupported_operator:<name>` reason a decline message carries, if it carries one.
[[nodiscard]] inline std::optional<std::string> unsupported_operator_reason(
  std::string_view message)
{
  auto const at = message.find(unsupported_operator_prefix);
  if (at == std::string_view::npos) { return std::nullopt; }
  auto reason = message.substr(at);
  auto const end = reason.find_first_of(" \n\t\"'");
  return std::string(end == std::string_view::npos ? reason : reason.substr(0, end));
}

}  // namespace sirius::planner
