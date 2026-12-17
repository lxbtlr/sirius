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

#include "transparent/fallback_log.hpp"

#include "planner/unsupported_operator.hpp"

#include <utility>

namespace sirius::transparent {

namespace {

/// The longest prefix of @p text of at most @p bytes bytes that ends on a UTF-8 code point
/// boundary, so DuckDB accepts it as a VARCHAR.
std::string utf8_prefix(std::string_view text, std::size_t bytes)
{
  if (text.size() <= bytes) { return std::string(text); }
  auto end = bytes;
  while (end > 0 && (static_cast<unsigned char>(text[end]) & 0xC0) == 0x80) {
    --end;
  }
  return std::string(text.substr(0, end));
}

}  // namespace

std::string_view to_string(fallback_stage stage) noexcept
{
  switch (stage) {
    case fallback_stage::planning: return "planning";
    case fallback_stage::admission: return "admission";
    case fallback_stage::execution: return "execution";
  }
  return "unknown";
}

void fallback_log::record(std::string_view sql,
                          fallback_stage stage,
                          std::string_view reason,
                          bool plan_generated)
{
  fallback_event event{0,
                       utf8_prefix(sql, sql_prefix_bytes),
                       stage,
                       utf8_prefix(reason, reason_bytes),
                       plan_generated,
                       std::chrono::system_clock::now()};
  std::lock_guard lock(_mutex);
  event.query_id = _next_query_id++;
  if (_events.size() == capacity) { _events.pop_front(); }
  _events.push_back(std::move(event));
}

std::vector<fallback_event> fallback_log::snapshot() const
{
  std::lock_guard lock(_mutex);
  return {_events.begin(), _events.end()};
}

void fallback_log::reset()
{
  std::lock_guard lock(_mutex);
  _events.clear();
}

std::string planning_fallback_reason(std::string_view message)
{
  if (auto reason = planner::unsupported_operator_reason(message)) { return std::move(*reason); }
  return std::string(message);
}

}  // namespace sirius::transparent
