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

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace sirius::transparent {

/// Where Sirius left an intercepted statement to DuckDB.
enum class fallback_stage : std::uint8_t {
  planning,   ///< Sirius could not plan it
  admission,  ///< Sirius planned it, but no device can run it
  execution,  ///< it failed on a device and was replayed on the CPU
};

[[nodiscard]] std::string_view to_string(fallback_stage stage) noexcept;

/// One statement left to DuckDB.
struct fallback_event {
  std::uint64_t query_id;  ///< Order in which the log saw the statement, from 1
  std::string sql_prefix;  ///< The statement's first fallback_log::sql_prefix_bytes bytes
  fallback_stage stage;
  std::string reason;   ///< `no_device`, `unsupported_operator:<name>`, or the error message
  bool plan_generated;  ///< Whether Sirius built a physical plan before declining
  std::chrono::system_clock::time_point ts;
};

/// The most recent statements Sirius intercepted and left to DuckDB, read by the
/// `sirius_fallback_log()` table function. Thread-safe.
class fallback_log {
 public:
  static constexpr std::size_t capacity         = 1024;
  static constexpr std::size_t sql_prefix_bytes = 256;
  static constexpr std::size_t reason_bytes     = 1024;

  /// Append an event, dropping the oldest once the log holds `capacity`.
  void record(std::string_view sql,
              fallback_stage stage,
              std::string_view reason,
              bool plan_generated);

  /// The events, oldest first.
  [[nodiscard]] std::vector<fallback_event> snapshot() const;

  /// Drop every event. Query ids keep counting up.
  void reset();

 private:
  mutable std::mutex _mutex;
  std::deque<fallback_event> _events;
  std::uint64_t _next_query_id = 1;
};

/// The reason recorded for a statement Sirius could not plan, from the error's @p message:
/// the `unsupported_operator:<name>` it names, or else the message itself.
[[nodiscard]] std::string planning_fallback_reason(std::string_view message);

/// The reason recorded for a statement Sirius planned but had no device to run on.
inline constexpr std::string_view no_device_reason = "no_device";

}  // namespace sirius::transparent
