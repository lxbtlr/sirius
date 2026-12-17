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

#include <cstddef>
#include <stdexcept>
#include <string>

namespace sirius {

/// Thrown by an operator body that needs a device kernel the active device backend does not
/// provide. The transparent execution path catches it as a runtime failure and replays the
/// statement on DuckDB.
class not_supported_on_device : public std::runtime_error {
 public:
  explicit not_supported_on_device(std::string const& what)
    : std::runtime_error("not supported on device: " + what), _what_op(what)
  {
  }

  /// The "<operator>::<method>" that was reached.
  [[nodiscard]] std::string const& operation() const noexcept { return _what_op; }

 private:
  std::string _what_op;
};

namespace accel {

/// A device failure that leaves the device runtime unusable for every query, not just the one
/// that saw it. Ordinary per-query failures, such as running out of memory, are not fatal.
class fatal_device_error : public std::runtime_error {
 public:
  /// @param status The backend's name for the failure, such as an error code
  fatal_device_error(std::string status, std::string const& what)
    : std::runtime_error("Sirius device runtime unavailable: " + status + ": " + what),
      _status(std::move(status))
  {
  }

  [[nodiscard]] std::string const& status() const noexcept { return _status; }

 private:
  std::string _status;
};

/// A memory space or reservation could not provide the requested bytes.
class out_of_memory : public std::runtime_error {
 public:
  explicit out_of_memory(std::string const& what, std::size_t requested = 0)
    : std::runtime_error(what), _requested(requested)
  {
  }

  [[nodiscard]] std::size_t requested_bytes() const noexcept { return _requested; }

 private:
  std::size_t _requested;
};

}  // namespace accel
}  // namespace sirius
