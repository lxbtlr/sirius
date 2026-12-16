/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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

#include "accel/notification_channel.hpp"
#include "accel/tier.hpp"

#include <cstddef>
#include <memory>

namespace sirius::accel {

class memory_space;

namespace detail {
struct reservation_state;
}  // namespace detail

/// Bytes allocated on behalf of a reservation, returned when the charge is destroyed.
///
/// A charge may outlive its reservation: the bytes then stay counted in the memory space until
/// the charge goes, as allocated data does. The memory space must outlive the charge.
class reservation_charge {
 public:
  reservation_charge() = default;
  reservation_charge(reservation_charge&& other) noexcept;
  reservation_charge& operator=(reservation_charge&& other) noexcept;
  reservation_charge(reservation_charge const&)            = delete;
  reservation_charge& operator=(reservation_charge const&) = delete;
  ~reservation_charge();

  [[nodiscard]] std::size_t size() const noexcept { return _bytes; }
  explicit operator bool() const noexcept { return _state != nullptr; }

 private:
  friend class memory_reservation;
  reservation_charge(std::shared_ptr<detail::reservation_state> state, std::size_t bytes) noexcept;
  void reset() noexcept;

  std::shared_ptr<detail::reservation_state> _state;
  std::size_t _bytes{0};
};

/// Bytes reserved in one memory space, released when the reservation is destroyed.
class memory_reservation {
 public:
  memory_reservation(memory_reservation const&)            = delete;
  memory_reservation& operator=(memory_reservation const&) = delete;
  memory_reservation(memory_reservation&&)                 = delete;
  memory_reservation& operator=(memory_reservation&&)      = delete;
  ~memory_reservation();

  /// Reserved bytes, including those charged by allocations.
  [[nodiscard]] std::size_t size() const noexcept;
  /// Bytes charged by live allocations.
  [[nodiscard]] std::size_t allocated_bytes() const noexcept;
  [[nodiscard]] accel::tier tier() const noexcept;
  [[nodiscard]] int device_id() const noexcept;
  [[nodiscard]] memory_space& get_memory_space() const noexcept { return *_space; }

  /// Reserve @p additional_bytes more from the space. False if the space cannot provide them.
  bool grow_by(std::size_t additional_bytes);
  /// Return the reserved bytes that no allocation is using.
  void shrink_to_fit();

  /// Charge @p bytes to the reservation, growing it when they do not fit.
  /// @throws out_of_memory if the reservation cannot grow enough
  [[nodiscard]] reservation_charge charge(std::size_t bytes);

 private:
  friend class memory_space;
  memory_reservation(memory_space& space,
                     std::size_t bytes,
                     std::unique_ptr<event_notifier> notifier);

  memory_space* _space;
  std::shared_ptr<detail::reservation_state> _state;
  std::unique_ptr<event_notifier> _notifier;
};

}  // namespace sirius::accel
