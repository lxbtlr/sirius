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

#include "accel/accel_memory_config.hpp"
#include "accel/memory_reservation.hpp"
#include "accel/notification_channel.hpp"
#include "accel/tier.hpp"

#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>

namespace sirius::accel {

class host_block_pool;

/// One memory location, identified by tier and device id, with a byte budget that reservations
/// draw from. Reservations never exceed the reservation limit; the downgrade thresholds are
/// measured against the capacity.
class memory_space {
 public:
  explicit memory_space(device_memory_space_config const& config);
  explicit memory_space(host_memory_space_config const& config);
  explicit memory_space(disk_memory_space_config const& config);

  memory_space(memory_space const&)            = delete;
  memory_space& operator=(memory_space const&) = delete;
  memory_space(memory_space&&)                 = delete;
  memory_space& operator=(memory_space&&)      = delete;
  ~memory_space();

  bool operator==(memory_space const& other) const noexcept { return _id == other._id; }

  [[nodiscard]] memory_space_id get_id() const noexcept { return _id; }
  [[nodiscard]] accel::tier get_tier() const noexcept { return _id.tier; }
  [[nodiscard]] int get_device_id() const noexcept { return _id.device_id; }

  /// Reserve @p size bytes now, or return nullptr.
  std::unique_ptr<memory_reservation> make_reservation_or_null(std::size_t size);
  /// Reserve up to @p size bytes now; the result may be empty.
  std::unique_ptr<memory_reservation> make_reservation_upto(std::size_t size);
  /// Reserve @p size bytes, blocking until they are free. Returns nullptr after shutdown(). If no
  /// outstanding reservation can free memory, returns make_reservation_upto(size) instead.
  std::unique_ptr<memory_reservation> make_reservation(std::size_t size);

  [[nodiscard]] std::size_t get_active_reservation_count() const;
  [[nodiscard]] bool should_downgrade_memory() const;
  [[nodiscard]] bool should_stop_downgrading_memory() const;
  [[nodiscard]] std::size_t get_amount_to_downgrade() const;

  /// Capacity minus reserved bytes.
  [[nodiscard]] std::size_t get_available_memory() const;
  [[nodiscard]] std::size_t get_total_reserved_memory() const;
  [[nodiscard]] std::size_t get_peak_reserved_memory() const;
  /// The reservation limit.
  [[nodiscard]] std::size_t get_max_memory() const noexcept { return _memory_limit; }
  [[nodiscard]] std::size_t get_capacity() const noexcept { return _capacity; }

  /// The fixed-size block pool of a HOST space; nullptr for other tiers.
  [[nodiscard]] host_block_pool* get_host_block_pool() const noexcept { return _host_pool.get(); }

  /// @throws std::logic_error if this is not a DISK space
  [[nodiscard]] std::string_view get_disk_mount_path() const;

  [[nodiscard]] std::string to_string() const;

  /// Wake every caller blocked in make_reservation; each returns nullptr.
  void shutdown();

 private:
  friend class memory_reservation;
  friend class reservation_charge;

  memory_space(memory_space_id id,
               std::size_t capacity,
               std::size_t memory_limit,
               std::size_t downgrade_trigger,
               std::size_t downgrade_stop);

  bool try_reserve(std::size_t bytes);
  std::size_t reserve_upto(std::size_t bytes);
  void release(std::size_t bytes) noexcept;
  std::unique_ptr<memory_reservation> wrap(std::size_t bytes);

  memory_space_id const _id;
  std::size_t const _capacity;
  std::size_t const _memory_limit;
  std::size_t const _start_downgrading_memory_threshold;
  std::size_t const _stop_downgrading_memory_threshold;

  mutable std::mutex _mutex;
  std::size_t _reserved_bytes{0};
  std::size_t _peak_reserved_bytes{0};
  std::size_t _active_reservations{0};

  std::shared_ptr<notification_channel> _notification_channel =
    std::make_shared<notification_channel>();
  std::unique_ptr<host_block_pool> _host_pool;
  std::string _mount_path;
};

}  // namespace sirius::accel
