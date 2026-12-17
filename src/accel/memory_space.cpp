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

#include "accel/memory_space.hpp"

#include "accel/errors.hpp"
#include "accel/host_block_pool.hpp"

#include <algorithm>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace sirius::accel {

namespace detail {

/// What a reservation and its charges share. While the reservation lives, charges draw from its
/// reserved bytes; afterwards each returns its bytes straight to the space.
struct reservation_state {
  reservation_state(memory_space* s, std::size_t bytes) : space(s), reserved(bytes) {}

  memory_space* space;
  std::mutex mutex;
  std::size_t reserved;
  std::size_t charged{0};
  bool alive{true};
};

}  // namespace detail

memory_space::memory_space(memory_space_id id,
                           std::size_t capacity,
                           std::size_t memory_limit,
                           std::size_t downgrade_trigger,
                           std::size_t downgrade_stop)
  : _id(id),
    _capacity(capacity),
    _memory_limit(memory_limit),
    _start_downgrading_memory_threshold(downgrade_trigger),
    _stop_downgrading_memory_threshold(downgrade_stop)
{
}

memory_space::memory_space(device_memory_space_config const& config)
  : memory_space(memory_space_id{config.tier(), config.device_id},
                 config.memory_capacity,
                 config.reservation_limit(),
                 config.downgrade_trigger_threshold(),
                 config.downgrade_stop_threshold())
{
}

memory_space::memory_space(host_memory_space_config const& config)
  : memory_space(memory_space_id{config.tier(), config.numa_id},
                 config.memory_capacity,
                 config.reservation_limit(),
                 config.downgrade_trigger_threshold(),
                 config.downgrade_stop_threshold())
{
  _host_pool = std::make_unique<host_block_pool>(
    config.block_size, config.pool_size, config.initial_number_pools);
}

memory_space::memory_space(disk_memory_space_config const& config)
  : memory_space(memory_space_id{config.tier(), config.disk_id},
                 config.memory_capacity,
                 config.reservation_limit(),
                 config.downgrade_trigger_threshold(),
                 config.downgrade_stop_threshold())
{
  if (config.mount_paths.empty()) {
    throw std::invalid_argument("Mount path must be provided for disk memory space");
  }
  _mount_path = config.mount_paths;
}

memory_space::~memory_space() { shutdown(); }

bool memory_space::try_reserve(std::size_t bytes)
{
  std::lock_guard lock(_mutex);
  if (bytes > _memory_limit || _reserved_bytes > _memory_limit - bytes) { return false; }
  _reserved_bytes += bytes;
  _peak_reserved_bytes = std::max(_peak_reserved_bytes, _reserved_bytes);
  return true;
}

std::size_t memory_space::reserve_upto(std::size_t bytes)
{
  std::lock_guard lock(_mutex);
  auto const free = _reserved_bytes >= _memory_limit ? 0 : _memory_limit - _reserved_bytes;
  auto const got  = std::min(bytes, free);
  _reserved_bytes += got;
  _peak_reserved_bytes = std::max(_peak_reserved_bytes, _reserved_bytes);
  return got;
}

void memory_space::release(std::size_t bytes) noexcept
{
  std::lock_guard lock(_mutex);
  _reserved_bytes -= std::min(bytes, _reserved_bytes);
}

std::unique_ptr<memory_reservation> memory_space::wrap(std::size_t bytes)
{
  {
    std::lock_guard lock(_mutex);
    ++_active_reservations;
  }
  return std::unique_ptr<memory_reservation>(
    new memory_reservation(*this, bytes, _notification_channel->get_notifier()));
}

std::unique_ptr<memory_reservation> memory_space::make_reservation_or_null(std::size_t size)
{
  if (!try_reserve(size)) { return nullptr; }
  return wrap(size);
}

std::unique_ptr<memory_reservation> memory_space::make_reservation_upto(std::size_t size)
{
  return wrap(reserve_upto(size));
}

std::unique_ptr<memory_reservation> memory_space::make_reservation(std::size_t size)
{
  if (auto res = make_reservation_or_null(size)) { return res; }
  // Retry once the waiter exists, so a release after the first attempt is not missed.
  notification_channel::scoped_waiter waiter(*_notification_channel);
  auto res = make_reservation_or_null(size);
  while (!res) {
    auto const status = waiter.wait();
    if (status == notification_channel::wait_status::SHUTDOWN) { return nullptr; }
    if (status == notification_channel::wait_status::IDLE) { return make_reservation_upto(size); }
    res = make_reservation_or_null(size);
  }
  return res;
}

std::size_t memory_space::get_active_reservation_count() const
{
  std::lock_guard lock(_mutex);
  return _active_reservations;
}

bool memory_space::should_downgrade_memory() const
{
  return get_total_reserved_memory() >= _start_downgrading_memory_threshold &&
         get_total_reserved_memory() > 0;
}

bool memory_space::should_stop_downgrading_memory() const
{
  return get_total_reserved_memory() <= _stop_downgrading_memory_threshold;
}

std::size_t memory_space::get_amount_to_downgrade() const
{
  auto const used = get_total_reserved_memory();
  return used <= _stop_downgrading_memory_threshold ? 0 : used - _stop_downgrading_memory_threshold;
}

std::size_t memory_space::get_available_memory() const
{
  std::lock_guard lock(_mutex);
  return _reserved_bytes >= _capacity ? 0 : _capacity - _reserved_bytes;
}

std::size_t memory_space::get_total_reserved_memory() const
{
  std::lock_guard lock(_mutex);
  return _reserved_bytes;
}

std::size_t memory_space::get_peak_reserved_memory() const
{
  std::lock_guard lock(_mutex);
  return _peak_reserved_bytes;
}

std::string_view memory_space::get_disk_mount_path() const
{
  if (_id.tier != tier::DISK) {
    throw std::logic_error("get_disk_mount_path called on non-DISK memory space");
  }
  return _mount_path;
}

std::string memory_space::to_string() const
{
  std::ostringstream oss;
  oss << "memory_space(tier=" << accel::to_string(_id.tier) << ", device_id=" << _id.device_id
      << ", limit=" << _memory_limit << ")";
  return oss.str();
}

void memory_space::shutdown()
{
  if (_notification_channel) { _notification_channel->shutdown(); }
}

memory_reservation::memory_reservation(memory_space& space,
                                       std::size_t bytes,
                                       std::unique_ptr<event_notifier> notifier)
  : _space(&space),
    _state(std::make_shared<detail::reservation_state>(&space, bytes)),
    _notifier(std::move(notifier))
{
}

memory_reservation::~memory_reservation()
{
  std::size_t unused;
  {
    std::lock_guard lock(_state->mutex);
    _state->alive    = false;
    unused           = _state->reserved - _state->charged;
    _state->reserved = _state->charged;
  }
  _space->release(unused);
  {
    std::lock_guard lock(_space->_mutex);
    --_space->_active_reservations;
  }
  if (_notifier) { _notifier->post(); }
}

std::size_t memory_reservation::size() const noexcept
{
  std::lock_guard lock(_state->mutex);
  return _state->reserved;
}

std::size_t memory_reservation::allocated_bytes() const noexcept
{
  std::lock_guard lock(_state->mutex);
  return _state->charged;
}

accel::tier memory_reservation::tier() const noexcept { return _space->get_tier(); }

int memory_reservation::device_id() const noexcept { return _space->get_device_id(); }

bool memory_reservation::grow_by(std::size_t additional_bytes)
{
  if (!_space->try_reserve(additional_bytes)) { return false; }
  std::lock_guard lock(_state->mutex);
  _state->reserved += additional_bytes;
  return true;
}

void memory_reservation::shrink_to_fit()
{
  std::size_t unused;
  {
    std::lock_guard lock(_state->mutex);
    unused           = _state->reserved - _state->charged;
    _state->reserved = _state->charged;
  }
  _space->release(unused);
  if (unused > 0 && _notifier) { _notifier->post(); }
}

reservation_charge memory_reservation::charge(std::size_t bytes)
{
  std::size_t shortfall;
  {
    std::lock_guard lock(_state->mutex);
    auto const free = _state->reserved - _state->charged;
    if (bytes <= free) {
      _state->charged += bytes;
      return reservation_charge{_state, bytes};
    }
    shortfall = bytes - free;
  }
  if (!grow_by(shortfall)) {
    throw out_of_memory("allocation of " + std::to_string(bytes) + " bytes exceeds " +
                          _space->to_string() + " reservation of " + std::to_string(size()),
                        bytes);
  }
  std::lock_guard lock(_state->mutex);
  _state->charged += bytes;
  return reservation_charge{_state, bytes};
}

reservation_charge::reservation_charge(std::shared_ptr<detail::reservation_state> state,
                                       std::size_t bytes) noexcept
  : _state(std::move(state)), _bytes(bytes)
{
}

reservation_charge::reservation_charge(reservation_charge&& other) noexcept
  : _state(std::move(other._state)), _bytes(std::exchange(other._bytes, 0))
{
}

reservation_charge& reservation_charge::operator=(reservation_charge&& other) noexcept
{
  if (this != &other) {
    reset();
    _state = std::move(other._state);
    _bytes = std::exchange(other._bytes, 0);
  }
  return *this;
}

reservation_charge::~reservation_charge() { reset(); }

void reservation_charge::reset() noexcept
{
  if (!_state) { return; }
  bool alive;
  {
    std::lock_guard lock(_state->mutex);
    alive = _state->alive;
    _state->charged -= std::min(_bytes, _state->charged);
    // A live reservation keeps the bytes for its next allocation.
    if (!alive) { _state->reserved -= std::min(_bytes, _state->reserved); }
  }
  if (!alive) { _state->space->release(_bytes); }
  _state.reset();
  _bytes = 0;
}

}  // namespace sirius::accel
