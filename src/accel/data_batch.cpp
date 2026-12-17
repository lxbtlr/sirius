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

#include "accel/data_batch.hpp"

#include <stdexcept>

namespace sirius::accel {

std::shared_ptr<data_batch> data_batch::make(uint64_t batch_id,
                                             std::unique_ptr<idata_representation> data,
                                             std::unique_ptr<idata_batch_probe> probe)
{
  if (data == nullptr) { throw std::runtime_error("data is null in data_batch factory"); }
  if (probe == nullptr) { throw std::runtime_error("probe is null in data_batch factory"); }
  return std::shared_ptr<data_batch>(new data_batch(batch_id, std::move(data), std::move(probe)));
}

data_batch::data_batch(uint64_t batch_id,
                       std::unique_ptr<idata_representation> data,
                       std::unique_ptr<idata_batch_probe> probe)
  : _batch_id(batch_id), _data(std::move(data)), _probe(std::move(probe))
{
  _probe->created(_batch_id, *_data);
}

data_batch::~data_batch() = default;

void data_batch::subscribe() const { _subscriber_count.fetch_add(1, std::memory_order_relaxed); }

void data_batch::unsubscribe() const
{
  auto current = _subscriber_count.load(std::memory_order_relaxed);
  do {
    if (current == 0) {
      throw std::runtime_error("Cannot unsubscribe: subscriber count is already zero");
    }
  } while (!_subscriber_count.compare_exchange_weak(
    current, current - 1, std::memory_order_relaxed, std::memory_order_relaxed));
}

std::size_t data_batch::get_subscriber_count() const
{
  return _subscriber_count.load(std::memory_order_relaxed);
}

memory_space* data_batch::get_memory_space() const
{
  return _data ? &_data->get_memory_space() : nullptr;
}

void data_batch::set_data(std::unique_ptr<idata_representation> data)
{
  if (data == nullptr) { throw std::runtime_error("data is null in data_batch::set_data"); }
  _data = std::move(data);
  _probe->data_replaced(*_data);
}

std::shared_ptr<data_batch const> data_batch::to_idle(read_only_data_batch&& accessor)
{
  auto ptr = accessor._batch;
  { auto released = std::move(accessor); }
  return ptr;
}

std::shared_ptr<data_batch> data_batch::to_idle(mutable_data_batch&& accessor)
{
  auto ptr = accessor._batch;
  { auto released = std::move(accessor); }
  return ptr;
}

read_only_data_batch data_batch::to_read_only() const
{
  auto self = shared_from_this();
  std::shared_lock lock(_rw_mutex);
  return read_only_data_batch(std::move(self), std::move(lock));
}

mutable_data_batch data_batch::to_mutable()
{
  auto self = shared_from_this();
  std::unique_lock lock(_rw_mutex);
  return mutable_data_batch(std::move(self), std::move(lock));
}

std::optional<read_only_data_batch> data_batch::try_to_read_only() const
{
  std::shared_lock lock(_rw_mutex, std::try_to_lock);
  if (!lock.owns_lock()) { return std::nullopt; }
  return read_only_data_batch(shared_from_this(), std::move(lock));
}

std::optional<mutable_data_batch> data_batch::try_to_mutable()
{
  std::unique_lock lock(_rw_mutex, std::try_to_lock);
  if (!lock.owns_lock()) { return std::nullopt; }
  return mutable_data_batch(shared_from_this(), std::move(lock));
}

read_only_data_batch::read_only_data_batch(std::shared_ptr<data_batch const> parent,
                                           std::shared_lock<std::shared_mutex> lock)
  : _batch(std::move(parent)), _lock(std::move(lock))
{
  _batch->_read_only_count.fetch_add(1);
  _batch->_state.store(batch_state::read_only);
}

read_only_data_batch::read_only_data_batch(read_only_data_batch&& other) noexcept
  : _batch(std::move(other._batch)), _lock(std::move(other._lock))
{
}

read_only_data_batch::read_only_data_batch(read_only_data_batch const& other)
  : _batch(other._batch),
    _lock(other._batch ? std::shared_lock<std::shared_mutex>(other._batch->_rw_mutex)
                       : std::shared_lock<std::shared_mutex>())
{
  if (_batch) { _batch->_read_only_count.fetch_add(1); }
}

void read_only_data_batch::release() noexcept
{
  if (!_batch) { return; }
  if (_batch->_read_only_count.fetch_sub(1) == 1) { _batch->_state.store(batch_state::idle); }
  if (_lock.owns_lock()) { _lock.unlock(); }
}

read_only_data_batch& read_only_data_batch::operator=(read_only_data_batch&& other) noexcept
{
  if (this != &other) {
    release();
    _batch = std::move(other._batch);
    _lock  = std::move(other._lock);
  }
  return *this;
}

read_only_data_batch& read_only_data_batch::operator=(read_only_data_batch const& other)
{
  if (this != &other) {
    release();
    _batch = other._batch;
    if (_batch) {
      _lock = std::shared_lock<std::shared_mutex>(_batch->_rw_mutex);
      _batch->_read_only_count.fetch_add(1);
      _batch->_state.store(batch_state::read_only);
    } else {
      _lock = std::shared_lock<std::shared_mutex>();
    }
  }
  return *this;
}

read_only_data_batch::~read_only_data_batch()
{
  if (_batch && _batch->_read_only_count.fetch_sub(1) == 1) {
    _batch->_state.store(batch_state::idle);
  }
}

std::shared_ptr<data_batch> read_only_data_batch::clone(
  uint64_t new_batch_id, std::unique_ptr<idata_batch_probe> probe) const
{
  if (_batch->_data == nullptr) { throw std::runtime_error("Cannot clone: data is null"); }
  return data_batch::make(new_batch_id, _batch->_data->clone(), std::move(probe));
}

mutable_data_batch::mutable_data_batch(std::shared_ptr<data_batch> parent,
                                       std::unique_lock<std::shared_mutex> lock)
  : _batch(std::move(parent)), _lock(std::move(lock))
{
  _batch->_state.store(batch_state::mutable_locked);
}

mutable_data_batch::mutable_data_batch(mutable_data_batch&& other) noexcept
  : _batch(std::move(other._batch)), _lock(std::move(other._lock))
{
}

mutable_data_batch& mutable_data_batch::operator=(mutable_data_batch&& other) noexcept
{
  if (this != &other) {
    if (_batch) {
      _batch->_state.store(batch_state::idle);
      _lock.unlock();
    }
    _batch = std::move(other._batch);
    _lock  = std::move(other._lock);
  }
  return *this;
}

mutable_data_batch::~mutable_data_batch()
{
  if (_batch) { _batch->_state.store(batch_state::idle); }
}

std::shared_ptr<data_batch> mutable_data_batch::clone(
  uint64_t new_batch_id, std::unique_ptr<idata_batch_probe> probe) const
{
  if (_batch->_data == nullptr) { throw std::runtime_error("Cannot clone: data is null"); }
  return data_batch::make(new_batch_id, _batch->_data->clone(), std::move(probe));
}

}  // namespace sirius::accel
