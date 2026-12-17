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

#include "accel/data_representation.hpp"
#include "accel/memory_reservation.hpp"
#include "accel/representation_converter.hpp"
#include "accel/tier.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>

namespace sirius::accel {

/// Observable lock state of a data_batch.
enum class batch_state { idle, read_only, mutable_locked };

class read_only_data_batch;
class mutable_data_batch;
class idata_batch_probe;

/// A batch of data in its idle (unlocked) state.
///
/// The data, its tier and its memory space are reachable only through accessors that hold the
/// batch's lock: read_only_data_batch (shared) and mutable_data_batch (exclusive). The batch
/// itself never moves; transitions hand out accessors that keep it alive.
class data_batch : public std::enable_shared_from_this<data_batch> {
  friend class read_only_data_batch;
  friend class mutable_data_batch;

 public:
  /// @throws std::runtime_error if @p data or @p probe is null
  static std::shared_ptr<data_batch> make(
    uint64_t batch_id,
    std::unique_ptr<idata_representation> data,
    std::unique_ptr<idata_batch_probe> probe = std::make_unique<idata_batch_probe>());

  ~data_batch();
  data_batch(data_batch&&)                 = delete;
  data_batch& operator=(data_batch&&)      = delete;
  data_batch(data_batch const&)            = delete;
  data_batch& operator=(data_batch const&) = delete;

  [[nodiscard]] uint64_t get_batch_id() const noexcept { return _batch_id; }

  /// Subscriber interest count, maintained without the lock.
  void subscribe() const;
  /// @throws std::runtime_error if the count is already zero
  void unsubscribe() const;
  [[nodiscard]] std::size_t get_subscriber_count() const;

  [[nodiscard]] batch_state get_state() const { return _state.load(std::memory_order_relaxed); }
  [[nodiscard]] std::size_t get_read_only_count() const
  {
    return _read_only_count.load(std::memory_order_acquire);
  }

  /// Release the accessor's lock and return the idle batch.
  static std::shared_ptr<data_batch const> to_idle(read_only_data_batch&& accessor);
  static std::shared_ptr<data_batch> to_idle(mutable_data_batch&& accessor);

  /// Block for the shared lock. The batch must be owned by a shared_ptr.
  [[nodiscard]] read_only_data_batch to_read_only() const;
  /// Block for the exclusive lock. The batch must be owned by a shared_ptr.
  [[nodiscard]] mutable_data_batch to_mutable();
  [[nodiscard]] std::optional<read_only_data_batch> try_to_read_only() const;
  [[nodiscard]] std::optional<mutable_data_batch> try_to_mutable();

 private:
  data_batch(uint64_t batch_id,
             std::unique_ptr<idata_representation> data,
             std::unique_ptr<idata_batch_probe> probe);

  [[nodiscard]] accel::tier get_current_tier() const { return _data->get_current_tier(); }
  [[nodiscard]] idata_representation* get_data() const { return _data.get(); }
  [[nodiscard]] memory_space* get_memory_space() const;
  void set_data(std::unique_ptr<idata_representation> data);

  uint64_t const _batch_id;
  std::unique_ptr<idata_representation> _data;
  mutable std::shared_mutex _rw_mutex;
  mutable std::atomic<std::size_t> _subscriber_count{0};
  mutable std::atomic<batch_state> _state{batch_state::idle};
  mutable std::atomic<std::size_t> _read_only_count{0};
  std::unique_ptr<idata_batch_probe> _probe;
};

/// Shared-lock accessor. Copying takes another shared lock on the same batch.
class read_only_data_batch {
 public:
  [[nodiscard]] uint64_t get_batch_id() const { return _batch->get_batch_id(); }
  [[nodiscard]] accel::tier get_current_tier() const { return _batch->get_current_tier(); }
  [[nodiscard]] idata_representation const* get_data() const { return _batch->get_data(); }
  [[nodiscard]] memory_space* get_memory_space() const { return _batch->get_memory_space(); }

  /// A deep copy with a new id, in the same memory space.
  [[nodiscard]] std::shared_ptr<data_batch> clone(
    uint64_t new_batch_id,
    std::unique_ptr<idata_batch_probe> probe = std::make_unique<idata_batch_probe>()) const;

  /// A deep copy with a new id, converted to @p TargetRepresentation in @p target_memory_space.
  template <typename TargetRepresentation>
  [[nodiscard]] std::shared_ptr<data_batch> clone_to(
    representation_converter_registry const& registry,
    uint64_t new_batch_id,
    memory_space const* target_memory_space,
    std::unique_ptr<idata_batch_probe> probe = std::make_unique<idata_batch_probe>()) const
  {
    return data_batch::make(
      new_batch_id,
      registry.convert<TargetRepresentation>(*_batch->_data, target_memory_space),
      std::move(probe));
  }

  /// As above, charging the copy to @p reservation.
  template <typename TargetRepresentation>
  [[nodiscard]] std::shared_ptr<data_batch> clone_to(
    representation_converter_registry const& registry,
    uint64_t new_batch_id,
    memory_reservation& reservation,
    std::unique_ptr<idata_batch_probe> probe = std::make_unique<idata_batch_probe>()) const
  {
    return data_batch::make(new_batch_id,
                            registry.convert<TargetRepresentation>(*_batch->_data, reservation),
                            std::move(probe));
  }

  read_only_data_batch(read_only_data_batch&& other) noexcept;
  read_only_data_batch& operator=(read_only_data_batch&& other) noexcept;
  read_only_data_batch(read_only_data_batch const& other);
  read_only_data_batch& operator=(read_only_data_batch const& other);
  ~read_only_data_batch();

 private:
  friend class data_batch;
  read_only_data_batch(std::shared_ptr<data_batch const> parent,
                       std::shared_lock<std::shared_mutex> lock);
  void release() noexcept;

  // Declared before _lock: the lock is released before the batch reference is dropped.
  std::shared_ptr<data_batch const> _batch;
  std::shared_lock<std::shared_mutex> _lock;
};

/// Exclusive-lock accessor. Move-only.
class mutable_data_batch {
 public:
  [[nodiscard]] uint64_t get_batch_id() const { return _batch->get_batch_id(); }
  [[nodiscard]] accel::tier get_current_tier() const { return _batch->get_current_tier(); }
  [[nodiscard]] idata_representation* get_data() const { return _batch->get_data(); }
  [[nodiscard]] memory_space* get_memory_space() const { return _batch->get_memory_space(); }

  /// Replace the representation, destroying the old one.
  void set_data(std::unique_ptr<idata_representation> data) { _batch->set_data(std::move(data)); }

  /// Convert the representation in place to @p TargetRepresentation in @p target_memory_space.
  template <typename TargetRepresentation>
  void convert_to(representation_converter_registry const& registry,
                  memory_space const* target_memory_space)
  {
    convert_with(target_memory_space, [&] {
      return registry.convert<TargetRepresentation>(*_batch->_data, target_memory_space);
    });
  }

  /// As above, in @p reservation's memory space and charged to it.
  template <typename TargetRepresentation>
  void convert_to(representation_converter_registry const& registry,
                  memory_reservation& reservation)
  {
    convert_with(&reservation.get_memory_space(), [&] {
      return registry.convert<TargetRepresentation>(*_batch->_data, reservation);
    });
  }

  [[nodiscard]] std::shared_ptr<data_batch> clone(
    uint64_t new_batch_id,
    std::unique_ptr<idata_batch_probe> probe = std::make_unique<idata_batch_probe>()) const;

  template <typename TargetRepresentation>
  [[nodiscard]] std::shared_ptr<data_batch> clone_to(
    representation_converter_registry const& registry,
    uint64_t new_batch_id,
    memory_space const* target_memory_space,
    std::unique_ptr<idata_batch_probe> probe = std::make_unique<idata_batch_probe>()) const
  {
    return data_batch::make(
      new_batch_id,
      registry.convert<TargetRepresentation>(*_batch->_data, target_memory_space),
      std::move(probe));
  }

  template <typename TargetRepresentation>
  [[nodiscard]] std::shared_ptr<data_batch> clone_to(
    representation_converter_registry const& registry,
    uint64_t new_batch_id,
    memory_reservation& reservation,
    std::unique_ptr<idata_batch_probe> probe = std::make_unique<idata_batch_probe>()) const
  {
    return data_batch::make(new_batch_id,
                            registry.convert<TargetRepresentation>(*_batch->_data, reservation),
                            std::move(probe));
  }

  mutable_data_batch(mutable_data_batch&& other) noexcept;
  mutable_data_batch& operator=(mutable_data_batch&& other) noexcept;
  mutable_data_batch(mutable_data_batch const&)            = delete;
  mutable_data_batch& operator=(mutable_data_batch const&) = delete;
  ~mutable_data_batch();

 private:
  friend class data_batch;
  mutable_data_batch(std::shared_ptr<data_batch> parent, std::unique_lock<std::shared_mutex> lock);

  template <typename Convert>
  void convert_with(memory_space const* target, Convert&& convert);

  // Declared before _lock: the lock is released before the batch reference is dropped.
  std::shared_ptr<data_batch> _batch;
  std::unique_lock<std::shared_mutex> _lock;
};

/// Observes a batch's lifecycle. Callbacks run at construction or under the batch's exclusive
/// lock, so per batch they never run concurrently; they must return quickly. Defaults do nothing.
class idata_batch_probe {
 public:
  idata_batch_probe()          = default;
  virtual ~idata_batch_probe() = default;

  virtual void created([[maybe_unused]] uint64_t batch_id,
                       [[maybe_unused]] idata_representation const& data) noexcept
  {
  }
  virtual void conversion_started(
    [[maybe_unused]] idata_representation const& current_data,
    [[maybe_unused]] memory_space const* target_memory_space) noexcept
  {
  }
  virtual void conversion_completed([[maybe_unused]] idata_representation const& data,
                                    [[maybe_unused]] bool success) noexcept
  {
  }
  virtual void data_replaced([[maybe_unused]] idata_representation const& new_data) noexcept {}
};

template <typename Convert>
void mutable_data_batch::convert_with(memory_space const* target, Convert&& convert)
{
  _batch->_probe->conversion_started(*_batch->_data, target);
  bool success = false;
  struct on_exit {
    data_batch& batch;
    bool const& success;
    ~on_exit() { batch._probe->conversion_completed(*batch._data, success); }
  } notify{*_batch, success};
  _batch->_data = convert();
  success       = true;
}

}  // namespace sirius::accel
