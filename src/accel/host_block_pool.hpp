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

#include "accel/memory_reservation.hpp"

#include <cstddef>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace sirius::accel {

/// A pool of fixed-size host blocks, grown a slab of blocks at a time. Transfer buffers between
/// host and device are assembled from these blocks.
class host_block_pool {
 public:
  /// Blocks handed out together; they return to the pool when this is destroyed. The pool must
  /// outlive the allocation.
  class multiple_blocks_allocation {
   public:
    multiple_blocks_allocation(multiple_blocks_allocation const&)            = delete;
    multiple_blocks_allocation& operator=(multiple_blocks_allocation const&) = delete;
    ~multiple_blocks_allocation();

    [[nodiscard]] std::size_t size() const noexcept { return _blocks.size(); }
    [[nodiscard]] std::size_t block_size() const noexcept { return _block_size; }
    [[nodiscard]] std::size_t size_bytes() const noexcept { return _blocks.size() * _block_size; }
    [[nodiscard]] std::span<std::byte> at(std::size_t i) const
    {
      return {_blocks.at(i), _block_size};
    }
    [[nodiscard]] std::span<std::byte* const> blocks() const noexcept { return _blocks; }

   private:
    friend class host_block_pool;
    multiple_blocks_allocation(host_block_pool& pool,
                               std::vector<std::byte*> blocks,
                               reservation_charge charge) noexcept;

    host_block_pool* _pool;
    std::size_t _block_size;
    std::vector<std::byte*> _blocks;
    reservation_charge _charge;
  };

  host_block_pool(std::size_t block_size, std::size_t blocks_per_slab, std::size_t initial_slabs);
  host_block_pool(host_block_pool const&)            = delete;
  host_block_pool& operator=(host_block_pool const&) = delete;
  ~host_block_pool();

  /// Blocks covering @p bytes, charged to @p reservation.
  /// @throws out_of_memory if the reservation cannot cover them
  [[nodiscard]] std::unique_ptr<multiple_blocks_allocation> allocate(
    std::size_t bytes, memory_reservation& reservation);

  [[nodiscard]] std::size_t block_size() const noexcept { return _block_size; }
  [[nodiscard]] std::size_t total_blocks() const;
  [[nodiscard]] std::size_t free_blocks() const;

 private:
  void add_slab();
  void give_back(std::span<std::byte* const> blocks) noexcept;

  std::size_t const _block_size;
  std::size_t const _blocks_per_slab;
  mutable std::mutex _mutex;
  std::vector<std::unique_ptr<std::byte[]>> _slabs;
  std::vector<std::byte*> _free;
};

}  // namespace sirius::accel
