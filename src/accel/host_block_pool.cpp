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

#include "accel/host_block_pool.hpp"

#include <stdexcept>
#include <utility>

namespace sirius::accel {

host_block_pool::multiple_blocks_allocation::multiple_blocks_allocation(
  host_block_pool& pool, std::vector<std::byte*> blocks, reservation_charge charge) noexcept
  : _pool(&pool),
    _block_size(pool.block_size()),
    _blocks(std::move(blocks)),
    _charge(std::move(charge))
{
}

host_block_pool::multiple_blocks_allocation::~multiple_blocks_allocation()
{
  _pool->give_back(_blocks);
}

host_block_pool::host_block_pool(std::size_t block_size,
                                 std::size_t blocks_per_slab,
                                 std::size_t initial_slabs)
  : _block_size(block_size), _blocks_per_slab(blocks_per_slab)
{
  if (block_size == 0 || blocks_per_slab == 0) {
    throw std::invalid_argument("host_block_pool needs a nonzero block size and slab size");
  }
  std::lock_guard lock(_mutex);
  for (std::size_t i = 0; i < initial_slabs; ++i) {
    add_slab();
  }
}

host_block_pool::~host_block_pool() = default;

void host_block_pool::add_slab()
{
  // Default-initialized, so pages are committed on first use rather than zeroed here. Blocks are
  // 8-byte aligned (new[] of std::byte aligns to max_align_t) and block_size is a multiple of 8
  // in every configuration Sirius uses.
  auto slab = std::unique_ptr<std::byte[]>(new std::byte[_block_size * _blocks_per_slab]);
  _free.reserve((_slabs.size() + 1) * _blocks_per_slab);
  for (std::size_t i = 0; i < _blocks_per_slab; ++i) {
    _free.push_back(slab.get() + i * _block_size);
  }
  _slabs.push_back(std::move(slab));
}

std::unique_ptr<host_block_pool::multiple_blocks_allocation> host_block_pool::allocate(
  std::size_t bytes, memory_reservation& reservation)
{
  auto const n_blocks = (bytes + _block_size - 1) / _block_size;
  auto charge         = reservation.charge(n_blocks * _block_size);
  std::vector<std::byte*> blocks;
  blocks.reserve(n_blocks);
  {
    std::lock_guard lock(_mutex);
    while (_free.size() < n_blocks) {
      add_slab();
    }
    blocks.assign(_free.end() - static_cast<std::ptrdiff_t>(n_blocks), _free.end());
    _free.resize(_free.size() - n_blocks);
  }
  return std::unique_ptr<multiple_blocks_allocation>(
    new multiple_blocks_allocation(*this, std::move(blocks), std::move(charge)));
}

void host_block_pool::give_back(std::span<std::byte* const> blocks) noexcept
{
  std::lock_guard lock(_mutex);
  // add_slab() reserves room for every block the pool owns, so this cannot throw.
  _free.insert(_free.end(), blocks.begin(), blocks.end());
}

std::size_t host_block_pool::total_blocks() const
{
  std::lock_guard lock(_mutex);
  return _slabs.size() * _blocks_per_slab;
}

std::size_t host_block_pool::free_blocks() const
{
  std::lock_guard lock(_mutex);
  return _free.size();
}

}  // namespace sirius::accel
