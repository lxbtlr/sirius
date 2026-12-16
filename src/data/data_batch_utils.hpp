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

#include "accel/data_batch.hpp"
#include "accel/representations.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace sirius {

/**
 * @brief Global atomic counter for generating unique data batch IDs.
 *
 * This provides a simple way to generate unique IDs for data batches
 * without requiring a data_repository_manager instance.
 */
inline std::atomic<uint64_t> g_next_batch_id{0};

/**
 * @brief Generate a unique data batch ID.
 */
inline uint64_t get_next_batch_id() { return g_next_batch_id++; }

/**
 * @brief Row count of a batch representation.
 *
 * @param data The representation to inspect.
 * @return The number of rows, or `std::nullopt` when the representation records none.
 */
[[nodiscard]] inline std::optional<std::size_t> representation_num_rows(
  sirius::accel::idata_representation const& data)
{
  if (auto const* device = dynamic_cast<sirius::accel::device_data_representation const*>(&data)) {
    return device->num_rows();
  }
  if (auto const* host = dynamic_cast<sirius::accel::host_data_representation const*>(&data)) {
    return host->table().num_rows();
  }
  if (auto const* disk = dynamic_cast<sirius::accel::disk_data_representation const*>(&data)) {
    return disk->num_rows();
  }
  return std::nullopt;
}

/// @copydoc representation_num_rows(sirius::accel::idata_representation const&)
[[nodiscard]] inline std::optional<std::size_t> representation_num_rows(
  sirius::accel::idata_representation const* data)
{
  if (data == nullptr) { return std::nullopt; }
  return representation_num_rows(*data);
}

/**
 * @brief Row count and decoded size of a batch.
 */
struct batch_rows_and_bytes {
  std::optional<std::size_t> rows;  ///< Number of rows, empty when the representation records none
  std::size_t bytes = 0;            ///< Decoded size in bytes
};

/**
 * @brief Row count and decoded size of a batch, in whichever memory tier it is.
 *
 * Takes a read lock on @p batch while reading. The lock waits while another thread holds the batch
 * exclusively, for example while it is spilled to another tier.
 *
 * @param batch The batch to inspect.
 * @return The row count from representation_num_rows() and the size from
 *         `get_uncompressed_data_size_in_bytes()`. Empty and zero when the batch holds no data.
 */
[[nodiscard]] batch_rows_and_bytes get_batch_rows_and_bytes(sirius::accel::data_batch const& batch);

/**
 * @brief Peak bytes needed to materialize @p data on a device: its logical size; zero for nullptr.
 */
inline std::size_t peak_materialization_bytes(const sirius::accel::idata_representation* data)
{
  return data == nullptr ? 0 : data->get_uncompressed_data_size_in_bytes();
}

/// Wrap @p data in a new data_batch with a fresh id.
inline std::shared_ptr<sirius::accel::data_batch> make_data_batch(
  std::unique_ptr<sirius::accel::idata_representation> data)
{
  return sirius::accel::data_batch::make(get_next_batch_id(), std::move(data));
}

}  // namespace sirius
