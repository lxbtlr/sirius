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

#include "accel/data_representation.hpp"
#include "accel/host_table.hpp"
#include "accel/memory_reservation.hpp"
#include "accel/representation_converter.hpp"

#include <duckdb/common/types.hpp>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <vector>

namespace sirius::accel {

/// Data that lives on a device of the active device backend. Each backend provides its own
/// subclass.
class device_data_representation : public idata_representation {
 public:
  using idata_representation::idata_representation;

  [[nodiscard]] accel::tier tier() const noexcept { return get_current_tier(); }
  [[nodiscard]] std::size_t size_bytes() const { return get_size_in_bytes(); }
  [[nodiscard]] int device_id() const noexcept { return get_device_id(); }
  [[nodiscard]] virtual std::size_t num_rows() const = 0;
};

/// A host_table in a HOST memory space.
class host_data_representation : public idata_representation {
 public:
  /// @param charge Bytes of @p space accounted to the table; may be empty
  host_data_representation(host_table table, memory_space& space, reservation_charge charge = {});

  [[nodiscard]] host_table const& table() const noexcept { return _table; }
  [[nodiscard]] host_table& table() noexcept { return _table; }

  [[nodiscard]] std::size_t get_size_in_bytes() const override { return _table.size_bytes(); }
  [[nodiscard]] std::size_t get_uncompressed_data_size_in_bytes() const override
  {
    return _table.size_bytes();
  }
  [[nodiscard]] std::unique_ptr<idata_representation> clone() const override;

 private:
  host_table _table;
  reservation_charge _charge;
};

/// A host_table spilled to a file in a DISK memory space. The file is removed with the
/// representation.
class disk_data_representation : public idata_representation {
 public:
  /// Write @p table to a new file under @p space's mount path.
  disk_data_representation(host_table const& table,
                           memory_space& space,
                           reservation_charge charge = {});
  ~disk_data_representation() override;
  disk_data_representation(disk_data_representation const&)            = delete;
  disk_data_representation& operator=(disk_data_representation const&) = delete;

  [[nodiscard]] std::filesystem::path const& path() const noexcept { return _path; }
  [[nodiscard]] std::size_t num_rows() const noexcept { return _num_rows; }
  [[nodiscard]] std::vector<duckdb::LogicalType> const& types() const noexcept { return _types; }

  /// Read the table back.
  [[nodiscard]] host_table read() const;

  [[nodiscard]] std::size_t get_size_in_bytes() const override { return _size_bytes; }
  [[nodiscard]] std::size_t get_uncompressed_data_size_in_bytes() const override
  {
    return _size_bytes;
  }
  [[nodiscard]] std::unique_ptr<idata_representation> clone() const override;

 private:
  std::filesystem::path _path;
  std::vector<duckdb::LogicalType> _types;
  std::size_t _num_rows{0};
  std::size_t _size_bytes{0};
  reservation_charge _charge;
};

/// Register the converters between the representations above: HOST to HOST (another NUMA
/// node), HOST to DISK and DISK to HOST.
void register_builtin_converters(representation_converter_registry& registry);

}  // namespace sirius::accel
