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

#include <duckdb/common/types.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace duckdb {
class ColumnDataCollection;
class DataChunk;
}  // namespace duckdb

namespace sirius::accel {

/// A growable byte buffer that is 8-byte aligned and whose storage is padded to a multiple of 8
/// bytes, the unit of host-to-device transfers.
class host_buffer {
 public:
  [[nodiscard]] std::size_t size() const noexcept { return _size; }
  /// The padded size actually stored.
  [[nodiscard]] std::size_t padded_size() const noexcept { return _words.size() * 8; }
  [[nodiscard]] std::byte* data() noexcept { return reinterpret_cast<std::byte*>(_words.data()); }
  [[nodiscard]] std::byte const* data() const noexcept
  {
    return reinterpret_cast<std::byte const*>(_words.data());
  }
  template <typename T>
  [[nodiscard]] T* as() noexcept
  {
    return reinterpret_cast<T*>(_words.data());
  }
  template <typename T>
  [[nodiscard]] T const* as() const noexcept
  {
    return reinterpret_cast<T const*>(_words.data());
  }

  /// Grow or shrink to @p bytes; new bytes are zero.
  void resize(std::size_t bytes);
  void append(void const* src, std::size_t bytes);

 private:
  std::vector<uint64_t> _words;
  std::size_t _size{0};
};

/// One column of a host_table.
///
/// Fixed-width types keep one value per row in @c values, laid out as DuckDB's physical type
/// (DECIMAL(15,2) is int64, DATE is int32, BOOLEAN is one byte). VARCHAR keeps
/// row_count + 1 int64 offsets into @c chars. @c validity, when present, is a bitmap with one
/// bit per row, least significant bit first, set for valid rows; absent means no NULLs.
struct host_column {
  duckdb::LogicalType type;
  host_buffer values;
  std::optional<host_buffer> validity;
  host_buffer offsets;
  host_buffer chars;

  [[nodiscard]] bool is_valid(std::size_t row) const noexcept;
  [[nodiscard]] std::size_t size_bytes() const noexcept;
};

/// A Sirius-owned columnar batch in host memory.
class host_table {
 public:
  host_table() = default;
  /// An empty table with these column types.
  /// @throws not_supported_on_device for types without a host_table layout
  explicit host_table(std::vector<duckdb::LogicalType> const& types);
  /// A table over existing column buffers, each holding @p num_rows rows.
  host_table(std::vector<host_column> columns, std::size_t num_rows)
    : _columns(std::move(columns)), _row_count(num_rows)
  {
  }

  /// Whether @p type has a host_table layout.
  [[nodiscard]] static bool supports_type(duckdb::LogicalType const& type);

  [[nodiscard]] std::size_t num_rows() const noexcept { return _row_count; }
  [[nodiscard]] std::size_t num_columns() const noexcept { return _columns.size(); }
  [[nodiscard]] host_column const& column(std::size_t i) const { return _columns.at(i); }
  [[nodiscard]] host_column& column(std::size_t i) { return _columns.at(i); }
  [[nodiscard]] std::vector<duckdb::LogicalType> types() const;
  /// Bytes held by the column buffers, including padding.
  [[nodiscard]] std::size_t size_bytes() const noexcept;

  /// Append every row of @p chunk; its types must match.
  void append(duckdb::DataChunk& chunk);
  /// Write rows [offset, offset + count) into @p chunk, which must be initialized with this
  /// table's types and have capacity for @p count rows.
  void to_chunk(std::size_t offset, std::size_t count, duckdb::DataChunk& chunk) const;
  /// Append every row to @p collection.
  void to_collection(duckdb::ColumnDataCollection& collection) const;

  [[nodiscard]] static host_table from_chunk(duckdb::DataChunk& chunk);
  [[nodiscard]] static host_table from_collection(duckdb::ColumnDataCollection& collection);

 private:
  std::vector<host_column> _columns;
  std::size_t _row_count{0};
};

}  // namespace sirius::accel
