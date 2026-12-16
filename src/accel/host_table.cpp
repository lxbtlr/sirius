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

#include "accel/host_table.hpp"

#include "accel/errors.hpp"

#include <duckdb/common/types/column/column_data_collection.hpp>
#include <duckdb/common/types/data_chunk.hpp>
#include <duckdb/common/types/string_type.hpp>
#include <duckdb/common/types/vector.hpp>
#include <duckdb/common/vector/flat_vector.hpp>
#include <duckdb/common/vector/string_vector.hpp>
#include <duckdb/common/vector/unified_vector_format.hpp>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace sirius::accel {

namespace {

[[nodiscard]] bool is_string(duckdb::LogicalType const& type)
{
  return type.InternalType() == duckdb::PhysicalType::VARCHAR;
}

[[nodiscard]] std::size_t fixed_width(duckdb::LogicalType const& type)
{
  return duckdb::GetTypeIdSize(type.InternalType());
}

void set_bit(host_buffer& bitmap, std::size_t row, bool valid)
{
  auto* bytes = bitmap.as<uint8_t>();
  auto const mask = static_cast<uint8_t>(1u << (row % 8));
  if (valid) {
    bytes[row / 8] |= mask;
  } else {
    bytes[row / 8] &= static_cast<uint8_t>(~mask);
  }
}

/// Create an all-valid bitmap covering @p rows.
host_buffer all_valid(std::size_t rows)
{
  host_buffer bitmap;
  bitmap.resize((rows + 7) / 8);
  for (std::size_t row = 0; row < rows; ++row) {
    set_bit(bitmap, row, true);
  }
  return bitmap;
}

}  // namespace

void host_buffer::resize(std::size_t bytes)
{
  _words.resize((bytes + 7) / 8, 0);
  if (bytes < _size) {
    // Keep the padding past the end zeroed.
    std::memset(data() + bytes, 0, padded_size() - bytes);
  }
  _size = bytes;
}

void host_buffer::append(void const* src, std::size_t bytes)
{
  auto const old_size = _size;
  resize(_size + bytes);
  if (bytes > 0) { std::memcpy(data() + old_size, src, bytes); }
}

bool host_column::is_valid(std::size_t row) const noexcept
{
  if (!validity) { return true; }
  return (validity->as<uint8_t>()[row / 8] >> (row % 8)) & 1u;
}

std::size_t host_column::size_bytes() const noexcept
{
  return values.padded_size() + (validity ? validity->padded_size() : 0) + offsets.padded_size() +
         chars.padded_size();
}

bool host_table::supports_type(duckdb::LogicalType const& type)
{
  auto const physical = type.InternalType();
  return physical == duckdb::PhysicalType::VARCHAR ||
         (duckdb::TypeIsConstantSize(physical) && physical != duckdb::PhysicalType::INVALID);
}

host_table::host_table(std::vector<duckdb::LogicalType> const& types)
{
  _columns.reserve(types.size());
  for (auto const& type : types) {
    if (!supports_type(type)) { throw not_supported_on_device("host_table::" + type.ToString()); }
    host_column column{.type = type};
    // VARCHAR offsets always hold row_count + 1 entries.
    if (is_string(type)) { column.offsets.resize(sizeof(int64_t)); }
    _columns.push_back(std::move(column));
  }
}

std::vector<duckdb::LogicalType> host_table::types() const
{
  std::vector<duckdb::LogicalType> result;
  result.reserve(_columns.size());
  for (auto const& column : _columns) {
    result.push_back(column.type);
  }
  return result;
}

std::size_t host_table::size_bytes() const noexcept
{
  std::size_t total = 0;
  for (auto const& column : _columns) {
    total += column.size_bytes();
  }
  return total;
}

void host_table::append(duckdb::DataChunk& chunk)
{
  if (chunk.ColumnCount() != _columns.size()) {
    throw std::invalid_argument("host_table::append: column count mismatch");
  }
  auto const n     = static_cast<std::size_t>(chunk.size());
  auto const first = _row_count;
  for (std::size_t j = 0; j < _columns.size(); ++j) {
    auto& column = _columns[j];
    auto& vector = chunk.data[j];
    if (vector.GetType() != column.type) {
      throw std::invalid_argument("host_table::append: type mismatch in column " +
                                  std::to_string(j));
    }
    duckdb::UnifiedVectorFormat format;
    vector.ToUnifiedFormat(format);

    bool any_null = false;
    for (std::size_t i = 0; i < n && !any_null; ++i) {
      any_null = !format.validity.RowIsValid(format.sel->get_index(i));
    }
    if (any_null && !column.validity) { column.validity = all_valid(first); }
    if (column.validity) {
      column.validity->resize((first + n + 7) / 8);
      for (std::size_t i = 0; i < n; ++i) {
        set_bit(
          *column.validity, first + i, format.validity.RowIsValid(format.sel->get_index(i)));
      }
    }

    if (is_string(column.type)) {
      auto const* strings = duckdb::UnifiedVectorFormat::GetData<duckdb::string_t>(format);
      column.offsets.resize((first + n + 1) * sizeof(int64_t));
      auto* offsets = column.offsets.as<int64_t>();
      for (std::size_t i = 0; i < n; ++i) {
        auto const idx = format.sel->get_index(i);
        if (format.validity.RowIsValid(idx)) {
          auto const& str = strings[idx];
          column.chars.append(str.GetData(), str.GetSize());
        }
        offsets[first + i + 1] = static_cast<int64_t>(column.chars.size());
      }
    } else {
      auto const width = fixed_width(column.type);
      column.values.resize((first + n) * width);
      auto* dst = column.values.data() + first * width;
      for (std::size_t i = 0; i < n; ++i) {
        auto const idx = format.sel->get_index(i);
        if (format.validity.RowIsValid(idx)) {
          std::memcpy(dst + i * width, format.data + idx * width, width);
        }
      }
    }
  }
  _row_count += n;
}

void host_table::to_chunk(std::size_t offset, std::size_t count, duckdb::DataChunk& chunk) const
{
  if (offset + count > _row_count) {
    throw std::out_of_range("host_table::to_chunk: rows past the end of the table");
  }
  if (chunk.ColumnCount() != _columns.size()) {
    throw std::invalid_argument("host_table::to_chunk: column count mismatch");
  }
  for (std::size_t j = 0; j < _columns.size(); ++j) {
    auto const& column = _columns[j];
    auto& vector       = chunk.data[j];
    vector.SetVectorType(duckdb::VectorType::FLAT_VECTOR);
    auto& validity = duckdb::FlatVector::ValidityMutable(vector);
    validity.Reset();
    if (is_string(column.type)) {
      auto* out           = duckdb::FlatVector::GetDataMutable<duckdb::string_t>(vector);
      auto const* offsets = column.offsets.as<int64_t>();
      auto const* chars   = reinterpret_cast<char const*>(column.chars.data());
      for (std::size_t i = 0; i < count; ++i) {
        auto const row   = offset + i;
        auto const begin = offsets[row];
        out[i]           = duckdb::StringVector::AddString(
          vector, chars + begin, static_cast<duckdb::idx_t>(offsets[row + 1] - begin));
      }
    } else {
      auto const width = fixed_width(column.type);
      std::memcpy(duckdb::FlatVector::GetDataMutable(vector),
                  column.values.data() + offset * width,
                  count * width);
    }
    if (column.validity) {
      for (std::size_t i = 0; i < count; ++i) {
        if (!column.is_valid(offset + i)) { validity.SetInvalid(i); }
      }
    }
  }
  chunk.SetChildCardinality(count);
}

void host_table::to_collection(duckdb::ColumnDataCollection& collection) const
{
  duckdb::DataChunk chunk;
  chunk.Initialize(duckdb::Allocator::DefaultAllocator(), types());
  for (std::size_t offset = 0; offset < _row_count; offset += STANDARD_VECTOR_SIZE) {
    chunk.Reset();
    to_chunk(offset, std::min<std::size_t>(STANDARD_VECTOR_SIZE, _row_count - offset), chunk);
    collection.Append(chunk);
  }
}

host_table host_table::from_chunk(duckdb::DataChunk& chunk)
{
  host_table table(chunk.GetTypes());
  table.append(chunk);
  return table;
}

host_table host_table::from_collection(duckdb::ColumnDataCollection& collection)
{
  host_table table(collection.Types());
  for (auto& chunk : collection.Chunks()) {
    table.append(chunk);
  }
  return table;
}

}  // namespace sirius::accel
