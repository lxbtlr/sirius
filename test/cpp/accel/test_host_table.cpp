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

#include "accel/errors.hpp"
#include "accel/host_table.hpp"
#include "catch.hpp"

#include <duckdb/common/types/column/column_data_collection.hpp>
#include <duckdb/common/types/data_chunk.hpp>
#include <duckdb/common/types/date.hpp>
#include <duckdb/common/types/value.hpp>

#include <string>

using sirius::accel::host_table;

namespace {

using duckdb::LogicalType;
using duckdb::Value;

/// One sample per row; every third row is NULL when @p with_nulls.
Value sample(LogicalType const& type, int row, bool with_nulls)
{
  if (with_nulls && row % 3 == 1) { return Value(type); }
  switch (type.id()) {
    case duckdb::LogicalTypeId::BOOLEAN: return Value::BOOLEAN(row % 2 == 0);
    case duckdb::LogicalTypeId::INTEGER: return Value::INTEGER(row * 7 - 100);
    case duckdb::LogicalTypeId::BIGINT: return Value::BIGINT(int64_t{row} * 1'000'000'007LL);
    case duckdb::LogicalTypeId::DOUBLE: return Value::DOUBLE(row * 0.1 - 3.25);
    case duckdb::LogicalTypeId::DECIMAL: return Value::DECIMAL(int64_t{row} * 12345 - 99, 15, 2);
    case duckdb::LogicalTypeId::DATE: return Value::DATE(duckdb::date_t(19000 + row));
    case duckdb::LogicalTypeId::VARCHAR:
      // Mix inlined (<= 12 bytes) and out-of-line strings, and the empty string.
      return Value(row % 4 == 0 ? std::string{} : std::string(static_cast<std::size_t>(row % 20), 'a' + row % 26));
    default: FAIL("unexpected type"); return Value();
  }
}

void fill(duckdb::DataChunk& chunk, int first_row, int count, bool with_nulls)
{
  chunk.Reset();
  chunk.SetChildCardinality(static_cast<duckdb::idx_t>(count));
  for (duckdb::idx_t col = 0; col < chunk.ColumnCount(); ++col) {
    for (int i = 0; i < count; ++i) {
      chunk.SetValue(col, static_cast<duckdb::idx_t>(i),
                     sample(chunk.data[col].GetType(), first_row + i, with_nulls));
    }
  }
}

void check_rows(duckdb::DataChunk& chunk, int first_row, bool with_nulls)
{
  for (duckdb::idx_t col = 0; col < chunk.ColumnCount(); ++col) {
    auto const type = chunk.data[col].GetType();
    for (duckdb::idx_t i = 0; i < chunk.size(); ++i) {
      INFO(type.ToString() << " row " << first_row + static_cast<int>(i));
      CHECK(Value::NotDistinctFrom(chunk.GetValue(col, i),
                                   sample(type, first_row + static_cast<int>(i), with_nulls)));
    }
  }
}

}  // namespace

TEST_CASE("host_table round-trips DuckDB chunks", "[accel][host_table]")
{
  auto const type = GENERATE(as<LogicalType>{},
                             LogicalType::BOOLEAN,
                             LogicalType::INTEGER,
                             LogicalType::BIGINT,
                             LogicalType::DOUBLE,
                             LogicalType::DECIMAL(15, 2),
                             LogicalType::DATE,
                             LogicalType::VARCHAR);
  auto const with_nulls = GENERATE(false, true);
  INFO(type.ToString() << (with_nulls ? " with NULLs" : " without NULLs"));

  duckdb::vector<LogicalType> const types{type, LogicalType::INTEGER};
  duckdb::DataChunk chunk;
  chunk.Initialize(duckdb::Allocator::DefaultAllocator(), types);

  host_table table(types);
  constexpr int rows_per_chunk = 1000;
  for (int c = 0; c < 3; ++c) {
    fill(chunk, c * rows_per_chunk, rows_per_chunk, with_nulls);
    table.append(chunk);
  }
  REQUIRE(table.num_rows() == 3 * rows_per_chunk);
  CHECK(table.column(0).validity.has_value() == with_nulls);
  for (std::size_t j = 0; j < table.num_columns(); ++j) {
    auto const& column = table.column(j);
    CHECK(column.values.padded_size() % 8 == 0);
    CHECK(reinterpret_cast<std::uintptr_t>(column.values.data()) % 8 == 0);
  }

  // Read back across the original chunk boundaries.
  duckdb::DataChunk out;
  out.Initialize(duckdb::Allocator::DefaultAllocator(), types);
  for (int offset = 0; offset < 3 * rows_per_chunk; offset += 700) {
    auto const count = std::min(700, 3 * rows_per_chunk - offset);
    out.Reset();
    table.to_chunk(static_cast<std::size_t>(offset), static_cast<std::size_t>(count), out);
    REQUIRE(out.size() == static_cast<duckdb::idx_t>(count));
    check_rows(out, offset, with_nulls);
  }
}

TEST_CASE("host_table round-trips a ColumnDataCollection", "[accel][host_table]")
{
  duckdb::vector<LogicalType> const types{LogicalType::VARCHAR, LogicalType::DECIMAL(15, 2)};
  duckdb::ColumnDataCollection input(duckdb::Allocator::DefaultAllocator(), types);
  duckdb::DataChunk chunk;
  chunk.Initialize(duckdb::Allocator::DefaultAllocator(), types);
  for (int c = 0; c < 3; ++c) {
    fill(chunk, c * STANDARD_VECTOR_SIZE, STANDARD_VECTOR_SIZE, true);
    input.Append(chunk);
  }

  auto const table = host_table::from_collection(input);
  REQUIRE(table.num_rows() == input.Count());

  duckdb::ColumnDataCollection output(duckdb::Allocator::DefaultAllocator(), types);
  table.to_collection(output);
  REQUIRE(output.Count() == input.Count());
  int first_row = 0;
  for (auto& out : output.Chunks()) {
    check_rows(out, first_row, true);
    first_row += static_cast<int>(out.size());
  }
}

TEST_CASE("host_table rejects types without a layout", "[accel][host_table]")
{
  CHECK(host_table::supports_type(LogicalType::HUGEINT));
  CHECK_FALSE(host_table::supports_type(LogicalType::LIST(LogicalType::INTEGER)));
  CHECK_THROWS_AS(host_table({LogicalType::LIST(LogicalType::INTEGER)}),
                  sirius::not_supported_on_device);
}
