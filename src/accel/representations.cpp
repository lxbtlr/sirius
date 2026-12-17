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

#include "accel/representations.hpp"

#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>

namespace sirius::accel {

namespace {

constexpr uint64_t spill_magic = 0x31'4c'4c'49'50'53'52'53;  // "SRSPILL1"

std::filesystem::path new_spill_path(memory_space const& space)
{
  static std::atomic<uint64_t> counter{0};
  auto const dir = std::filesystem::path(std::string(space.get_disk_mount_path()));
  std::filesystem::create_directories(dir);
  return dir / ("sirius-spill-" + std::to_string(::getpid()) + "-" +
                std::to_string(counter.fetch_add(1)) + ".bin");
}

void write_u64(std::ofstream& out, uint64_t value)
{
  out.write(reinterpret_cast<char const*>(&value), sizeof(value));
}

uint64_t read_u64(std::ifstream& in)
{
  uint64_t value = 0;
  in.read(reinterpret_cast<char*>(&value), sizeof(value));
  return value;
}

void write_buffer(std::ofstream& out, host_buffer const& buffer)
{
  write_u64(out, buffer.size());
  out.write(reinterpret_cast<char const*>(buffer.data()),
            static_cast<std::streamsize>(buffer.size()));
}

void read_buffer(std::ifstream& in, host_buffer& buffer)
{
  buffer.resize(read_u64(in));
  in.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
}

memory_space& target_space(memory_space const* space)
{
  if (space == nullptr) { throw std::invalid_argument("converter needs a target memory space"); }
  return const_cast<memory_space&>(*space);
}

reservation_charge charge_to(memory_reservation* reservation, std::size_t bytes)
{
  return reservation ? reservation->charge(bytes) : reservation_charge{};
}

}  // namespace

host_data_representation::host_data_representation(host_table table,
                                                   memory_space& space,
                                                   reservation_charge charge)
  : idata_representation(space), _table(std::move(table)), _charge(std::move(charge))
{
  if (space.get_tier() != tier::HOST) {
    throw std::invalid_argument("host_data_representation needs a HOST memory space");
  }
}

std::unique_ptr<idata_representation> host_data_representation::clone() const
{
  return std::make_unique<host_data_representation>(_table, get_memory_space());
}

disk_data_representation::disk_data_representation(host_table const& table,
                                                   memory_space& space,
                                                   reservation_charge charge)
  : idata_representation(space),
    _path(new_spill_path(space)),
    _types(table.types()),
    _num_rows(table.num_rows()),
    _size_bytes(table.size_bytes()),
    _charge(std::move(charge))
{
  std::ofstream out(_path, std::ios::binary | std::ios::trunc);
  write_u64(out, spill_magic);
  write_u64(out, table.num_columns());
  write_u64(out, table.num_rows());
  for (std::size_t j = 0; j < table.num_columns(); ++j) {
    auto const& column = table.column(j);
    write_u64(out, column.validity.has_value());
    write_buffer(out, column.values);
    if (column.validity) { write_buffer(out, *column.validity); }
    write_buffer(out, column.offsets);
    write_buffer(out, column.chars);
  }
  out.flush();
  if (!out) {
    std::error_code ignored;
    std::filesystem::remove(_path, ignored);
    throw std::runtime_error("failed to write spill file " + _path.string());
  }
}

disk_data_representation::~disk_data_representation()
{
  std::error_code ignored;
  std::filesystem::remove(_path, ignored);
}

host_table disk_data_representation::read() const
{
  std::ifstream in(_path, std::ios::binary);
  if (read_u64(in) != spill_magic) {
    throw std::runtime_error("not a Sirius spill file: " + _path.string());
  }
  auto const n_columns = read_u64(in);
  auto const n_rows    = read_u64(in);
  if (n_columns != _types.size() || n_rows != _num_rows) {
    throw std::runtime_error("spill file does not match its schema: " + _path.string());
  }
  std::vector<host_column> columns(n_columns);
  for (std::size_t j = 0; j < n_columns; ++j) {
    auto& column = columns[j];
    column.type  = _types[j];
    if (read_u64(in) != 0) { column.validity.emplace(); }
    read_buffer(in, column.values);
    if (column.validity) { read_buffer(in, *column.validity); }
    read_buffer(in, column.offsets);
    read_buffer(in, column.chars);
  }
  if (!in) { throw std::runtime_error("failed to read spill file " + _path.string()); }
  return host_table(std::move(columns), n_rows);
}

std::unique_ptr<idata_representation> disk_data_representation::clone() const
{
  return std::make_unique<disk_data_representation>(read(), get_memory_space());
}

void register_builtin_converters(representation_converter_registry& registry)
{
  registry.register_converter<host_data_representation, host_data_representation>(
    [](idata_representation const& source, memory_space const* target, memory_reservation* res)
      -> std::unique_ptr<idata_representation> {
      auto const& table = source.cast<host_data_representation>().table();
      return std::make_unique<host_data_representation>(
        table, target_space(target), charge_to(res, table.size_bytes()));
    });
  registry.register_converter<host_data_representation, disk_data_representation>(
    [](idata_representation const& source, memory_space const* target, memory_reservation* res)
      -> std::unique_ptr<idata_representation> {
      auto const& table = source.cast<host_data_representation>().table();
      return std::make_unique<disk_data_representation>(
        table, target_space(target), charge_to(res, table.size_bytes()));
    });
  registry.register_converter<disk_data_representation, host_data_representation>(
    [](idata_representation const& source, memory_space const* target, memory_reservation* res)
      -> std::unique_ptr<idata_representation> {
      auto const& disk = source.cast<disk_data_representation>();
      return std::make_unique<host_data_representation>(
        disk.read(), target_space(target), charge_to(res, disk.get_size_in_bytes()));
    });
}

}  // namespace sirius::accel
