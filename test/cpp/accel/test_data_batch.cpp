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

#include "accel/data_batch.hpp"
#include "accel/data_repository.hpp"
#include "accel/repository_manager.hpp"
#include "accel/representations.hpp"
#include "catch.hpp"

#include <duckdb/common/types/data_chunk.hpp>

#include <filesystem>

using namespace sirius::accel;

namespace {

constexpr std::size_t MiB = std::size_t{1} << 20;

struct host_fixture {
  memory_space host{host_memory_space_config{.numa_id = 0, .memory_capacity = 64 * MiB}};

  std::shared_ptr<data_batch> make_batch(uint64_t id, int32_t value = 0)
  {
    duckdb::DataChunk chunk;
    chunk.Initialize(duckdb::Allocator::DefaultAllocator(), {duckdb::LogicalType::INTEGER});
    chunk.SetChildCardinality(1);
    chunk.SetValue(0, 0, duckdb::Value::INTEGER(value));
    return data_batch::make(
      id, std::make_unique<host_data_representation>(host_table::from_chunk(chunk), host));
  }
};

struct counting_probe : idata_batch_probe {
  int* conversions;
  explicit counting_probe(int* c) : conversions(c) {}
  void conversion_completed(idata_representation const&, bool success) noexcept override
  {
    if (success) { ++*conversions; }
  }
};

}  // namespace

TEST_CASE_METHOD(host_fixture, "data_batch moves between lock states", "[accel][data_batch]")
{
  auto batch = make_batch(7);
  CHECK(batch->get_batch_id() == 7);
  CHECK(batch->get_state() == batch_state::idle);

  {
    auto reader = batch->to_read_only();
    CHECK(batch->get_state() == batch_state::read_only);
    CHECK(reader.get_current_tier() == tier::HOST);
    auto second = reader;
    CHECK(batch->get_read_only_count() == 2);
    CHECK_FALSE(batch->try_to_mutable().has_value());
    std::ignore = data_batch::to_idle(std::move(second));
    CHECK(batch->get_read_only_count() == 1);
    CHECK(batch->get_state() == batch_state::read_only);
  }
  CHECK(batch->get_state() == batch_state::idle);
  CHECK(batch->get_read_only_count() == 0);

  {
    auto writer = batch->to_mutable();
    CHECK(batch->get_state() == batch_state::mutable_locked);
    CHECK_FALSE(batch->try_to_read_only().has_value());
    auto idle = data_batch::to_idle(std::move(writer));
    CHECK(idle == batch);
  }
  CHECK(batch->get_state() == batch_state::idle);
  CHECK(batch->try_to_read_only().has_value());
}

TEST_CASE_METHOD(host_fixture, "data_batch tracks subscribers", "[accel][data_batch]")
{
  auto batch = make_batch(1);
  batch->subscribe();
  batch->subscribe();
  CHECK(batch->get_subscriber_count() == 2);
  batch->unsubscribe();
  batch->unsubscribe();
  CHECK_THROWS_AS(batch->unsubscribe(), std::runtime_error);
  CHECK_THROWS_AS(data_batch::make(2, nullptr), std::runtime_error);
}

TEST_CASE_METHOD(host_fixture,
                 "data_batch converts between HOST and DISK",
                 "[accel][data_batch]")
{
  auto const dir = std::filesystem::temp_directory_path() / "sirius-accel-test-spill";
  memory_space disk(disk_memory_space_config{
    .disk_id = 0, .memory_capacity = 64 * MiB, .mount_paths = dir.string()});
  representation_converter_registry registry;
  register_builtin_converters(registry);

  int conversions = 0;
  duckdb::DataChunk chunk;
  chunk.Initialize(duckdb::Allocator::DefaultAllocator(), {duckdb::LogicalType::VARCHAR});
  chunk.SetChildCardinality(1);
  chunk.SetValue(0, 0, duckdb::Value("spilled"));
  auto batch = data_batch::make(
    3,
    std::make_unique<host_data_representation>(host_table::from_chunk(chunk), host),
    std::make_unique<counting_probe>(&conversions));

  {
    auto disk_reservation = disk.make_reservation(1 * MiB);
    auto writer           = batch->to_mutable();
    writer.convert_to<disk_data_representation>(registry, *disk_reservation);
    CHECK(writer.get_current_tier() == tier::DISK);
    auto const& spilled = writer.get_data()->cast<disk_data_representation>();
    CHECK(std::filesystem::exists(spilled.path()));

    writer.convert_to<host_data_representation>(registry, &host);
    CHECK(writer.get_current_tier() == tier::HOST);
    auto const& table = writer.get_data()->cast<host_data_representation>().table();
    duckdb::DataChunk out;
    out.Initialize(duckdb::Allocator::DefaultAllocator(), table.types());
    table.to_chunk(0, 1, out);
    CHECK(out.GetValue(0, 0) == duckdb::Value("spilled"));
  }
  CHECK(conversions == 2);
  CHECK(disk.get_total_reserved_memory() == 0);
  std::filesystem::remove_all(dir);
}

TEST_CASE_METHOD(host_fixture, "data_repository pushes and pops batches", "[accel][repository]")
{
  data_repository repo;
  CHECK(repo.empty());
  repo.add_data_batch(make_batch(1));
  repo.add_data_batch(make_batch(2));
  repo.add_data_batch(make_batch(3), 2);
  CHECK(repo.num_partitions() == 3);
  CHECK(repo.size() == 2);
  CHECK(repo.total_size() == 3);
  CHECK(repo.get_ordering() == data_repository_ordering::UNORDERED);

  CHECK(repo.pop_data_batch_by_id(2)->get_batch_id() == 2);
  CHECK(repo.pop_next_data_batch()->get_batch_id() == 1);
  CHECK(repo.pop_next_data_batch() == nullptr);
  CHECK(repo.pop_next_data_batch(2)->get_batch_id() == 3);
  CHECK(repo.all_empty());
  CHECK_THROWS_AS(repo.pop_next_data_batch(5), std::out_of_range);
  CHECK_THROWS_AS(repo.add_data_batch_at_position(make_batch(4), 0), repository_ordering_error);
}

TEST_CASE_METHOD(host_fixture,
                 "data_repository keeps positioned batches in order",
                 "[accel][repository]")
{
  data_repository repo;
  repo.add_data_batch_at_position(make_batch(10), 5);
  repo.add_data_batch_at_position(make_batch(11), 1);
  CHECK(repo.get_ordering() == data_repository_ordering::ORDERED);
  CHECK(repo.get_positions() == std::vector<std::size_t>{1, 5});
  CHECK(repo.get_data_batch_by_position(5)->get_batch_id() == 10);
  CHECK_THROWS_AS(repo.add_data_batch_at_position(make_batch(12), 1), repository_duplicate_error);
  CHECK_THROWS_AS(repo.add_data_batch(make_batch(13)), repository_ordering_error);
  CHECK(repo.pop_data_batch_by_position(1)->get_batch_id() == 11);
  CHECK(repo.size() == 1);
}

TEST_CASE_METHOD(host_fixture, "repository_manager wires ports", "[accel][repository]")
{
  repository_manager manager;
  manager.add_new_repository(1, "out", std::make_unique<data_repository>());
  manager.add_new_repository(2, "in", std::make_unique<data_repository>());
  CHECK_THROWS(manager.add_new_repository(1, "out", std::make_unique<data_repository>()));
  manager.get_repository(1, "out")->add_data_batch(make_batch(manager.get_next_data_batch_id()));
  CHECK(manager.get_next_data_batch_id() == 1);
  CHECK(manager.get_repositories().size() == 2);

  auto leaked = manager.clear_all_repositories();
  REQUIRE(leaked.size() == 1);
  CHECK(leaked[0].operator_id == 1);
  CHECK(leaked[0].port_id == "out");
  CHECK(leaked[0].count == 1);
}
