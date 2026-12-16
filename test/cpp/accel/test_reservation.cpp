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
#include "accel/host_block_pool.hpp"
#include "accel/reservation_manager.hpp"
#include "catch.hpp"

#include <chrono>
#include <future>
#include <thread>

using namespace sirius::accel;

namespace {

constexpr std::size_t MiB = std::size_t{1} << 20;

host_memory_space_config host_config(int numa_id, std::size_t capacity)
{
  return host_memory_space_config{.numa_id                    = numa_id,
                                  .reservation_limit_fraction = 1.0,
                                  .downgrade_trigger_fraction = 0.75,
                                  .downgrade_stop_fraction    = 0.5,
                                  .memory_capacity            = capacity,
                                  .block_size                 = 64 * 1024,
                                  .pool_size                  = 4,
                                  .initial_number_pools       = 1};
}

}  // namespace

TEST_CASE("memory_space reserves and releases bytes", "[accel][reservation]")
{
  memory_space space(host_config(0, 10 * MiB));
  REQUIRE(space.get_tier() == tier::HOST);
  REQUIRE(space.get_available_memory() == 10 * MiB);

  {
    auto res = space.make_reservation_or_null(4 * MiB);
    REQUIRE(res != nullptr);
    CHECK(res->size() == 4 * MiB);
    CHECK(res->tier() == tier::HOST);
    CHECK(space.get_total_reserved_memory() == 4 * MiB);
    CHECK(space.get_available_memory() == 6 * MiB);
    CHECK(space.get_active_reservation_count() == 1);

    CHECK(space.make_reservation_or_null(7 * MiB) == nullptr);
    auto upto = space.make_reservation_upto(7 * MiB);
    CHECK(upto->size() == 6 * MiB);
    CHECK(space.get_available_memory() == 0);
  }
  CHECK(space.get_total_reserved_memory() == 0);
  CHECK(space.get_active_reservation_count() == 0);
  CHECK(space.get_peak_reserved_memory() == 10 * MiB);
}

TEST_CASE("memory_reservation grows, shrinks and charges allocations", "[accel][reservation]")
{
  memory_space space(host_config(0, 10 * MiB));
  auto res = space.make_reservation(2 * MiB);
  REQUIRE(res);

  CHECK(res->grow_by(3 * MiB));
  CHECK(res->size() == 5 * MiB);
  CHECK_FALSE(res->grow_by(6 * MiB));

  {
    auto charge = res->charge(1 * MiB);
    CHECK(charge.size() == 1 * MiB);
    CHECK(res->allocated_bytes() == 1 * MiB);
    res->shrink_to_fit();
    CHECK(res->size() == 1 * MiB);
    CHECK(space.get_total_reserved_memory() == 1 * MiB);

    // A charge past the reservation grows it from the space.
    auto more = res->charge(2 * MiB);
    CHECK(res->size() == 3 * MiB);
    CHECK_THROWS_AS(res->charge(20 * MiB), out_of_memory);
  }
  CHECK(res->allocated_bytes() == 0);
  CHECK(res->size() == 3 * MiB);
}

TEST_CASE("a charge that outlives its reservation stays counted", "[accel][reservation]")
{
  memory_space space(host_config(0, 10 * MiB));
  reservation_charge charge;
  {
    auto res = space.make_reservation(4 * MiB);
    charge   = res->charge(1 * MiB);
  }
  CHECK(space.get_total_reserved_memory() == 1 * MiB);
  CHECK(space.get_active_reservation_count() == 0);
  charge = reservation_charge{};
  CHECK(space.get_total_reserved_memory() == 0);
}

TEST_CASE("make_reservation blocks until a release frees room", "[accel][reservation]")
{
  memory_space space(host_config(0, 4 * MiB));
  auto held    = space.make_reservation(3 * MiB);
  auto waiting = std::async(std::launch::async, [&] { return space.make_reservation(2 * MiB); });
  CHECK(waiting.wait_for(std::chrono::milliseconds(50)) == std::future_status::timeout);
  held.reset();
  auto got = waiting.get();
  REQUIRE(got);
  CHECK(got->size() == 2 * MiB);
}

TEST_CASE("make_reservation returns null after shutdown", "[accel][reservation]")
{
  memory_space space(host_config(0, 4 * MiB));
  auto held    = space.make_reservation(4 * MiB);
  auto waiting = std::async(std::launch::async, [&] { return space.make_reservation(1 * MiB); });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  space.shutdown();
  CHECK(waiting.get() == nullptr);
}

TEST_CASE("downgrade thresholds follow the reserved bytes", "[accel][reservation]")
{
  memory_space space(host_config(0, 8 * MiB));
  CHECK_FALSE(space.should_downgrade_memory());
  auto res = space.make_reservation(7 * MiB);
  CHECK(space.should_downgrade_memory());
  CHECK_FALSE(space.should_stop_downgrading_memory());
  CHECK(space.get_amount_to_downgrade() == 3 * MiB);
}

TEST_CASE("reservation_manager selects spaces by strategy", "[accel][reservation]")
{
  reservation_manager manager({host_config(0, 4 * MiB),
                               host_config(1, 4 * MiB),
                               disk_memory_space_config{.disk_id         = 0,
                                                        .memory_capacity = 16 * MiB,
                                                        .mount_paths     = "/tmp"}});
  CHECK(manager.get_memory_spaces_for_tier(tier::HOST).size() == 2);
  CHECK(manager.get_memory_spaces_for_tier(tier::DEVICE).empty());
  CHECK(manager.get_memory_space(tier::DISK, 0)->get_disk_mount_path() == "/tmp");

  auto preferred = manager.request_reservation(
    any_memory_space_in_tier_with_preference(tier::HOST, 1), 1 * MiB);
  REQUIRE(preferred);
  CHECK(preferred->device_id() == 1);

  auto specific = manager.request_reservation(specific_memory_space(tier::HOST, 0), 3 * MiB);
  REQUIRE(specific);
  CHECK(specific->device_id() == 0);

  // HOST 0 has 1 MiB left and HOST 1 has 3 MiB; the non-blocking pass finds HOST 1.
  auto spill = manager.request_reservation(any_memory_space_in_tiers({tier::HOST, tier::DISK}),
                                           2 * MiB);
  REQUIRE(spill);
  CHECK(spill->tier() == tier::HOST);
  CHECK(spill->device_id() == 1);

  CHECK(manager.request_reservation(any_memory_space_in_tier(tier::DEVICE), 1) == nullptr);
  CHECK(manager.get_total_reserved_memory() == 6 * MiB);
  CHECK(manager.get_active_reservation_count_for_tier(tier::HOST) == 3);
}

TEST_CASE("reservation_manager rejects bad configurations", "[accel][reservation]")
{
  CHECK_THROWS_AS(reservation_manager({}), std::invalid_argument);
  CHECK_THROWS_AS(reservation_manager({std::monostate{}}), std::invalid_argument);
  CHECK_THROWS_AS(reservation_manager({host_config(0, MiB), host_config(0, MiB)}),
                  std::invalid_argument);
}

TEST_CASE("host_block_pool hands out blocks charged to a reservation", "[accel][reservation]")
{
  memory_space space(host_config(0, 10 * MiB));
  auto* pool = space.get_host_block_pool();
  REQUIRE(pool != nullptr);
  CHECK(pool->total_blocks() == 4);

  auto res = space.make_reservation(0);
  {
    auto blocks = pool->allocate(5 * 64 * 1024 + 1, *res);
    CHECK(blocks->size() == 6);
    CHECK(blocks->size_bytes() == 6 * 64 * 1024);
    CHECK(pool->total_blocks() == 8);
    CHECK(pool->free_blocks() == 2);
    CHECK(res->allocated_bytes() == 6 * 64 * 1024);
    CHECK(reinterpret_cast<std::uintptr_t>(blocks->at(0).data()) % 8 == 0);
  }
  CHECK(pool->free_blocks() == 8);
  CHECK(res->allocated_bytes() == 0);
}
