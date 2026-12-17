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

#include "accel/device_backend.hpp"
#include "catch.hpp"

#include <filesystem>
#include <fstream>

using namespace sirius::accel;

TEST_CASE("none_backend reports no devices", "[accel][device_backend]")
{
  auto backend = make_device_backend("none");
  REQUIRE(backend);
  CHECK(backend->name() == "none");
  CHECK(backend->device_count() == 0);
  CHECK(backend->devices().empty());
  CHECK_THROWS_AS(backend->numa_node_of(0), std::out_of_range);
  CHECK(make_device_backend(default_device_backend_name)->name() == "none");
}

TEST_CASE("make_device_backend refuses unbuilt and unknown backends", "[accel][device_backend]")
{
  CHECK_THROWS_AS(make_device_backend("emulated"), std::invalid_argument);
  CHECK_THROWS_AS(make_device_backend("upmem"), std::invalid_argument);
  CHECK_THROWS_AS(make_device_backend("cuda"), std::invalid_argument);
}

TEST_CASE("parse_cpu_list reads kernel CPU lists", "[accel][device_backend]")
{
  CHECK(parse_cpu_list("0-3,8,10-11\n") == std::vector<int>{0, 1, 2, 3, 8, 10, 11});
  CHECK(parse_cpu_list("5") == std::vector<int>{5});
  CHECK(parse_cpu_list("").empty());
  CHECK_THROWS_AS(parse_cpu_list("3-1"), std::invalid_argument);
  CHECK_THROWS_AS(parse_cpu_list("a"), std::invalid_argument);
}

TEST_CASE("device_topology reads NUMA nodes from sysfs", "[accel][device_backend]")
{
  none_backend backend;
  auto const root = std::filesystem::temp_directory_path() / "sirius-accel-test-numa";
  std::filesystem::remove_all(root);
  for (int node : {1, 0}) {
    auto const dir = root / ("node" + std::to_string(node));
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "cpulist") << (node == 0 ? "0-1\n" : "2-3\n");
    std::ofstream(dir / "meminfo") << "Node " << node << " MemTotal:       1024 kB\n";
  }
  std::filesystem::create_directories(root / "power");

  auto const topology = device_topology::discover(backend, root);
  REQUIRE(topology.numa_nodes.size() == 2);
  CHECK(topology.numa_nodes[0].id == 0);
  CHECK(topology.numa_nodes[0].cpus == std::vector<int>{0, 1});
  CHECK(topology.numa_nodes[1].cpus == std::vector<int>{2, 3});
  CHECK(topology.numa_nodes[1].memory_bytes == 1024 * 1024);
  CHECK(topology.devices.empty());
  std::filesystem::remove_all(root);

  auto const fallback = device_topology::discover(backend, root);
  REQUIRE(fallback.numa_nodes.size() == 1);
  CHECK_FALSE(fallback.numa_nodes[0].cpus.empty());
  CHECK(fallback.numa_nodes[0].memory_bytes > 0);
}
