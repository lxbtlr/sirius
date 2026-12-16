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

#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace sirius::accel {

int device_backend::numa_node_of(int device_id) const
{
  for (auto const& device : devices()) {
    if (device.id == device_id) { return device.numa_node; }
  }
  throw std::out_of_range("unknown device " + std::to_string(device_id) + " in backend " +
                          std::string(name()));
}

std::unique_ptr<device_backend> make_device_backend(std::string_view name)
{
  if (name == "none") { return std::make_unique<none_backend>(); }
  if (name == "emulated" || name == "upmem") {
    throw std::invalid_argument("device backend '" + std::string(name) +
                                "' is not available in this build of Sirius");
  }
  throw std::invalid_argument("unknown device backend '" + std::string(name) +
                              "'; expected one of: none");
}

std::vector<int> parse_cpu_list(std::string_view list)
{
  auto parse_int = [&](std::string_view text) {
    int value        = 0;
    auto const* last = text.data() + text.size();
    auto [ptr, ec]   = std::from_chars(text.data(), last, value);
    if (ec != std::errc{} || ptr != last || value < 0) {
      throw std::invalid_argument("malformed CPU list: " + std::string(list));
    }
    return value;
  };
  while (!list.empty() && (list.back() == '\n' || list.back() == ' ')) {
    list.remove_suffix(1);
  }
  std::vector<int> cpus;
  while (!list.empty()) {
    auto const comma = list.find(',');
    auto const item  = list.substr(0, comma);
    auto const dash  = item.find('-');
    if (dash == std::string_view::npos) {
      cpus.push_back(parse_int(item));
    } else {
      auto const first = parse_int(item.substr(0, dash));
      auto const last  = parse_int(item.substr(dash + 1));
      if (last < first) { throw std::invalid_argument("malformed CPU list: " + std::string(list)); }
      for (int cpu = first; cpu <= last; ++cpu) {
        cpus.push_back(cpu);
      }
    }
    list = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1);
  }
  return cpus;
}

namespace {

/// MemTotal from a node's meminfo ("Node 0 MemTotal:  65536 kB"), in bytes; 0 if absent.
std::size_t node_mem_total(std::filesystem::path const& meminfo)
{
  std::ifstream in(meminfo);
  std::string line;
  while (std::getline(in, line)) {
    auto const key = line.find("MemTotal:");
    if (key == std::string::npos) { continue; }
    std::istringstream rest(line.substr(key + 9));
    std::size_t kib = 0;
    rest >> kib;
    return kib * 1024;
  }
  return 0;
}

numa_node_info whole_host()
{
  numa_node_info node{.id = 0, .cpus = {}, .memory_bytes = 0};
  auto const n_cpus = ::sysconf(_SC_NPROCESSORS_ONLN);
  for (long cpu = 0; cpu < n_cpus; ++cpu) {
    node.cpus.push_back(static_cast<int>(cpu));
  }
  auto const pages = ::sysconf(_SC_PHYS_PAGES);
  auto const page  = ::sysconf(_SC_PAGESIZE);
  if (pages > 0 && page > 0) {
    node.memory_bytes = static_cast<std::size_t>(pages) * static_cast<std::size_t>(page);
  }
  return node;
}

}  // namespace

device_topology device_topology::discover(device_backend const& backend,
                                          std::filesystem::path const& sysfs_node_dir)
{
  device_topology topology;
  auto const backend_devices = backend.devices();
  topology.devices.assign(backend_devices.begin(), backend_devices.end());

  std::error_code ec;
  for (auto const& entry : std::filesystem::directory_iterator(sysfs_node_dir, ec)) {
    auto const name = entry.path().filename().string();
    if (!name.starts_with("node") || name.size() == 4 ||
        !std::all_of(name.begin() + 4, name.end(), [](char c) { return c >= '0' && c <= '9'; })) {
      continue;
    }
    numa_node_info node{.id = std::stoi(name.substr(4)), .cpus = {}, .memory_bytes = 0};
    std::ifstream cpulist(entry.path() / "cpulist");
    std::string list;
    std::getline(cpulist, list);
    try {
      node.cpus = parse_cpu_list(list);
    } catch (std::invalid_argument const&) {
      continue;
    }
    node.memory_bytes = node_mem_total(entry.path() / "meminfo");
    topology.numa_nodes.push_back(std::move(node));
  }
  if (topology.numa_nodes.empty()) { topology.numa_nodes.push_back(whole_host()); }
  std::sort(topology.numa_nodes.begin(),
            topology.numa_nodes.end(),
            [](auto const& a, auto const& b) { return a.id < b.id; });
  return topology;
}

}  // namespace sirius::accel
