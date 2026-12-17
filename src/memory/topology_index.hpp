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

#include "accel/device_backend.hpp"
#include "accel/reservation_manager.hpp"

#include <algorithm>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sirius::memory {

/// Device <-> NUMA node lookups over the devices that have a DEVICE memory space.
///
/// A device's NUMA node is used only when a HOST space exists on that node; otherwise, and for
/// devices the topology does not know, it is -1.
class topology_index {
 public:
  topology_index(accel::device_topology topology, accel::reservation_manager const& manager)
    : _topology(std::move(topology))
  {
    std::vector<int> host_nodes;
    for (auto const* space : manager.get_memory_spaces_for_tier(accel::tier::HOST)) {
      host_nodes.push_back(space->get_device_id());
    }
    for (auto const* space : manager.get_memory_spaces_for_tier(accel::tier::DEVICE)) {
      auto const device = space->get_device_id();
      int numa_node     = -1;
      for (auto const& info : _topology.devices) {
        if (info.id == device &&
            std::find(host_nodes.begin(), host_nodes.end(), info.numa_node) != host_nodes.end()) {
          numa_node = info.numa_node;
        }
      }
      _device_ids.push_back(device);
      _device_to_numa[device] = numa_node;
      _numa_to_devices[numa_node].push_back(device);
    }
  }

  [[nodiscard]] accel::device_topology const& get_topology() const noexcept { return _topology; }

  /// -1 when @p device is not indexed or its node has no HOST space.
  [[nodiscard]] int numa_node_of(int device) const
  {
    auto it = _device_to_numa.find(device);
    return it == _device_to_numa.end() ? -1 : it->second;
  }

  /// Devices on @p numa, in index order; valid for the index's lifetime.
  [[nodiscard]] std::span<int const> devices_of(int numa) const
  {
    auto it = _numa_to_devices.find(numa);
    return it == _numa_to_devices.end() ? std::span<int const>{} : std::span<int const>{it->second};
  }

  [[nodiscard]] std::span<int const> device_ids() const noexcept { return _device_ids; }

 private:
  accel::device_topology _topology;
  std::unordered_map<int, int> _device_to_numa;
  std::unordered_map<int, std::vector<int>> _numa_to_devices;
  std::vector<int> _device_ids;
};

}  // namespace sirius::memory
