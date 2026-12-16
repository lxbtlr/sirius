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

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace sirius::accel {

/// One device a backend exposes. For UPMEM a device is a rank of 64 DPUs.
struct device_info {
  int id;
  int numa_node;
  std::size_t memory_capacity;  ///< Bytes of DEVICE-tier memory
};

/// The accelerator devices Sirius may run pipelines on.
class device_backend {
 public:
  virtual ~device_backend() = default;

  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  [[nodiscard]] virtual std::span<device_info const> devices() const noexcept = 0;
  [[nodiscard]] std::size_t device_count() const noexcept { return devices().size(); }
  /// @throws std::out_of_range for an unknown device id
  [[nodiscard]] int numa_node_of(int device_id) const;
};

/// A backend with no devices: every statement Sirius intercepts replays on DuckDB.
class none_backend final : public device_backend {
 public:
  [[nodiscard]] std::string_view name() const noexcept override { return "none"; }
  [[nodiscard]] std::span<device_info const> devices() const noexcept override { return {}; }
};

/// The backend selected when the configuration does not name one.
inline constexpr std::string_view default_device_backend_name = "none";

/// @throws std::invalid_argument for a name that is unknown or not built into this Sirius
[[nodiscard]] std::unique_ptr<device_backend> make_device_backend(std::string_view name);

/// One NUMA node of the host.
struct numa_node_info {
  int id;
  std::vector<int> cpus;
  std::size_t memory_bytes;
};

/// The host's NUMA nodes and the backend's devices.
struct device_topology {
  std::vector<numa_node_info> numa_nodes;
  std::vector<device_info> devices;

  /// Read the NUMA nodes from @p sysfs_node_dir (normally /sys/devices/system/node). Without it,
  /// the host is one node 0 holding every online CPU and all physical memory.
  [[nodiscard]] static device_topology discover(
    device_backend const& backend,
    std::filesystem::path const& sysfs_node_dir = "/sys/devices/system/node");
};

/// Parse a kernel CPU list such as "0-3,8,10-11".
/// @throws std::invalid_argument on malformed input
[[nodiscard]] std::vector<int> parse_cpu_list(std::string_view list);

}  // namespace sirius::accel
