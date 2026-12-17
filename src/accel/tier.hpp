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

#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>

namespace sirius::accel {

/// Memory tiers, fastest first. DEVICE is accelerator-attached memory (PIM MRAM for UPMEM).
enum class tier : int32_t {
  DEVICE,
  HOST,
  DISK,
  SIZE  ///< Number of tiers
};

[[nodiscard]] constexpr std::string_view to_string(tier t) noexcept
{
  switch (t) {
    case tier::DEVICE: return "DEVICE";
    case tier::HOST: return "HOST";
    case tier::DISK: return "DISK";
    case tier::SIZE: break;
  }
  return "UNKNOWN";
}

/// Identifies a memory space: a tier plus the device id (DEVICE), NUMA node (HOST) or disk index
/// (DISK) within it.
struct memory_space_id {
  accel::tier tier;
  int32_t device_id;

  constexpr memory_space_id(accel::tier t, int32_t id) noexcept : tier(t), device_id(id) {}

  auto operator<=>(memory_space_id const&) const noexcept = default;
};

}  // namespace sirius::accel

template <>
struct std::hash<sirius::accel::memory_space_id> {
  std::size_t operator()(sirius::accel::memory_space_id const& id) const noexcept
  {
    return (static_cast<std::size_t>(static_cast<uint32_t>(id.tier)) << 32) ^
           static_cast<uint32_t>(id.device_id);
  }
};
