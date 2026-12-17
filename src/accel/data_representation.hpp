/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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

#include "accel/memory_space.hpp"
#include "accel/tier.hpp"

#include <concepts>
#include <cstddef>
#include <memory>

namespace sirius::accel {

/// Data stored in one memory space, in a layout chosen for its tier. The representation
/// converter registry moves data between layouts.
class idata_representation {
 public:
  explicit idata_representation(memory_space& space) : _memory_space(space) {}
  virtual ~idata_representation() = default;

  [[nodiscard]] accel::tier get_current_tier() const noexcept { return _memory_space.get_tier(); }
  [[nodiscard]] int get_device_id() const noexcept { return _memory_space.get_device_id(); }
  [[nodiscard]] memory_space& get_memory_space() const noexcept { return _memory_space; }

  /// Bytes used to store the data.
  [[nodiscard]] virtual std::size_t get_size_in_bytes() const = 0;
  /// Bytes of the data uncompressed; equal to get_size_in_bytes() for uncompressed layouts.
  [[nodiscard]] virtual std::size_t get_uncompressed_data_size_in_bytes() const = 0;
  /// A deep copy in the same memory space.
  [[nodiscard]] virtual std::unique_ptr<idata_representation> clone() const = 0;

  /// @throws std::bad_cast if this is not a @p TargetType
  template <class TargetType>
    requires std::derived_from<TargetType, idata_representation>
  TargetType& cast()
  {
    return dynamic_cast<TargetType&>(*this);
  }

  template <class TargetType>
    requires std::derived_from<TargetType, idata_representation>
  TargetType const& cast() const
  {
    return dynamic_cast<TargetType const&>(*this);
  }

 private:
  memory_space& _memory_space;
};

}  // namespace sirius::accel
