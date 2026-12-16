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

#include "accel/data_representation.hpp"
#include "accel/memory_reservation.hpp"
#include "accel/memory_space.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <shared_mutex>
#include <type_traits>
#include <typeindex>
#include <unordered_map>

namespace sirius::accel {

/// Converts @p source into another representation in @p target_memory_space. When
/// @p reservation is not null the new data is charged to it.
using representation_converter_fn = std::function<std::unique_ptr<idata_representation>(
  idata_representation const& source,
  memory_space const* target_memory_space,
  memory_reservation* reservation)>;

struct converter_key {
  std::type_index source_type;
  std::type_index target_type;

  bool operator==(converter_key const&) const = default;
};

struct converter_key_hash {
  std::size_t operator()(converter_key const& key) const noexcept
  {
    return std::hash<std::type_index>{}(key.source_type) ^
           (std::hash<std::type_index>{}(key.target_type) << 1);
  }
};

/// Thread-safe registry of converters keyed by (source type, target type).
class representation_converter_registry {
 public:
  representation_converter_registry() = default;
  representation_converter_registry(representation_converter_registry const&) = delete;
  representation_converter_registry& operator=(representation_converter_registry const&) = delete;

  /// Registers or replaces the converter for this pair of types.
  template <typename SourceType, typename TargetType>
  void register_converter(representation_converter_fn converter)
  {
    static_assert(std::is_base_of_v<idata_representation, SourceType>);
    static_assert(std::is_base_of_v<idata_representation, TargetType>);
    register_converter_impl(key<SourceType, TargetType>(), std::move(converter));
  }

  template <typename SourceType, typename TargetType>
  bool unregister_converter()
  {
    return unregister_converter_impl(key<SourceType, TargetType>());
  }

  template <typename SourceType, typename TargetType>
  [[nodiscard]] bool has_converter() const
  {
    return has_converter_impl(key<SourceType, TargetType>());
  }

  template <typename TargetType>
  [[nodiscard]] bool has_converter_for(idata_representation const& source) const
  {
    return has_converter_impl({std::type_index(typeid(source)), typeid(TargetType)});
  }

  /// @throws std::runtime_error if no converter is registered for the pair
  template <typename TargetType>
  std::unique_ptr<TargetType> convert(idata_representation const& source,
                                      memory_space const* target_memory_space) const
  {
    return downcast<TargetType>(
      convert(source, typeid(TargetType), target_memory_space, nullptr));
  }

  /// Converts into the reservation's memory space, charging the new data to it.
  template <typename TargetType>
  std::unique_ptr<TargetType> convert(idata_representation const& source,
                                      memory_reservation& reservation) const
  {
    return downcast<TargetType>(
      convert(source, typeid(TargetType), &reservation.get_memory_space(), &reservation));
  }

  std::unique_ptr<idata_representation> convert(idata_representation const& source,
                                                std::type_index target_type,
                                                memory_space const* target_memory_space,
                                                memory_reservation* reservation = nullptr) const;

  void clear();

 private:
  template <typename SourceType, typename TargetType>
  static converter_key key()
  {
    return {std::type_index(typeid(SourceType)), std::type_index(typeid(TargetType))};
  }

  template <typename TargetType>
  static std::unique_ptr<TargetType> downcast(std::unique_ptr<idata_representation> result)
  {
    return std::unique_ptr<TargetType>(static_cast<TargetType*>(result.release()));
  }

  void register_converter_impl(converter_key const& key, representation_converter_fn converter);
  bool unregister_converter_impl(converter_key const& key);
  bool has_converter_impl(converter_key const& key) const;

  mutable std::shared_mutex _mutex;
  std::unordered_map<converter_key, representation_converter_fn, converter_key_hash> _converters;
};

}  // namespace sirius::accel
