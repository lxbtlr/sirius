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

#include "accel/representation_converter.hpp"

#include <mutex>
#include <stdexcept>
#include <string>

namespace sirius::accel {

void representation_converter_registry::register_converter_impl(
  converter_key const& key, representation_converter_fn converter)
{
  std::unique_lock lock(_mutex);
  _converters.insert_or_assign(key, std::move(converter));
}

bool representation_converter_registry::unregister_converter_impl(converter_key const& key)
{
  std::unique_lock lock(_mutex);
  return _converters.erase(key) > 0;
}

bool representation_converter_registry::has_converter_impl(converter_key const& key) const
{
  std::shared_lock lock(_mutex);
  return _converters.contains(key);
}

std::unique_ptr<idata_representation> representation_converter_registry::convert(
  idata_representation const& source,
  std::type_index target_type,
  memory_space const* target_memory_space,
  memory_reservation* reservation) const
{
  converter_key const key{std::type_index(typeid(source)), target_type};
  representation_converter_fn converter;
  {
    std::shared_lock lock(_mutex);
    auto it = _converters.find(key);
    if (it == _converters.end()) {
      throw std::runtime_error(std::string("No converter registered from ") +
                               key.source_type.name() + " to " + key.target_type.name());
    }
    converter = it->second;
  }
  return converter(source, target_memory_space, reservation);
}

void representation_converter_registry::clear()
{
  std::unique_lock lock(_mutex);
  _converters.clear();
}

}  // namespace sirius::accel
