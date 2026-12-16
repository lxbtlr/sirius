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

#include "accel/reservation_manager.hpp"

#include "util/overloaded.hpp"

#include <algorithm>
#include <stdexcept>
#include <variant>

namespace sirius::accel {

std::vector<memory_space*> any_memory_space_in_tier_with_preference::get_candidates(
  reservation_manager& manager) const
{
  auto spaces = manager.get_memory_spaces_for_tier(tier);
  std::vector<memory_space*> candidates{spaces.begin(), spaces.end()};
  if (preferred_device_id.has_value()) {
    auto const preferred = static_cast<int>(*preferred_device_id);
    std::stable_partition(candidates.begin(), candidates.end(), [preferred](auto const* space) {
      return space->get_device_id() == preferred;
    });
  }
  return candidates;
}

std::vector<memory_space*> any_memory_space_in_tier::get_candidates(
  reservation_manager& manager) const
{
  auto spaces = manager.get_memory_spaces_for_tier(tier);
  return {spaces.begin(), spaces.end()};
}

std::vector<memory_space*> any_memory_space_in_tiers::get_candidates(
  reservation_manager& manager) const
{
  std::vector<memory_space*> candidates;
  for (auto t : tiers) {
    auto spaces = manager.get_memory_spaces_for_tier(t);
    candidates.insert(candidates.end(), spaces.begin(), spaces.end());
  }
  return candidates;
}

std::vector<memory_space*> specific_memory_space::get_candidates(
  reservation_manager& manager) const
{
  if (auto* space = manager.get_memory_space(target_id.tier, target_id.device_id)) {
    return {space};
  }
  return {};
}

reservation_manager::reservation_manager(std::vector<memory_space_config> configs)
{
  if (configs.empty()) {
    throw std::invalid_argument("At least one memory_space configuration must be provided");
  }
  for (auto const& config : configs) {
    std::visit(util::overloaded{[](std::monostate const&) {
                                  throw std::invalid_argument(
                                    "Unknown memory_space configuration type");
                                },
                                [&](auto const& specific) {
                                  _memory_spaces.push_back(
                                    std::make_unique<memory_space>(specific));
                                }},
               config);
  }
  for (auto const& space : _memory_spaces) {
    if (!_by_id.emplace(space->get_id(), space.get()).second) {
      throw std::invalid_argument("Duplicate memory space " + space->to_string());
    }
    _all.push_back(space.get());
    _by_tier[space->get_tier()].push_back(space.get());
  }
}

reservation_manager::~reservation_manager() { shutdown(); }

std::unique_ptr<memory_reservation> reservation_manager::request_reservation(
  reservation_request_strategy const& request, std::size_t size)
{
  auto const candidates = request.get_candidates(*this);
  if (!request.has_strong_ordering()) {
    for (auto* space : candidates) {
      if (auto res = space->make_reservation_or_null(size)) { return res; }
    }
  }
  for (auto* space : candidates) {
    if (auto res = space->make_reservation(size)) { return res; }
  }
  return nullptr;
}

memory_space const* reservation_manager::get_memory_space(accel::tier tier,
                                                          int32_t device_id) const
{
  auto it = _by_id.find(memory_space_id{tier, device_id});
  return it == _by_id.end() ? nullptr : it->second;
}

memory_space* reservation_manager::get_memory_space(accel::tier tier, int32_t device_id)
{
  auto it = _by_id.find(memory_space_id{tier, device_id});
  return it == _by_id.end() ? nullptr : it->second;
}

std::span<memory_space* const> reservation_manager::get_memory_spaces_for_tier(
  accel::tier tier) const
{
  auto it = _by_tier.find(tier);
  if (it == _by_tier.end()) { return {}; }
  return it->second;
}

std::span<memory_space* const> reservation_manager::get_all_memory_spaces() const noexcept
{
  return _all;
}

std::size_t reservation_manager::get_available_memory_for_tier(accel::tier tier) const
{
  std::size_t total = 0;
  for (auto const* space : get_memory_spaces_for_tier(tier)) {
    total += space->get_available_memory();
  }
  return total;
}

std::size_t reservation_manager::get_total_reserved_memory_for_tier(accel::tier tier) const
{
  std::size_t total = 0;
  for (auto const* space : get_memory_spaces_for_tier(tier)) {
    total += space->get_total_reserved_memory();
  }
  return total;
}

std::size_t reservation_manager::get_active_reservation_count_for_tier(accel::tier tier) const
{
  std::size_t total = 0;
  for (auto const* space : get_memory_spaces_for_tier(tier)) {
    total += space->get_active_reservation_count();
  }
  return total;
}

std::size_t reservation_manager::get_total_available_memory() const
{
  std::size_t total = 0;
  for (auto const* space : _all) {
    total += space->get_available_memory();
  }
  return total;
}

std::size_t reservation_manager::get_total_reserved_memory() const
{
  std::size_t total = 0;
  for (auto const* space : _all) {
    total += space->get_total_reserved_memory();
  }
  return total;
}

std::size_t reservation_manager::get_active_reservation_count() const
{
  std::size_t total = 0;
  for (auto const* space : _all) {
    total += space->get_active_reservation_count();
  }
  return total;
}

void reservation_manager::shutdown()
{
  for (auto* space : _all) {
    space->shutdown();
  }
}

}  // namespace sirius::accel
