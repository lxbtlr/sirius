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

#include "accel/accel_memory_config.hpp"
#include "accel/memory_reservation.hpp"
#include "accel/memory_space.hpp"
#include "accel/tier.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace sirius::accel {

class reservation_manager;

/// Picks the memory spaces a reservation request may come from, in order of preference.
struct reservation_request_strategy {
  explicit reservation_request_strategy(bool strong_ordering) : _strong_ordering(strong_ordering)
  {
  }
  virtual ~reservation_request_strategy() = default;

  [[nodiscard]] virtual std::vector<memory_space*> get_candidates(
    reservation_manager& manager) const = 0;

  /// With strong ordering, the request blocks on each candidate in turn instead of first trying
  /// every candidate without blocking.
  [[nodiscard]] bool has_strong_ordering() const noexcept { return _strong_ordering; }

 private:
  bool _strong_ordering;
};

/// Any space in @p tier, trying @p device_id first when given.
struct any_memory_space_in_tier_with_preference : reservation_request_strategy {
  accel::tier tier;
  std::optional<std::size_t> preferred_device_id;

  explicit any_memory_space_in_tier_with_preference(
    accel::tier t, std::optional<std::size_t> device_id = std::nullopt)
    : reservation_request_strategy(true), tier(t), preferred_device_id(device_id)
  {
  }
  [[nodiscard]] std::vector<memory_space*> get_candidates(
    reservation_manager& manager) const override;
};

struct any_memory_space_in_tier : reservation_request_strategy {
  accel::tier tier;

  explicit any_memory_space_in_tier(accel::tier t) : reservation_request_strategy(false), tier(t) {}
  [[nodiscard]] std::vector<memory_space*> get_candidates(
    reservation_manager& manager) const override;
};

/// Spaces of several tiers, in the given order.
struct any_memory_space_in_tiers : reservation_request_strategy {
  std::vector<accel::tier> tiers;

  explicit any_memory_space_in_tiers(std::vector<accel::tier> t)
    : reservation_request_strategy(false), tiers(std::move(t))
  {
  }
  [[nodiscard]] std::vector<memory_space*> get_candidates(
    reservation_manager& manager) const override;
};

struct specific_memory_space : reservation_request_strategy {
  memory_space_id target_id;

  specific_memory_space(accel::tier t, int32_t device_id)
    : reservation_request_strategy(true), target_id(t, device_id)
  {
  }
  [[nodiscard]] std::vector<memory_space*> get_candidates(
    reservation_manager& manager) const override;
};

/// Central owner of the memory spaces; satisfies reservation requests across them.
class reservation_manager {
 public:
  /// @throws std::invalid_argument if @p configs is empty or holds a std::monostate
  explicit reservation_manager(std::vector<memory_space_config> configs);

  reservation_manager(reservation_manager const&)            = delete;
  reservation_manager& operator=(reservation_manager const&) = delete;
  reservation_manager(reservation_manager&&)                 = delete;
  reservation_manager& operator=(reservation_manager&&)      = delete;
  virtual ~reservation_manager();

  /// Reserve @p size bytes in a space @p request selects. Without strong ordering every
  /// candidate is first tried without blocking; then the request blocks on each candidate in
  /// turn, moving on only when one shuts down.
  /// @return The reservation, or nullptr if there is no candidate or every candidate shut down
  std::unique_ptr<memory_reservation> request_reservation(
    reservation_request_strategy const& request, std::size_t size);

  [[nodiscard]] memory_space const* get_memory_space(accel::tier tier, int32_t device_id) const;
  [[nodiscard]] memory_space* get_memory_space(accel::tier tier, int32_t device_id);
  [[nodiscard]] std::span<memory_space* const> get_memory_spaces_for_tier(accel::tier tier) const;
  [[nodiscard]] std::span<memory_space* const> get_all_memory_spaces() const noexcept;

  [[nodiscard]] std::size_t get_available_memory_for_tier(accel::tier tier) const;
  [[nodiscard]] std::size_t get_total_reserved_memory_for_tier(accel::tier tier) const;
  [[nodiscard]] std::size_t get_active_reservation_count_for_tier(accel::tier tier) const;
  [[nodiscard]] std::size_t get_total_available_memory() const;
  [[nodiscard]] std::size_t get_total_reserved_memory() const;
  [[nodiscard]] std::size_t get_active_reservation_count() const;

  /// Wake every caller blocked in request_reservation.
  void shutdown();

 private:
  std::vector<std::unique_ptr<memory_space>> _memory_spaces;
  std::vector<memory_space*> _all;
  std::unordered_map<memory_space_id, memory_space*> _by_id;
  std::unordered_map<accel::tier, std::vector<memory_space*>> _by_tier;
};

}  // namespace sirius::accel
