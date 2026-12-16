/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "exec/invocable.hpp"

#include <functional>
#include <memory>
#include <stop_token>
#include <utility>

namespace sirius::exec {

// Opaque RAII handle owning a completion subscription: a type-erased
// std::stop_callback bound to a completion_controller's stop_token. Destroying
// the token deregisters the callback. A callback registered after completion
// fires immediately on the registering thread.
class completion_token {
 public:
  completion_token() = default;

  template <typename Fn, typename... Args>
  completion_token(std::stop_token token, Fn&& fn, Args&&... args)
    : _cb(std::make_unique<impl_type>(
        std::move(token),
        [fn = std::forward<Fn>(fn), ... args = std::forward<Args>(args)]() mutable {
          std::invoke(fn, args...);
        }))
  {
  }

  completion_token(completion_token&&) noexcept            = default;
  completion_token& operator=(completion_token&&) noexcept = default;

  completion_token(const completion_token&)            = delete;
  completion_token& operator=(const completion_token&) = delete;

  [[nodiscard]] explicit operator bool() const noexcept { return _cb != nullptr; }

  [[nodiscard]] bool is_armed() const noexcept { return _cb != nullptr; }

 private:
  using impl_type = std::stop_callback<sirius::exec::invocable<void()>>;
  std::unique_ptr<impl_type> _cb;
};

// Unbounded slot tracking with one-shot completion. Hands out RAII `slot`s
// that track in-flight work; completion fires once the last slot is released
// and the producer has called close().
//
// Slots may be released from any thread. acquire() and close() must be called
// from a single producer thread.
class completion_controller {
 private:
  struct ctrl_impl {
    ~ctrl_impl() { _stop.request_stop(); }
    std::stop_source _stop;
  };

 public:
  // RAII handle representing one unit of in-flight work.  Holds a strong
  // reference to ctrl_impl, so an outstanding slot keeps completion pending.
  class slot {
   public:
    slot() = default;

    slot(slot&&) noexcept            = default;
    slot& operator=(slot&&) noexcept = default;

    slot(slot const&)            = delete;
    slot& operator=(slot const&) = delete;

    /// True if this slot holds a live reservation.
    explicit operator bool() const noexcept { return _impl != nullptr; }

   private:
    friend class completion_controller;
    explicit slot(std::shared_ptr<ctrl_impl> impl) noexcept : _impl(std::move(impl)) {}

    std::shared_ptr<ctrl_impl> _impl;
  };

  completion_controller() : _impl(std::make_shared<ctrl_impl>()), _token(_impl->_stop.get_token())
  {
  }

  completion_controller(completion_controller const&)            = delete;
  completion_controller& operator=(completion_controller const&) = delete;

  /// Hand out a slot, extending ctrl_impl's lifetime.  Never blocks.  After
  /// close(), no new work can be tracked, so this returns a disengaged slot.
  [[nodiscard]] slot acquire() { return slot{_impl}; }

  /// Signal that no more work will be issued by dropping the controller's own
  /// reference to ctrl_impl.  Completion fires now if no slots are
  /// outstanding, otherwise when the last one drains.  Idempotent.
  void close() noexcept { _impl.reset(); }

  /// Register @p fn (bound to @p args) to run exactly once when completion
  /// fires.  The returned handle owns the subscription: keep it alive for as
  /// long as the callback should stay armed; destroying it deregisters the
  /// callback.  If completion has already fired, the callback runs immediately
  /// on the calling thread before this returns.
  template <typename Fn, typename... Args>
  [[nodiscard]] completion_token on_completion(Fn&& fn, Args&&... args)
  {
    return completion_token(_token, std::forward<Fn>(fn), std::forward<Args>(args)...);
  }

  /// True once completion has been signalled.
  [[nodiscard]] bool completed() const noexcept { return _token.stop_requested(); }

 private:
  std::shared_ptr<ctrl_impl> _impl;
  std::stop_token _token;
};

}  // namespace sirius::exec
