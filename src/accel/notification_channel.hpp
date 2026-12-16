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

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

namespace sirius::accel {

/// Wakes callers blocked on a memory space when a reservation is released.
///
/// Every live reservation holds an event_notifier; a waiter returns NOTIFIED after any release,
/// IDLE once no reservation remains whose release could free memory, and SHUTDOWN after
/// shutdown().
struct notification_channel : std::enable_shared_from_this<notification_channel> {
  class event_notifier {
   public:
    explicit event_notifier(notification_channel& channel);
    ~event_notifier();
    event_notifier(event_notifier const&)            = delete;
    event_notifier& operator=(event_notifier const&) = delete;

    void post();

   private:
    std::shared_ptr<notification_channel> _channel;
  };

  enum class wait_status { IDLE, NOTIFIED, SHUTDOWN };

  class scoped_waiter {
   public:
    explicit scoped_waiter(notification_channel& channel);
    scoped_waiter(scoped_waiter const&)            = delete;
    scoped_waiter& operator=(scoped_waiter const&) = delete;

    wait_status wait();

   private:
    std::shared_ptr<notification_channel> _channel;
    std::uint64_t _seen_notifications;
  };

  ~notification_channel();

  std::unique_ptr<event_notifier> get_notifier();

  /// Every current and future wait() returns SHUTDOWN.
  void shutdown();

 private:
  void notify();
  void acquire_notifier();
  void release_notifier();

  std::mutex _mutex;
  std::condition_variable _cv;
  std::uint64_t _n_notifications{0};
  std::size_t _n_active_notifiers{0};
  bool _is_running{true};
};

using event_notifier = notification_channel::event_notifier;

}  // namespace sirius::accel
