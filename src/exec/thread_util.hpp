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

#include "log/logging.hpp"

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <exception>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

/// Best-effort wrappers for a thread's name, CPU affinity, scheduling policy and niceness. The
/// setters return false on failure instead of throwing.
namespace sirius::exec::thread_util {

/// Linux caps thread names at 15 characters; longer names are truncated.
inline constexpr std::size_t max_thread_name_len = 15;

[[nodiscard]] bool set_thread_name(pthread_t handle, std::string_view name) noexcept;
[[nodiscard]] bool set_thread_name(std::thread& t, std::string_view name) noexcept;
[[nodiscard]] bool set_thread_name(std::jthread& t, std::string_view name) noexcept;
[[nodiscard]] bool set_current_thread_name(std::string_view name) noexcept;
/// Empty on failure.
[[nodiscard]] std::string get_thread_name(pthread_t handle) noexcept;
[[nodiscard]] std::string get_current_thread_name() noexcept;

/// An empty list is a no-op, not "any CPU". Ids outside CPU_SETSIZE are skipped.
[[nodiscard]] bool set_thread_affinity(pthread_t handle, std::span<int const> cpu_ids) noexcept;
[[nodiscard]] bool set_thread_affinity(std::thread& t, std::span<int const> cpu_ids) noexcept;
[[nodiscard]] bool set_thread_affinity(std::jthread& t, std::span<int const> cpu_ids) noexcept;
[[nodiscard]] bool set_current_thread_affinity(std::span<int const> cpu_ids) noexcept;
/// Empty on failure.
[[nodiscard]] std::vector<int> get_thread_affinity(pthread_t handle) noexcept;
[[nodiscard]] std::vector<int> get_current_thread_affinity() noexcept;

/// Pin the calling thread to those of @p cpu_ids its current affinity already allows, so a
/// narrower inherited binding (taskset, numactl) is kept. Leaves the thread as it is when none
/// are allowed; returns false only when setting the affinity fails.
[[nodiscard]] bool narrow_current_thread_affinity(std::span<int const> cpu_ids) noexcept;

/// Applies an exact CPU mask to the calling thread and restores the original on destruction.
/// Construction throws if the mask cannot be applied; empty is a no-op. Must be destroyed on its
/// constructing thread.
class scoped_thread_affinity {
 public:
  explicit scoped_thread_affinity(std::span<int const> cpus);
  ~scoped_thread_affinity();
  scoped_thread_affinity(scoped_thread_affinity const&)            = delete;
  scoped_thread_affinity& operator=(scoped_thread_affinity const&) = delete;

 private:
  cpu_set_t _saved{};
  bool _restore = false;
};

/// SCHED_OTHER, SCHED_BATCH, SCHED_IDLE, SCHED_FIFO and SCHED_RR. The real-time policies take a
/// priority in [1, 99] and need CAP_SYS_NICE; the others take priority 0.
enum class scheduling_policy : std::uint8_t { other, batch, idle, fifo, round_robin };

[[nodiscard]] bool set_thread_scheduling(pthread_t handle,
                                         scheduling_policy policy,
                                         int priority) noexcept;
[[nodiscard]] bool set_thread_scheduling(std::thread& t,
                                         scheduling_policy policy,
                                         int priority) noexcept;
[[nodiscard]] bool set_thread_scheduling(std::jthread& t,
                                         scheduling_policy policy,
                                         int priority) noexcept;
[[nodiscard]] bool set_current_thread_scheduling(scheduling_policy policy, int priority) noexcept;

struct scheduling_info {
  scheduling_policy policy{scheduling_policy::other};
  int priority{0};
};

[[nodiscard]] std::optional<scheduling_info> get_thread_scheduling(pthread_t handle) noexcept;
[[nodiscard]] std::optional<scheduling_info> get_current_thread_scheduling() noexcept;

/// Nice value in [-20, 19] of the calling thread. Only the current thread is supported because
/// setpriority() addresses threads by kernel TID, which a pthread_t does not expose.
[[nodiscard]] bool set_current_thread_niceness(int nice_value) noexcept;
[[nodiscard]] std::optional<int> get_current_thread_niceness() noexcept;

/// The kernel TID of the calling thread.
[[nodiscard]] std::uint64_t current_thread_id() noexcept;

}  // namespace sirius::exec::thread_util

namespace sirius::exec {

/// Lazy startup uses the saved boundary, even from a caller pinned to one CPU.
/// The kernel may narrow it after a deployment cpuset change.
class scoped_startup_affinity {
 public:
  explicit scoped_startup_affinity(std::span<int const> cpus)
    : restore_(cpus.empty() ? std::vector<int>{} : read_affinity())
  {
    if (cpus.empty()) return;
    for (int cpu : cpus)
      if (cpu < 0 || cpu >= CPU_SETSIZE)
        throw std::invalid_argument("startup CPU id is outside CPU_SETSIZE");
    if (!thread_util::set_current_thread_affinity(cpus))
      throw std::runtime_error("startup CPU boundary has no kernel-granted subset");
    effective_ = read_affinity();
    for (int cpu : effective_)
      if (std::find(cpus.begin(), cpus.end(), cpu) == cpus.end())
        throw std::runtime_error("startup affinity escaped its saved boundary");
    if (std::any_of(cpus.begin(), cpus.end(), [&](int cpu) {
          return std::find(effective_.begin(), effective_.end(), cpu) == effective_.end();
        })) {
      log::log_noexcept([&] {
        std::string granted;
        for (int cpu : effective_) {
          if (!granted.empty()) granted += ',';
          granted += std::to_string(cpu);
        }
        SIRIUS_LOG_WARN("startup CPU boundary narrowed by kernel; granted CPUs {}", granted);
      });
    }
  }
  std::vector<int> const& effective_cpus() const noexcept { return effective_; }

 private:
  static std::vector<int> read_affinity()
  {
    auto cpus = thread_util::get_current_thread_affinity();
    if (cpus.empty()) throw std::runtime_error("cannot read nonempty startup CPU affinity");
    return cpus;
  }
  // Construct first: also restores the caller if applying or reporting the mask throws.
  thread_util::scoped_thread_affinity restore_;
  std::vector<int> effective_;
};

/// Run @p work to completion on a new thread whose affinity is @p cpus, then rethrow what it
/// threw.  Threads @p work starts inherit @p cpus; the caller's own mask is untouched.  Lets a
/// thread restricted to a subset of CPUs build something that must plan from a wider mask.
/// Accepts a nonempty kernel-granted subset of the saved mask; rejects an empty subset.
template <typename F>
void run_with_affinity(std::span<int const> cpus, F&& work)
{
  std::exception_ptr error;
  std::thread runner([&] {
    try {
      scoped_startup_affinity affinity(cpus);
      work();
    } catch (...) {
      error = std::current_exception();
    }
  });
  runner.join();
  if (error) { std::rethrow_exception(error); }
}

/// The CPUs the process may run on: the affinity of its main thread, which is what taskset,
/// numactl and a container's cpuset set. Empty when it cannot be read.
[[nodiscard]] inline std::vector<int> process_affinity() noexcept
{
  cpu_set_t mask{};
  if (::sched_getaffinity(::getpid(), sizeof(mask), &mask) != 0) { return {}; }
  std::vector<int> ids;
  try {
    for (int i = 0; i < CPU_SETSIZE; ++i) {
      if (CPU_ISSET(static_cast<std::size_t>(i), &mask)) { ids.push_back(i); }
    }
  } catch (...) {
    return {};
  }
  return ids;
}

/// Runs the calling thread with the process's affinity for the guard's lifetime, then restores
/// its own. An embedder may call into Sirius from a thread it pinned to one core (DuckDB pins
/// its workers on hosts with more than 64 cores); everything planned from, or started on, such
/// a thread would otherwise inherit that single core.
class scoped_process_affinity {
 public:
  scoped_process_affinity() : _saved(thread_util::get_current_thread_affinity())
  {
    auto const wide = process_affinity();
    if (_saved.empty() || wide.empty() || wide == _saved ||
        !thread_util::set_current_thread_affinity(wide)) {
      _saved.clear();
    }
  }
  ~scoped_process_affinity()
  {
    if (!_saved.empty()) { std::ignore = thread_util::set_current_thread_affinity(_saved); }
  }
  scoped_process_affinity(scoped_process_affinity const&)            = delete;
  scoped_process_affinity& operator=(scoped_process_affinity const&) = delete;

 private:
  std::vector<int> _saved;
};

}  // namespace sirius::exec
