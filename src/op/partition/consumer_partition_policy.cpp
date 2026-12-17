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

#include "op/partition/consumer_partition_policy.hpp"

#include "op/partition/partition_exchange.hpp"
#include "op/sirius_physical_grouped_aggregate_merge.hpp"
#include "op/sirius_physical_partition.hpp"
#include "sirius/exception.hpp"

#include <algorithm>

namespace sirius::op {
namespace {

void install_placement(sirius_physical_partition_consumer_operator& consumer,
                       partition_strategy const& strategy)
{
  auto const& admitted = consumer.active_gpu_ids();
  for (auto device : strategy.placement.devices()) {
    if (std::find(admitted.begin(), admitted.end(), device) == admitted.end()) {
      throw sirius::internal_exception("partition policy placement names an unadmitted GPU {}",
                                       device);
    }
  }
  consumer.set_placement(std::make_shared<partition_placement const>(strategy.placement));
}

std::vector<partition_layout> hash_layouts(
  std::size_t count, sirius_physical_partition_consumer_operator const& consumer)
{
  return std::vector<partition_layout>(count, {partition_mode::hash, consumer.placement()});
}

}  // namespace

void bind_partition_input(sirius_physical_grouped_aggregate_merge& merge,
                          sirius_physical_partition& input)
{
  input.set_input_barrier(input.is_size_estimation_enabled() ? MemoryBarrierType::PARTIAL
                                                             : MemoryBarrierType::FULL);
  partition_exchange::bind({&input}, 0, false, [&merge](auto const& stats, bool) {
    auto strategy =
      merge.get_partition_strategy({stats[0].bytes, false, false, stats[0].bytes, stats[0].rows});
    install_placement(merge, strategy);
    return hash_layouts(1, merge);
  });
}

}  // namespace sirius::op
