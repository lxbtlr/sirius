/*
 * Copyright 2025, Sirius Contributors.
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

#include "sirius_config.hpp"

#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sirius {
namespace pipeline {

//! Context for plan-time pipeline construction.
//! Replaces the sirius_engine& dependency so that pipelines can be built
//! without an engine instance (e.g. at optimizer/bind time).
class pipeline_build_context {
 public:
  //! @param num_gpus Number of devices when constructing a context without an engine (primarily
  //!        unit tests). Carries no device ids, so partitions stay unpinned; converting a plan
  //!        with num_gpus > 1 through this constructor is rejected by
  //!        sirius_pipeline_converter::configure_partition_consumers, which cannot place
  //!        partitions without ids.
  //! @param operator_params Immutable per-query operator-policy snapshot. A null value installs a
  //!        fail-closed default snapshot.
  explicit pipeline_build_context(
    int num_gpus = 1, std::shared_ptr<const sirius::operator_params> operator_params = nullptr)
    : _num_gpus(num_gpus),
      _operator_params(operator_params ? std::move(operator_params)
                                       : std::make_shared<const sirius::operator_params>())
  {
  }

  //! Construct an engine-backed context from the configured device set. The device count is
  //! derived from the same ids used for execution routing.
  //!
  //! @param active_gpu_ids Device ids used for execution routing
  //! @param operator_params Immutable per-query operator-policy snapshot. A null value installs a
  //!        fail-closed default snapshot.
  pipeline_build_context(std::vector<int> active_gpu_ids,
                         std::shared_ptr<const sirius::operator_params> operator_params)
    : _active_gpu_ids(std::move(active_gpu_ids)),
      _operator_params(operator_params ? std::move(operator_params)
                                       : std::make_shared<const sirius::operator_params>())
  {
    if (_active_gpu_ids.empty()) {
      throw std::invalid_argument(
        "pipeline_build_context requires at least one configured device id");
    }
    _num_gpus = static_cast<int>(_active_gpu_ids.size());
  }

  [[nodiscard]] int num_gpus() const { return _num_gpus; }

  //! Sorted, deduped ids of the devices the query runs on. Handed to every partition consumer,
  //! whose partition placements must stay within it. Empty only when built through the
  //! engine-free constructor.
  [[nodiscard]] const std::vector<int>& active_gpu_ids() const { return _active_gpu_ids; }

  [[nodiscard]] const sirius::operator_params& get_operator_params() const noexcept
  {
    return *_operator_params;
  }

 private:
  int _num_gpus = 1;
  std::vector<int> _active_gpu_ids;
  std::shared_ptr<const sirius::operator_params> _operator_params;
};

}  // namespace pipeline
}  // namespace sirius
