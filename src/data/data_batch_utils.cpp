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

#include "data/data_batch_utils.hpp"

namespace sirius {

batch_rows_and_bytes get_batch_rows_and_bytes(sirius::accel::data_batch const& batch)
{
  auto const read_only = batch.to_read_only();
  auto const* data     = read_only.get_data();
  if (data == nullptr) { return {}; }
  return {.rows  = representation_num_rows(*data),
          .bytes = data->get_uncompressed_data_size_in_bytes()};
}

}  // namespace sirius
