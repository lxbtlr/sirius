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

#include "sirius_config.hpp"

#include "config/user_config.hpp"
#include "config/yaml.hpp"
#include "config/yaml_cpp.hpp"
#include "distribution_defaults.hpp"
#include "exec/config.hpp"
#include "exec/thread_defaults.hpp"
#include "exec/thread_util.hpp"
#include "log/logging.hpp"
#include "memory/size_arithmetic.hpp"

#include "accel/accel_memory_config.hpp"
#include "accel/device_backend.hpp"

#include <unistd.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace sirius {

namespace config {

uint64_t derived_default_batch_size() { return DEFAULT_BATCH_SIZE; }

}  // namespace config

bool const distributed_config::default_register_options = !distribution_defaults;

namespace {

struct batch_setting {
  const char* name;
  uint64_t operator_params::* member;
  uint64_t multiplier;
};

constexpr batch_setting batch_settings[] = {
  {"scan_task_batch_size", &operator_params::scan_task_batch_size, 1},
  {"hash_partition_bytes", &operator_params::hash_partition_bytes, 1},
  {"concat_batch_bytes", &operator_params::concat_batch_bytes, 1},
  {"cross_join_task_bytes", &operator_params::cross_join_task_bytes, 1},
  {"max_build_hash_table_bytes", &operator_params::max_build_hash_table_bytes, 8},
  {"max_build_probe_resident_bytes", &operator_params::max_build_probe_resident_bytes, 8}};

/// The operator option @p setting is configured by, found by key so the two cannot disagree.
template <class Options>
auto& batch_option(Options& op, const batch_setting& setting)
{
  std::array const options{&op.scan_task_batch_size,
                           &op.hash_partition_bytes,
                           &op.concat_batch_bytes,
                           &op.cross_join_task_bytes,
                           &op.max_build_hash_table_bytes,
                           &op.max_build_probe_resident_bytes};
  static_assert(std::tuple_size_v<decltype(options)> == std::size(batch_settings));
  for (auto* option : options) {
    if (option->key() == setting.name) { return *option; }
  }
  throw std::logic_error(std::string("no operator option for batch setting ") + setting.name);
}

}  // namespace

operator_params operator_params::with_batch_size(uint64_t batch_size)
{
  operator_params result{};
  for (const auto& setting : batch_settings) {
    result.*setting.member = batch_size * setting.multiplier;
  }
  return result;
}

namespace {

struct topology {
  /// 0 (`num_gpus: all`, the default): every device the backend has.
  std::variant<size_t, std::vector<int>> num_gpus_or_gpu_ids{size_t{0}};
  /// 0 = all active devices per query (default). Positive value limits each query to the first
  /// N entries of the sorted active-device list.
  int gpus_per_query{0};
};

/// A capacity given as bytes, or as a fraction of @p total.
std::size_t bytes_of(std::variant<double, std::uint64_t> const& value, std::size_t total)
{
  if (auto const* bytes = std::get_if<std::uint64_t>(&value)) { return *bytes; }
  return static_cast<std::size_t>(static_cast<double>(total) * std::get<double>(value));
}

/// A limit given as bytes or as a fraction of @p capacity, as a fraction of @p capacity.
double fraction_of(std::variant<double, std::uint64_t> const& value, std::size_t capacity)
{
  if (auto const* bytes = std::get_if<std::uint64_t>(&value)) {
    return capacity == 0
             ? 0.0
             : std::min(1.0, static_cast<double>(*bytes) / static_cast<double>(capacity));
  }
  return std::get<double>(value);
}

struct gpu_mem_config {
  std::variant<double, std::uint64_t> usage_limit{0.95};
  std::variant<double, std::uint64_t> reservation_limit{1.0};
  double downgrade_trigger_fraction{0.8};
  double downgrade_stop_fraction{0.6};
};

struct host_mem_config {
  // Default to 90% of each NUMA node's RAM, or explicit bytes per NUMA node.
  std::variant<double, std::uint64_t> capacity{0.9};
  std::variant<double, std::uint64_t> reservation_limit{1.0};
  // stop < trigger < reservation_limit, like the device tier. Host->disk eviction still
  // needs a configured downgrade_root_dirs; without one the executor warns and skips.
  double downgrade_trigger_fraction{0.9};
  double downgrade_stop_fraction{0.8};
  std::size_t block_size{sirius::accel::default_block_size};
  std::size_t pool_size{sirius::accel::default_pool_size};
  // Omitted: 10% of NUMA RAM in whole pools, capped by the host capacity.
  std::optional<std::size_t> initial_number_pools;
};

struct disk_mem_config {
  int id{0};
  std::size_t capacity_bytes{1024UL << 30};  // 1TB
  std::string downgrade_root_dirs;
};

/// The device ids the topology selection names, checked against the backend's devices.
std::vector<int> select_devices(topology const& topo, accel::device_topology const& hw)
{
  std::vector<int> available;
  for (auto const& device : hw.devices) {
    available.push_back(device.id);
  }
  if (auto const* ids = std::get_if<std::vector<int>>(&topo.num_gpus_or_gpu_ids)) {
    for (int id : *ids) {
      if (std::ranges::find(available, id) == available.end()) {
        throw configuration_input_error("sirius.topology.gpu_ids: device " + std::to_string(id) +
                                        " does not exist");
      }
    }
    return *ids;
  }
  auto const count = std::get<size_t>(topo.num_gpus_or_gpu_ids);
  if (count == 0) { return available; }
  if (count > available.size()) {
    throw configuration_input_error("sirius.topology.num_gpus: " + std::to_string(count) +
                                    " devices requested, but the device backend has " +
                                    std::to_string(available.size()));
  }
  available.resize(count);
  return available;
}

std::vector<sirius::accel::memory_space_config> build_memory_spaces(
  topology const& topo,
  gpu_mem_config const& gpu,
  host_mem_config const& host,
  disk_mem_config const& disk,
  accel::device_topology const& hw)
{
  std::vector<sirius::accel::memory_space_config> spaces;
  for (int id : select_devices(topo, hw)) {
    auto const& device = *std::ranges::find(hw.devices, id, &accel::device_info::id);
    if (auto const* bytes = std::get_if<std::uint64_t>(&gpu.usage_limit);
        bytes != nullptr && *bytes > device.memory_capacity) {
      throw configuration_input_error(
        "sirius.memory.gpu.usage_limit_bytes exceeds the capacity of device " +
        std::to_string(id));
    }
    auto const capacity = bytes_of(gpu.usage_limit, device.memory_capacity);
    spaces.emplace_back(sirius::accel::device_memory_space_config{
      .device_id                  = id,
      .reservation_limit_fraction = fraction_of(gpu.reservation_limit, capacity),
      .downgrade_trigger_fraction = gpu.downgrade_trigger_fraction,
      .downgrade_stop_fraction    = gpu.downgrade_stop_fraction,
      .memory_capacity            = capacity});
  }
  if (host.block_size == 0 || host.pool_size == 0) {
    throw configuration_input_error("memory.host: invalid block_size or pool_size");
  }
  if (host.pool_size > std::numeric_limits<std::size_t>::max() / host.block_size) {
    throw configuration_input_error("memory.host: pool size in bytes overflows");
  }
  auto const pool_bytes = host.block_size * host.pool_size;
  for (auto const& node : hw.numa_nodes) {
    if (std::holds_alternative<double>(host.capacity) && node.memory_bytes == 0) {
      throw configuration_input_error(
        "memory.host: a capacity fraction needs the RAM of NUMA node " + std::to_string(node.id) +
        "; set capacity_bytes explicitly");
    }
    auto const capacity = bytes_of(host.capacity, node.memory_bytes);
    spaces.emplace_back(sirius::accel::host_memory_space_config{
      .numa_id                    = node.id,
      .reservation_limit_fraction = fraction_of(host.reservation_limit, capacity),
      .downgrade_trigger_fraction = host.downgrade_trigger_fraction,
      .downgrade_stop_fraction    = host.downgrade_stop_fraction,
      .memory_capacity            = capacity,
      .block_size                 = host.block_size,
      .pool_size                  = host.pool_size,
      .initial_number_pools =
        host.initial_number_pools.value_or(std::min(node.memory_bytes / 10, capacity) / pool_bytes)});
  }
  if (!disk.downgrade_root_dirs.empty() && disk.capacity_bytes > 0) {
    spaces.emplace_back(sirius::accel::disk_memory_space_config{.disk_id         = disk.id,
                                                                .memory_capacity = disk.capacity_bytes,
                                                                .mount_paths = disk.downgrade_root_dirs});
  }
  return spaces;
}

uint64_t effective_default_batch_size(
  const std::vector<sirius::accel::memory_space_config>& memory_space_configs)
{
  std::optional<uint64_t> min_gpu_capacity;
  for (auto const& space : memory_space_configs) {
    auto const* gpu = std::get_if<sirius::accel::device_memory_space_config>(&space);
    if (gpu == nullptr || gpu->memory_capacity == 0) { continue; }
    auto const capacity = static_cast<uint64_t>(gpu->memory_capacity);
    min_gpu_capacity    = min_gpu_capacity ? std::min(*min_gpu_capacity, capacity) : capacity;
  }
  if (!min_gpu_capacity) { return config::derived_default_batch_size(); }

  // Keep the existing 2.5% policy, but apply it to an explicitly configured
  // effective capacity. The one-byte floor keeps hash_partition_bytes valid
  // for even a pathological test configuration; the physical default retains
  // the existing 5 GiB ceiling.
  auto const effective_relative = std::max<uint64_t>(1, *min_gpu_capacity / 40);
  return std::min(config::derived_default_batch_size(), effective_relative);
}

operator_params operator_defaults_for(
  const std::vector<sirius::accel::memory_space_config>& memory_space_configs,
  bool use_effective_capacity)
{
  return operator_params::with_batch_size(use_effective_capacity
                                            ? effective_default_batch_size(memory_space_configs)
                                            : config::derived_default_batch_size());
}

}  // namespace

// ================ sirius_config ================= //

struct parsed_sirius_config::Impl {
  sirius_config settings;
  topology topo;
  gpu_mem_config gpu_cfg;
  host_mem_config host_cfg;
  disk_mem_config disk_cfg;
  std::filesystem::path source_path;
  /// What the user configured, read back: user-defined values, fallbacks for the rest.
  config::user_config user;
  bool use_effective_gpu_capacity = false;
  struct {
    bool pipeline{}, task_creator{}, downgrade{};
  } explicit_threads;
  std::vector<uint64_t operator_params::*> explicit_batch_settings;
};

parsed_sirius_config::parsed_sirius_config()
  : impl_([] {
      auto impl = std::make_shared<Impl>();
      impl->user.read(config::node{}, config::user_config_root);
      return impl;
    }())
{
}
parsed_sirius_config::parsed_sirius_config(std::shared_ptr<const Impl> impl)
  : impl_(std::move(impl))
{
}

const config::user_config& parsed_sirius_config::get_user_config() const noexcept
{
  return impl_->user;
}
const operator_params& parsed_sirius_config::get_operator_params() const noexcept
{
  return impl_->settings.get_operator_params();
}
const std::string& parsed_sirius_config::get_device_backend() const noexcept
{
  return impl_->settings.get_device_backend();
}

void sirius_config::apply_defaults()
{
  auto const backend = accel::make_device_backend(accel::default_device_backend_name);
  *this              = parsed_sirius_config{}.resolve(accel::device_topology::discover(*backend));
}

parsed_sirius_config parsed_sirius_config::from_file(const std::filesystem::path& path)
{
  std::string text;
  try {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw configuration_input_error(path.string() + ": cannot open the file"); }
    text.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
  } catch (const std::ios_base::failure&) {
    throw configuration_input_error(path.string() + ": cannot read the file");
  }
  config::node document;
  try {
    document = config::parse_yaml(text);
  } catch (const config::config_error& e) {
    throw configuration_input_error(path.string() + ": " + e.what());
  }
  return from_document(document, path);
}

void sirius_config::load_from_file(const std::filesystem::path& config_path)
{
  auto parsed        = parsed_sirius_config::from_file(config_path);
  auto const backend = accel::make_device_backend(parsed.get_device_backend());
  *this              = parsed.resolve(accel::device_topology::discover(*backend));
}

parsed_sirius_config parsed_sirius_config::from_node(const YAML::Node& root,
                                                     const std::filesystem::path& source_path)
{
  config::node document;
  try {
    document = config::from_yaml_cpp(root);
  } catch (const config::config_error& e) {
    throw configuration_input_error(source_path.empty() ? e.what()
                                                        : source_path.string() + ": " + e.what());
  }
  return from_document(document, source_path);
}

parsed_sirius_config parsed_sirius_config::from_document(const config::node& document,
                                                         const std::filesystem::path& source_path)
try {
  return from_user_config(config::read_user_config(document), source_path);
} catch (const config::config_error& e) {
  throw configuration_input_error(source_path.empty() ? e.what()
                                                      : source_path.string() + ": " + e.what());
} catch (const configuration_input_error& e) {
  if (source_path.empty()) { throw; }
  throw configuration_input_error(source_path.string() + ": " + e.what());
}

parsed_sirius_config parsed_sirius_config::from_user_config(const config::user_config& input)
{
  return from_user_config(input, {});
}

parsed_sirius_config parsed_sirius_config::from_user_config(
  const config::user_config& input, const std::filesystem::path& source_path)
try {
  // Read back what the user defined: fallbacks fill in the rest and every block checks its rules,
  // for a configuration built in code (or never read) as much as for one read from a file.
  auto impl = std::make_shared<Impl>();
  impl->user.read(input.write(false), config::user_config_root);
  auto const& user  = impl->user;
  impl->source_path = source_path;
  auto& settings    = impl->settings;
  auto& named       = impl->explicit_threads;

  // A bytes | fraction pair as the runtime keeps it.
  auto const bytes_or_fraction = [](auto const& option) -> std::variant<double, std::uint64_t> {
    if (auto const* bytes = option.template get_if<config::ubytes>()) { return bytes->count(); }
    return option.template get<double>();
  };
  auto const assign_if_set = [](auto const& option, auto& target) {
    if (auto const* value = option.get_if()) { target = *value; }
  };

  settings._device_backend = user.device_backend.get();

  // -- topology
  if (auto const* ids = user.topology.gpus.get_if<std::vector<int>>()) {
    impl->topo.num_gpus_or_gpu_ids = *ids;
  } else {
    impl->topo.num_gpus_or_gpu_ids = user.topology.gpus.get<std::size_t>();
  }
  impl->topo.gpus_per_query = user.topology.gpus_per_query.get();
  settings._gpus_per_query  = impl->topo.gpus_per_query;

  // -- memory tiers
  auto const& gpu                           = user.memory.gpu;
  impl->gpu_cfg.usage_limit                 = bytes_or_fraction(gpu.usage_limit);
  impl->gpu_cfg.reservation_limit           = bytes_or_fraction(gpu.reservation_limit);
  impl->gpu_cfg.downgrade_trigger_fraction  = gpu.downgrade_trigger_fraction.get();
  impl->gpu_cfg.downgrade_stop_fraction     = gpu.downgrade_stop_fraction.get();
  auto const& host                          = user.memory.host;
  impl->host_cfg.capacity                   = bytes_or_fraction(host.capacity);
  impl->host_cfg.reservation_limit          = bytes_or_fraction(host.reservation_limit);
  impl->host_cfg.downgrade_trigger_fraction = host.downgrade_trigger_fraction.get();
  impl->host_cfg.downgrade_stop_fraction    = host.downgrade_stop_fraction.get();
  impl->host_cfg.block_size                 = host.block_size.get().count();
  impl->host_cfg.pool_size                  = host.pool_size.get();
  if (auto const* pools = host.initial_number_pools.get_if()) {
    impl->host_cfg.initial_number_pools = *pools;
  }
  auto const& disk                   = user.memory.disk;
  impl->disk_cfg.id                  = disk.disk_id.get();
  impl->disk_cfg.capacity_bytes      = disk.capacity_bytes.get().count();
  impl->disk_cfg.downgrade_root_dirs = disk.downgrade_root_dirs.get();
  settings._max_concurrent_queries   = user.max_concurrent_queries.get();

  // -- executors
  auto const& creator = user.executor.task_creator;
  assign_if_set(creator.num_threads, settings._task_creator_config.thread_pool.num_threads);
  settings._task_creator_config.thread_pool.cpu_affinity_list = creator.cpu_affinity.get();
  named.task_creator                                          = creator.num_threads.user_defined();

  auto const& pipeline = user.executor.pipeline;
  assign_if_set(pipeline.num_threads, settings._gpu_pipeline_executor_config.num_threads);
  named.pipeline = pipeline.num_threads.user_defined();

  auto const& downgrade = user.executor.downgrade;
  auto& downgrade_cfg   = settings._downgrade_executor_config;
  assign_if_set(downgrade.num_threads, downgrade_cfg.thread_pool.num_threads);
  downgrade_cfg.thread_pool.cpu_affinity_list = downgrade.cpu_affinity.get();
  downgrade_cfg.monitor_period                = downgrade.monitor_period.get();
  downgrade_cfg.copy_chunk_bytes              = downgrade.copy_chunk_bytes.get().count();
  named.downgrade                             = downgrade.num_threads.user_defined();


  // -- operators
  auto const& op                          = user.operator_params;
  auto& ops                               = settings._operator_params;
  ops.enable_late_materialization         = op.enable_late_materialization.get();
  ops.enable_fused_scan_filter            = op.enable_fused_scan_filter.get();
  ops.enable_low_cardinality_groupby      = op.enable_low_cardinality_groupby.get();
  ops.late_materialization_min_boundaries = op.late_materialization_min_boundaries.get();
  ops.late_materialization_min_value_x_boundaries =
    op.late_materialization_min_value_x_boundaries.get();
  ops.late_materialization_count_defer = op.late_materialization_count_defer.get();
  ops.late_materialization_min_value_compressed =
    op.late_materialization_min_value_compressed.get();
  ops.max_sort_partition_bytes                 = op.max_sort_partition_bytes.get().count();
  ops.max_sort_partition_memory_fraction       = op.max_sort_partition_memory_fraction.get();
  ops.sort_sample_bytes                        = op.sort_sample_bytes.get().count();
  ops.max_broadcast_join_size                  = op.max_broadcast_join_size.get().count();
  ops.mark_join_build_switch_ratio             = op.mark_join_build_switch_ratio.get();
  ops.enable_dynamic_filter                    = op.enable_dynamic_filter.get();
  ops.enable_dynamic_filter_multi_partition    = op.enable_dynamic_filter_multi_partition.get();
  ops.enable_dynamic_zone_map_filter           = op.enable_dynamic_zone_map_filter.get();
  ops.enable_dynamic_filter_row_group_pruning  = op.enable_dynamic_filter_row_group_pruning.get();
  ops.dynamic_filter_domain_coverage_threshold = op.dynamic_filter_domain_coverage_threshold.get();
  ops.dynamic_filter_inlist_max_l2_fraction    = op.dynamic_filter_inlist_max_l2_fraction.get();
  ops.dynamic_filter_keep_threshold            = op.dynamic_filter_keep_threshold.get();
  ops.enable_pinned_zone_map_pruning           = op.enable_pinned_zone_map_pruning.get();
  ops.enable_decimal_sum_stats_bound           = op.enable_decimal_sum_stats_bound.get();
  ops.enable_compressed_materialization        = op.enable_compressed_materialization.get();
  ops.enable_dictionary_carrier                = op.enable_dictionary_carrier.get();
  ops.enable_dense_count_join                  = op.enable_dense_count_join.get();
  ops.enable_delim_aggregate_reuse             = op.enable_delim_aggregate_reuse.get();
  ops.enable_equal_join_sharing                = op.enable_equal_join_sharing.get();
  ops.enable_subquery_aggregate_reuse          = op.enable_subquery_aggregate_reuse.get();
  ops.prove_unique_keys                        = op.pin_table_prove_unique_keys.get();
  ops.unique_exact_max_bytes                   = op.pin_table_unique_exact_max_bytes.get().count();
  ops.iceberg_equality_key_bounds_max_bytes =
    op.iceberg_equality_key_bounds_max_bytes.get().count();
  ops.iceberg_equality_key_bounds_max_comparisons =
    op.iceberg_equality_key_bounds_max_comparisons.get();
  ops.iceberg_equality_key_bound_max_length = op.iceberg_equality_key_bound_max_length.get();
  ops.enable_exists_minmax_rewrite          = op.enable_exists_minmax_rewrite.get();
  ops.enable_partial_aggregate_below_join   = op.enable_partial_aggregate_below_join.get();
  ops.enable_subquery_key_carry             = op.enable_subquery_key_carry.get();
  ops.enable_exists_from_aggregate          = op.enable_exists_from_aggregate.get();
  ops.parquet_footer_statistics_max_remote_reads =
    op.parquet_footer_statistics_max_remote_reads.get();
  ops.parquet_footer_statistics_max_local_reads =
    op.parquet_footer_statistics_max_local_reads.get();
  ops.admission_bytes_per_gpu        = op.admission_bytes_per_gpu.get().count();
  ops.avg_variable_column_bytes      = op.avg_variable_column_bytes.get().count();
  ops.enable_runtime_size_estimation = op.enable_runtime_size_estimation.get();
  // Unset batch sizes are derived from device memory when the configuration is resolved.
  for (auto const& setting : batch_settings) {
    if (auto const* value = batch_option(op, setting).get_if()) {
      ops.*setting.member = value->count();
      impl->explicit_batch_settings.push_back(setting.member);
    }
  }


  // -- memory spaces listed one by one: all device, then host, then disk spaces
  for (auto const& space : user.space.gpu) {
    sirius::accel::device_memory_space_config cfg;
    cfg.device_id                  = space.device_id.get();
    cfg.reservation_limit_fraction = space.reservation_limit_fraction.get();
    cfg.downgrade_trigger_fraction = space.downgrade_trigger_fraction.get();
    cfg.downgrade_stop_fraction    = space.downgrade_stop_fraction.get();
    cfg.memory_capacity            = space.memory_capacity.get().count();
    settings._memory_space_configs.emplace_back(std::move(cfg));
  }
  for (auto const& space : user.space.host) {
    sirius::accel::host_memory_space_config cfg;
    cfg.numa_id                    = space.numa_id.get();
    cfg.reservation_limit_fraction = space.reservation_limit_fraction.get();
    cfg.downgrade_trigger_fraction = space.downgrade_trigger_fraction.get();
    cfg.downgrade_stop_fraction    = space.downgrade_stop_fraction.get();
    cfg.memory_capacity            = space.memory_capacity.get().count();
    cfg.block_size                 = space.block_size.get().count();
    cfg.pool_size                  = space.pool_size.get();
    cfg.initial_number_pools       = space.initial_number_pools.get();
    settings._memory_space_configs.emplace_back(std::move(cfg));
  }
  for (auto const& space : user.space.disk) {
    sirius::accel::disk_memory_space_config cfg;
    cfg.disk_id         = space.disk_id.get();
    cfg.mount_paths     = space.mount_path.get();
    cfg.memory_capacity = space.memory_capacity.get().count();
    settings._memory_space_configs.emplace_back(std::move(cfg));
  }
  impl->use_effective_gpu_capacity = settings._memory_space_configs.empty()
                                       ? gpu.usage_limit.user_defined()
                                       : user.space.gpu_capacities_configured();
  return parsed_sirius_config(std::move(impl));
} catch (const config::config_error& e) {
  throw configuration_input_error(e.what());
}

sirius_config create_sirius_config(const config::user_config& user,
                                   const accel::device_topology& topology)
{
  return parsed_sirius_config::from_user_config(user).resolve(topology);
}

config::user_config effective_user_config(const config::user_config& user,
                                          const sirius_config& resolved)
{
  config::user_config out;
  out.read(user.write(false), config::user_config_root);
  // What resolution derived for an option the user left to it, as the user would have written it.
  auto const derived = [](auto& option, auto value) {
    if (!option.user_defined()) { option.assign(std::move(value)); }
  };
  // Affinities are narrowed to the startup CPUs, so the effective lists always apply.
  auto const in_effect = [](auto& option, auto value) {
    if (!option.get_if() || *option.get_if() != value) { option.assign(std::move(value)); }
  };

  std::size_t gpu_spaces = 0;
  std::vector<std::size_t> host_pools;
  for (auto const& space : resolved.get_memory_space_configs()) {
    if (std::holds_alternative<sirius::accel::device_memory_space_config>(space)) { ++gpu_spaces; }
    if (auto const* host = std::get_if<sirius::accel::host_memory_space_config>(&space)) {
      host_pools.push_back(host->initial_number_pools);
    }
  }
  if (!out.space.configured()) {
    derived(out.topology.gpus, gpu_spaces);
    // One count for every NUMA node, when the derived counts agree.
    if (!host_pools.empty() &&
        std::ranges::adjacent_find(host_pools, std::ranges::not_equal_to{}) == host_pools.end()) {
      derived(out.memory.host.initial_number_pools, host_pools.front());
    }
  }

  auto& executor = out.executor;
  derived(executor.task_creator.num_threads,
          resolved.get_task_creator_config().thread_pool.num_threads);
  in_effect(executor.task_creator.cpu_affinity,
            resolved.get_task_creator_config().thread_pool.cpu_affinity_list);
  derived(executor.pipeline.num_threads, resolved.get_gpu_pipeline_executor_config().num_threads);
  auto const& downgrade = resolved.get_downgrade_executor_config();
  derived(executor.downgrade.num_threads, downgrade.thread_pool.num_threads);
  in_effect(executor.downgrade.cpu_affinity, downgrade.thread_pool.cpu_affinity_list);


  for (auto const& setting : batch_settings) {
    derived(batch_option(out.operator_params, setting),
            config::ubytes(resolved.get_operator_params().*setting.member));
  }
  return out;
}

namespace {

/// Add to @p into what only @p from has: keys of mappings, and the same inside elements of
/// sequences of equal length. A value @p into holds is kept.
void add_missing(config::node& into, const config::node& from)
{
  if (into.is_mapping() && from.is_mapping()) {
    for (auto& [key, value] : into.entries()) {
      if (auto const* other = from.find(key)) { add_missing(value, *other); }
    }
    for (auto const& [key, value] : from.entries()) {
      if (into.find(key) == nullptr) { into.set(key, value); }
    }
  } else if (into.is_sequence() && from.is_sequence() &&
             into.elements().size() == from.elements().size()) {
    for (std::size_t i = 0; i < into.elements().size(); ++i) {
      add_missing(into.elements()[i], from.elements()[i]);
    }
  }
}

}  // namespace

std::string effective_config_text(const sirius_config& resolved,
                                  const config::user_config& user,
                                  bool developer)
{
  auto document = effective_user_config(user, resolved)
                    .write(config::write_options{/*fallbacks=*/true, developer});
  // What the user wrote stays in the file, developer-only settings included.
  add_missing(document, user.write(false));
  auto root = config::node::mapping();
  root.set(std::string(config::user_config_root), std::move(document));
  return "# The configuration Sirius ran with on this machine, written when it started: the\n"
         "# values the config file named, and every other setting's default or the value derived\n"
         "# from this machine's hardware. To use it, copy it to ~/.sirius/sirius.yaml.\n" +
         config::emit_yaml(root);
}

void write_effective_config(const std::filesystem::path& path,
                            const sirius_config& resolved,
                            const config::user_config& user)
{
  auto const text = effective_config_text(resolved, user, config::developer_mode());
  if (path.has_parent_path()) { std::filesystem::create_directories(path.parent_path()); }
  // Replace the file whole, so a reader never sees half of it. mkstemp gives this writer a
  // temporary no other process (on this host or one sharing the directory) can open.
  auto pattern = path.string() + ".XXXXXX";
  int const fd = ::mkstemp(pattern.data());
  if (fd < 0) {
    throw std::system_error(
      errno, std::generic_category(), "cannot create a file next to " + path.string());
  }
  bool open = true;
  try {
    for (std::size_t written = 0; written < text.size();) {
      auto const n = ::write(fd, text.data() + written, text.size() - written);
      if (n < 0 && errno == EINTR) { continue; }
      if (n < 0) {
        throw std::system_error(errno, std::generic_category(), "cannot write " + pattern);
      }
      written += static_cast<std::size_t>(n);
    }
    // Released even when close() fails (Linux), so it is never closed twice.
    open = false;
    if (::close(fd) != 0) {
      throw std::system_error(errno, std::generic_category(), "cannot write " + pattern);
    }
    std::filesystem::rename(pattern, path);
  } catch (...) {
    if (open) { ::close(fd); }
    std::error_code ignored;
    std::filesystem::remove(pattern, ignored);
    throw;
  }
}

sirius_config parsed_sirius_config::resolve(const accel::device_topology& hw_topology) const
try {
  auto settings          = impl_->settings;
  settings._hw_topology  = hw_topology;
  settings._startup_cpus = exec::process_affinity();
  if (settings._memory_space_configs.empty()) {
    settings._memory_space_configs = build_memory_spaces(
      impl_->topo, impl_->gpu_cfg, impl_->host_cfg, impl_->disk_cfg, hw_topology);
  }

  const auto defaults =
    operator_defaults_for(settings._memory_space_configs, impl_->use_effective_gpu_capacity);
  auto const is_explicit = [&](uint64_t operator_params::* member) {
    return std::find(impl_->explicit_batch_settings.begin(),
                     impl_->explicit_batch_settings.end(),
                     member) != impl_->explicit_batch_settings.end();
  };
  for (const auto& setting : batch_settings) {
    if (!is_explicit(setting.member)) {
      settings._operator_params.*setting.member = defaults.*setting.member;
    }
  }
  // Derive the index budget from the startup partition size, preserving YAML tuning.
  // The former payload limit was 2x partitions; 4-byte rows need a 4x larger index estimate
  // (16 bytes/row). The independent resident budget remains batch-derived.
  // SET hash_partition_bytes does not re-derive either budget.
  if (!is_explicit(&operator_params::max_build_hash_table_bytes)) {
    settings._operator_params.max_build_hash_table_bytes =
      sirius::memory::saturating_mul(8, settings._operator_params.hash_partition_bytes);
  }
  // Pool widths depend on configured device executors, not the per-query device subset.
  auto const device_count = static_cast<std::size_t>(std::count_if(
    settings._memory_space_configs.begin(),
    settings._memory_space_configs.end(),
    [](auto const& space) {
      return std::holds_alternative<sirius::accel::device_memory_space_config>(space);
    }));
  auto const& named  = impl_->explicit_threads;
  auto const threads = exec::derive_thread_defaults(std::thread::hardware_concurrency(), device_count);
  if (!named.pipeline) { settings._gpu_pipeline_executor_config.num_threads = threads.pipeline; }
  if (!named.task_creator) {
    settings._task_creator_config.thread_pool.num_threads = threads.task_creator;
  }
  if (!named.downgrade) {
    settings._downgrade_executor_config.thread_pool.num_threads = threads.downgrade;
  }
  settings.restrict_pool_affinity();
  return settings;
} catch (const std::bad_alloc&) {
  throw;
} catch (const configuration_input_error& e) {
  if (impl_->source_path.empty()) { throw; }
  throw configuration_input_error(impl_->source_path.string() + ": " + e.what());
} catch (const std::exception& e) {
  if (impl_->source_path.empty()) { throw; }
  throw std::runtime_error(impl_->source_path.string() + ": " + e.what());
}

void sirius_config::restrict_pool_affinity()
{
  if (_startup_cpus.empty()) { _startup_cpus = exec::process_affinity(); }
  exec::thread_pool_config* const pools[] = {&_gpu_pipeline_executor_config,
                                             &_task_creator_config.thread_pool,
                                             &_downgrade_executor_config.thread_pool};
  // Explicit pool affinity may narrow the process boundary, never expand it.
  for (auto* pool : pools) {
    if (pool->cpu_affinity_list.empty()) {
      pool->cpu_affinity_list = _startup_cpus;
      continue;
    }
    std::vector<int> cpus;
    std::ranges::copy_if(pool->cpu_affinity_list, std::back_inserter(cpus), [&](int cpu) {
      return std::ranges::find(_startup_cpus, cpu) != _startup_cpus.end();
    });
    if (cpus.empty()) {
      throw configuration_input_error(
        "thread pool affinity has no CPUs within the process boundary");
    }
    pool->cpu_affinity_list = std::move(cpus);
  }
}

const std::vector<sirius::accel::memory_space_config>& sirius_config::get_memory_space_configs()
  const noexcept
{
  return _memory_space_configs;
}

const exec::thread_pool_config& sirius_config::get_gpu_pipeline_executor_config() const noexcept
{
  return _gpu_pipeline_executor_config;
}

const exec::downgrade_executor_config& sirius_config::get_downgrade_executor_config() const noexcept
{
  return _downgrade_executor_config;
}

const creator::task_creator_config& sirius_config::get_task_creator_config() const noexcept
{
  return _task_creator_config;
}

}  // namespace sirius
