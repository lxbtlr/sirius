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

#include "accel/accel_memory_config.hpp"
#include "accel/device_backend.hpp"
#include "config.hpp"
#include "creator/config.hpp"
#include "exec/config.hpp"
#include "memory/size_arithmetic.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace YAML {
class Node;
}

namespace sirius {

namespace config {

/// Static fallback for operator batch/partition sizing, used when no GPU is
/// visible; the per-operator alias constants below keep it as their last-resort
/// value for unwired construction paths.
constexpr uint64_t DEFAULT_BATCH_SIZE = 800ULL * 1024 * 1024;  // 800 MiB

/// Shared operator batch default: 2.5% of the smallest visible GPU's total memory,
/// clamped to [512 MiB, 5 GiB]; DEFAULT_BATCH_SIZE when no GPU is visible. Queried
/// once per process (memoized). Hardware resolution derives operator batch sizes
/// from this value. When YAML explicitly configures an
/// effective GPU capacity, sirius_config narrows the shared defaults from the resolved
/// memory-space configs before applying explicit operator_params overrides.
uint64_t derived_default_batch_size();

constexpr uint64_t DEFAULT_SCAN_TASK_BATCH_SIZE = DEFAULT_BATCH_SIZE;
constexpr uint64_t DEFAULT_HASH_PARTITION_BYTES = DEFAULT_BATCH_SIZE;
constexpr uint64_t DEFAULT_CONCAT_BATCH_BYTES   = DEFAULT_BATCH_SIZE;
/// 0: SORT_SAMPLE picks its range boundaries from all the input.
constexpr uint64_t DEFAULT_SORT_SAMPLE_BYTES = 0;

/// Fallback BUILD_PROBE budgets with the default hash partition size equal to batch size.
/// Resolution derives the index budget from startup hash_partition_bytes; the resident budget
/// remains batch-derived. At >= 4 bytes per row, an 8x index budget covers the former 2x payload
/// threshold, subject to the cuDF row limit and the independent resident budget.
constexpr uint64_t DEFAULT_MAX_BUILD_HASH_TABLE_BYTES     = 8 * DEFAULT_BATCH_SIZE;
constexpr uint64_t DEFAULT_MAX_BUILD_PROBE_RESIDENT_BYTES = 8 * DEFAULT_BATCH_SIZE;
constexpr uint64_t DEFAULT_MAX_BROADCAST_JOIN_SIZE        = 256ULL * 1024 * 1024;  // 256 MiB

/// What one plan may spend on the key bounds of Iceberg equality deletes; see operator_params.
constexpr uint64_t DEFAULT_ICEBERG_EQUALITY_KEY_BOUNDS_MAX_BYTES       = 256ULL * 1024 * 1024;
constexpr uint64_t DEFAULT_ICEBERG_EQUALITY_KEY_BOUNDS_MAX_COMPARISONS = 4ULL * 1024 * 1024;
constexpr uint64_t DEFAULT_ICEBERG_EQUALITY_KEY_BOUND_MAX_LENGTH       = 64;

/// Approximate cuco hash-table bytes per build row: 8-byte hash/index slots at 0.5 occupancy.
/// Capacity rounding and auxiliary allocations are excluded; this is an admission estimate.
constexpr uint64_t BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW = 16;

/// Multi-GPU small-table threshold, charged per GPU. A partition-sizing consumer (hash join,
/// merge_group_by) keeps inputs below `num_gpus * this` on a single GPU (one partition) to avoid
/// cross-device overhead; above it, the multi-GPU floor of `num_gpus` partitions kicks in.
constexpr uint64_t PARTITION_SMALL_TABLE_BYTES_PER_GPU = 16ULL * 1024 * 1024;  // 16 MB

/// Fraction of available GPU memory used per sort partition when max_sort_partition_bytes is 0.
constexpr double DEFAULT_MAX_SORT_PARTITION_MEMORY_FRACTION = 0.33;

/// Row-count ratio gate for switching STANDARD-mode MARK joins to cudf::mark_join (build on the
/// left/output side) instead of cudf::filtered_join (build on the right side). mark_join only
/// wins when the left side is much smaller than the right (probe) side.
///
/// Provenance: a standalone microbenchmark (see issue #510) compared filtered_join (build right,
/// probe left) vs. mark_join (build left, probe right) — including the BOOL8 scatter that
/// resolve_mark_join_result performs — across many left/right size ratios on an NVIDIA L4. The
/// scatter cost was negligible and identical for both. filtered_join won at or near parity and
/// only lost once the right side was roughly >= 3-4x the left side, i.e. when mark_join's build
/// side (left) was substantially smaller. We default to 8.0 (well above the measured ~3-4x
/// crossover) so the switch only triggers when it is a clear win, leaving headroom for the fact
/// that the crossover is hardware- and workload-dependent. Recalibrate per GPU; set to 0 to
/// disable (always use filtered_join).
constexpr double DEFAULT_MARK_JOIN_BUILD_SWITCH_RATIO = 8.0;

struct valid_domain_coverage_threshold {
  [[nodiscard]] bool operator()(double value) const noexcept
  {
    return std::isfinite(value) && value > 0.0;
  }
  [[nodiscard]] static constexpr char const* description() noexcept
  {
    return "must be finite and greater than 0.0";
  }
};

/// Test build-key uniqueness at runtime when the planner could not prove it statically.
///
/// cudf's general hash join probes twice — a count pass to size the output, then a retrieve pass —
/// while cudf::distinct_hash_join probes once, because a distinct build bounds the output by the
/// probe row count. Sirius already implements both, but the distinct path is gated on a *proof* of
/// uniqueness, which only a declared PRIMARY KEY on a catalog table can supply. The runtime test is
/// one cudf::distinct_count pass over the build keys, taken only in BUILD_PROBE mode.
///
/// Temporarily off by default (issue #1600): cudf::distinct_count can hit a cuCollections bug
/// (NVIDIA/cuCollections#834) on some key distributions. Re-enable once the fix ships in libcudf.
constexpr bool DEFAULT_ENABLE_RUNTIME_DISTINCT_BUILD_PROBE = false;

constexpr bool DEFAULT_ENABLE_DENSE_COUNT_JOIN = true;

constexpr bool DEFAULT_ENABLE_DELIM_AGGREGATE_REUSE = true;

/// Compute two equal inner-join regions under one operator once, as a materialized CTE read in
/// both places (TPC-H q11).
constexpr bool DEFAULT_ENABLE_EQUAL_JOIN_SHARING = true;

/// Take the outer query's per-key aggregates (SUM, COUNT, MIN, MAX) from an IN subquery that
/// already computed them over the same rows, instead of scanning and aggregating those rows again
/// (TPC-H Q18). See `reuse_subquery_aggregates`.
constexpr bool DEFAULT_ENABLE_SUBQUERY_AGGREGATE_REUSE = true;

/// Merge sibling correlated `[NOT] EXISTS` with one `=` and one `<>` correlation over the same
/// table into one scan and a per-key MIN/MAX aggregate.
constexpr bool DEFAULT_ENABLE_EXISTS_MINMAX_REWRITE = true;

/// Aggregate below a join that only adds variable-width columns the aggregate groups by, and
/// combine the partial results above it. The join is an inner join, or an outer join that keeps
/// every row of the aggregated side.
constexpr bool DEFAULT_ENABLE_PARTIAL_AGGREGATE_BELOW_JOIN = true;

/// Restrict every table a delim subquery ties to its correlation column by an equality, before
/// DuckDB orders the joins.
constexpr bool DEFAULT_ENABLE_SUBQUERY_KEY_CARRY = true;

/// Answer a correlated `EXISTS` from a scalar aggregate subquery over the same rows.
constexpr bool DEFAULT_ENABLE_EXISTS_FROM_AGGREGATE = true;

/// 0 = auto: a share of GPU tier capacity, mirroring max_sort_partition_bytes. The
/// histogram is 2 * key_range * slot_bytes, so it tracks the key domain rather than
/// any fixed size, and a constant admits it at one data size and rejects it at the next.
constexpr uint64_t DEFAULT_DENSE_COUNT_JOIN_MAX_BYTES = 0;

/// Share of GPU tier capacity the histogram may occupy when the budget is auto. Tasks
/// plan a full-width histogram each rather than slicing a shared one, so a concurrent
/// pipeline can hold one per thread.
constexpr double DEFAULT_DENSE_COUNT_JOIN_MEMORY_FRACTION = 0.10;

/// Budget when GPU tier capacity cannot be read at planning time.
constexpr uint64_t DENSE_COUNT_JOIN_FALLBACK_MAX_BYTES = 2ULL * 1024 * 1024 * 1024;  // 2 GiB

/// 0 = auto: a share of the pinning GPU memory space's capacity, below.
constexpr uint64_t DEFAULT_PIN_TABLE_UNIQUE_EXACT_MAX_BYTES = 0;

/// Share of the GPU memory space capacity that the values retained across all columns may occupy
/// in the pin-time exact uniqueness check when its cap is auto. The check's peak is about three
/// times the retained bytes, so this keeps it near 30% of the space.
constexpr double PIN_TABLE_UNIQUE_EXACT_MEMORY_FRACTION = 0.10;

}  // namespace config

/// Parameters controlling operator-level resource sizing.
/// Fields are YAML-configurable unless documented as engine-owned; runtime test hooks require
/// `SIRIUS_ENABLE_TEST_OPTIONS=1`.
/// Hardware-independent defaults; resolution supplies capacity-derived batch sizes.
struct operator_params {
  /// Connection-local optimization policy, snapshotted before query execution.
  bool enable_late_materialization    = true;
  bool enable_fused_scan_filter       = true;
  bool enable_low_cardinality_groupby = true;

  /// Connection-local deferral thresholds, copied into each query's planning policy.
  int late_materialization_min_boundaries                  = 4;
  std::int64_t late_materialization_min_value_x_boundaries = 128;
  bool late_materialization_count_defer                    = false;
  std::int64_t late_materialization_min_value_compressed   = 1;

  /// Construct defaults with a shared batch size and 8x BUILD_PROBE budgets.
  static operator_params with_batch_size(uint64_t batch_size);

  /// Engine-owned query policy. The user-facing setting defaults to enabled, but an unwired
  /// execution context stays fail-closed until the engine snapshots the connection value.
  bool like_swar_fastpath = false;

  /// Target batch size (bytes) for DuckDB scan tasks.
  uint64_t scan_task_batch_size = config::DEFAULT_SCAN_TASK_BATCH_SIZE;

  /// Maximum bytes per sort partition (0 = auto based on max_sort_partition_memory_fraction).
  uint64_t max_sort_partition_bytes = 0;

  /// Fraction of available GPU memory per sort partition when max_sort_partition_bytes is 0.
  double max_sort_partition_memory_fraction = config::DEFAULT_MAX_SORT_PARTITION_MEMORY_FRACTION;

  /// Target size (bytes) per hash partition for joins and group-bys.
  uint64_t hash_partition_bytes = config::DEFAULT_HASH_PARTITION_BYTES;

  /// Target output batch size (bytes) for CONCAT and REPLICATE. REPLICATE may exceed the target by
  /// one row.
  uint64_t concat_batch_bytes = config::DEFAULT_CONCAT_BATCH_BYTES;

  /// Target output size (bytes) of each cross product task. A pair of input batches whose cross
  /// join is larger is split into tasks over row ranges of the left batch.
  uint64_t cross_join_task_bytes = config::DEFAULT_BATCH_SIZE;

  /// Bytes of sorted input SORT_SAMPLE sees before it picks the range boundaries. 0 waits for
  /// all the input.
  uint64_t sort_sample_bytes = config::DEFAULT_SORT_SAMPLE_BYTES;

  /// Estimated per-GPU cuco hash-table byte budget for BUILD_PROBE, computed from measured rows.
  /// Defaults to 8x startup-resolved hash_partition_bytes unless explicitly configured.
  /// SET hash_partition_bytes does not re-derive it; 0 disables BUILD_PROBE including MARK.
  uint64_t max_build_hash_table_bytes = config::DEFAULT_MAX_BUILD_HASH_TABLE_BYTES;

  /// Per-GPU decoded build payload budget for BUILD_PROBE. The folded batch stays read-locked
  /// for the probe stream, and folding may temporarily hold both inputs and output. Admission
  /// uses a per-partition average for hash partitioning, so skew and concurrent joins can exceed
  /// available memory. Defaults to 8x batch size; 0 disables BUILD_PROBE including MARK.
  // SET/RESET overrides are connection-local and captured in the query options snapshot.
  uint64_t max_build_probe_resident_bytes = config::DEFAULT_MAX_BUILD_PROBE_RESIDENT_BYTES;

  /// Maximum build-side bytes for a broadcast join. A build below this size is eligible to be
  /// replicated to every GPU (instead of hash-partitioning across GPUs) when the probe side is
  /// large relative to the build side. See compute_hash_join_partition_strategy.
  uint64_t max_broadcast_join_size = config::DEFAULT_MAX_BROADCAST_JOIN_SIZE;

  /// For STANDARD-mode MARK joins: build the hash table on the left/output side via
  /// cudf::mark_join (instead of on the right side via filtered_join) when the right (probe)
  /// side has at least this many times more rows than the left side. mark_join only wins when
  /// the left side is substantially smaller; the crossover is hardware-dependent (~3-4x on an
  /// L4 in the issue #510 microbenchmark, defaulted higher to stay conservative). Set to 0 to
  /// disable (always use filtered_join).
  double mark_join_build_switch_ratio = config::DEFAULT_MARK_JOIN_BUILD_SWITCH_RATIO;

  /// Engine-owned policy: when enabled and the planner could not prove build-key uniqueness, test
  /// it at runtime (one cudf::distinct_count pass over the build keys) and take the single-pass
  /// cudf::distinct_hash_join when the keys are distinct. Temporarily disabled pending issue #1600.
  /// BUILD_PROBE mode only, INNER/LEFT equality joins with null-unequal semantics. Tests retain
  /// direct programmatic control of this field to exercise both implementations. See
  /// DEFAULT_ENABLE_RUNTIME_DISTINCT_BUILD_PROBE.
  bool enable_runtime_distinct_build_probe = config::DEFAULT_ENABLE_RUNTIME_DISTINCT_BUILD_PROBE;

  /// Enable dynamic filters for eligible hash joins.
  bool enable_dynamic_filter = true;

  /// Enable Bloom accumulation for non-broadcast hash builds with more than one partition.
  bool enable_dynamic_filter_multi_partition = true;

  /// Engine-owned per-GPU Bloom-array cap, always 4x this query's scan batch size.
  /// Saturate overflow; YAML and SQL cannot override the budget independently.
  [[nodiscard]] uint64_t max_dynamic_filter_bloom_bytes_per_gpu() const noexcept
  {
    return memory::saturating_mul(4, scan_task_batch_size);
  }

  /// Distributed execution: "host:port" of every worker's exchange listener, indexed by worker.
  /// Fewer than two run in one process. Every worker runs the same SQL over every file of each
  /// table and scans its own share of the files; worker 0 returns the result.
  std::vector<std::string> exchange_peers;
  /// This process's position among exchange_peers.
  uint32_t exchange_worker = 0;
  /// Distributed execution: the exchange's frame size; a positive multiple of 256.
  uint64_t exchange_frame_bytes = 8ull << 20;
  /// Distributed execution: send frames, shared by all peers.
  uint32_t exchange_send_frames = 16;
  /// Distributed execution: receive frames (credits) each peer may fill; over TCP lanes, one per
  /// lane in flight.
  uint32_t exchange_recv_frames_per_peer = 8;
  /// Distributed execution: TCP lanes per worker to workers on other hosts; 0 shares 16 among the
  /// workers on this host.
  uint32_t exchange_tcp_lanes = 0;

  /// Nonzero: the number of the next distributed query, set by a gateway that numbers every
  /// worker's queries. Must increase; zero numbers queries per process.
  uint64_t distributed_query_id = 0;

  /// More than one worker: plans are split across processes and exchange rows.
  [[nodiscard]] bool distributed() const noexcept { return exchange_peers.size() > 1; }

  /// sort_sample_bytes as a sort whose rows are exchanged between workers takes it. Workers weight
  /// their samples by this budget, so such a sort left at 0 takes one scan batch. A sort that
  /// stays on one worker takes sort_sample_bytes as it is.
  [[nodiscard]] uint64_t distributed_sort_sample_bytes() const noexcept
  {
    return sort_sample_bytes == 0 ? scan_task_batch_size : sort_sample_bytes;
  }

  /// Emit build-key min/max filters in addition to membership filters.
  bool enable_dynamic_zone_map_filter = false;

  /// Let a Parquet scan skip the row groups whose footer statistics lie outside the smallest and
  /// largest key of a whole-build membership filter. Adds no row filter to the reader.
  bool enable_dynamic_filter_row_group_pruning = true;

  /// Skip an eligible key when its complete build meets this known row-domain coverage. A key is
  /// eligible when proven unique, or declared through `pin_table(..., unique_cols => [...])` on a
  /// matching materialized Parquet pin. Unknown or zero domains disable the gate, as do values
  /// above 1.
  double dynamic_filter_domain_coverage_threshold = 0.9;

  /// Hash-IN-list size limit as a fraction of the smallest known probe-GPU L2, in [0, 1]. Larger
  /// sets use Bloom; unknown L2 makes the hash IN-list ineligible.
  double dynamic_filter_inlist_max_l2_fraction = 0.125;

  /// Disable post-decode filtering above this measured keep ratio. Values are in [0, 1]; 1 keeps
  /// the scan-level gate active.
  double dynamic_filter_keep_threshold = 0.9;

  /// Let grouped-aggregation partitions size from projected input.
  bool enable_runtime_size_estimation = false;

  /// Decide decimal and wide integer SUM widening from base-table statistics at plan time: an
  /// aggregate input with a proven magnitude bound skips the per-batch min/max scan and its stream
  /// synchronization (planner::resolve_sum_input_bounds). Off: every batch is measured.
  bool enable_decimal_sum_stats_bound = true;

  /// Zone-map pruning of pinned-table chunks at cache-serve time: skip cached chunks whose pin-time
  /// min/max statistics prove the scan's pushed-down filter matches no rows. Gates BOTH the
  /// pin-time statistics capture and the serve-side survivor plan: a table pinned while the flag is
  /// off carries no zone maps and cannot prune until re-pinned with the flag on.
  bool enable_pinned_zone_map_pruning = true;

  /// Store eligible integer and fixed-point DECIMAL columns in carriers selected from exact
  /// per-chunk bounds during pinning. Matching pinned scans derive targets from recorded storage
  /// metadata; other scans use native carriers. Logical types remain unchanged, and type-sensitive
  /// boundaries restore native carriers.
  bool enable_compressed_materialization = true;

  /// Keep a dictionary-encoded VARCHAR column as a cuDF DICTIONARY32 carrier (keys plus codes) past
  /// the scan, so a grouped aggregate groups on its codes instead of decoded strings. Covers
  /// Simpatico pins and DuckDB-native columns stored as dictionaries. Independent of
  /// `enable_compressed_materialization`. A column the scan filters on keeps its native carrier.
  bool enable_dictionary_carrier = false;

  /// Prove pinned parquet columns distinct at pin time and let the join planner treat a build key
  /// proven distinct like a PRIMARY KEY, so the join takes the single-pass distinct hash join.
  /// When on, pin_table observes every column of a parquet pin (and of a native table's pin when
  /// late materialization is on); an observed column must be an integer or string column without
  /// a repeated value in any chunk, or any column of a table under
  /// late_mat::small_table_max_rows rows, to stay a candidate. When off, the planner ignores
  /// pin-time facts and the pin observes nothing, so late materialization gets no proof either.
  bool prove_unique_keys{true};

  /// Cap, in bytes, on what a pin retains across all columns for the exact uniqueness check, which
  /// sorts a whole column when its chunks overlap in range. Integer columns take priority over the
  /// others when the cap is short, and earlier columns over later ones; the check's peak GPU use
  /// is about three times the cap. A column that no longer fits stays unproven. 0 = a share
  /// (config::PIN_TABLE_UNIQUE_EXACT_MEMORY_FRACTION) of the pinning GPU memory space's capacity.
  uint64_t unique_exact_max_bytes{config::DEFAULT_PIN_TABLE_UNIQUE_EXACT_MAX_BYTES};

  /// Host bytes of Iceberg equality-delete key bounds one scan's plan keeps, of delete and data
  /// files together. A plan that would keep more keeps none and takes no delete file off a
  /// list. 0 turns the pruning off.
  uint64_t iceberg_equality_key_bounds_max_bytes{
    config::DEFAULT_ICEBERG_EQUALITY_KEY_BOUNDS_MAX_BYTES};

  /// Times one plan compares the bounds of a key between an equality-delete file and a data
  /// file. Past it a delete file stays on the lists it was not compared for. 0 turns the
  /// pruning off.
  uint64_t iceberg_equality_key_bounds_max_comparisons{
    config::DEFAULT_ICEBERG_EQUALITY_KEY_BOUNDS_MAX_COMPARISONS};

  /// Longest key bound, in bytes, a plan keeps and compares. A longer one counts as not
  /// recorded, so a comparison costs no more than this. 0 turns the pruning off.
  uint64_t iceberg_equality_key_bound_max_length{
    config::DEFAULT_ICEBERG_EQUALITY_KEY_BOUND_MAX_LENGTH};

  /// Enable DENSE_COUNT_JOIN planning for eligible aggregates.
  bool enable_dense_count_join = config::DEFAULT_ENABLE_DENSE_COUNT_JOIN;

  /// Compute a decorrelated subquery's MIN/MAX/AVG per key from the outer rows its delim CTE
  /// materializes rather than by rescanning the subquery's tables, when those rows are provably the
  /// same. See `reuse_delim_rows_for_subquery_aggregates`.
  bool enable_delim_aggregate_reuse = config::DEFAULT_ENABLE_DELIM_AGGREGATE_REUSE;

  /// Compute two inner-join regions that hold the same rows under one operator once, as a
  /// materialized CTE read in both places. See `share_equal_joins`.
  bool enable_equal_join_sharing = config::DEFAULT_ENABLE_EQUAL_JOIN_SHARING;

  /// Rewrite sibling correlated `[NOT] EXISTS (... t.k = outer.k AND t.x <> outer.x)` over the
  /// same table into one scan and `MIN(t.x), MAX(t.x) GROUP BY k`. See
  /// `rewrite_correlated_inequality_exists`.
  bool enable_exists_minmax_rewrite = config::DEFAULT_ENABLE_EXISTS_MINMAX_REWRITE;

  /// Compute `SUM`/`MIN`/`MAX` per join key below a join whose other side only adds
  /// variable-width group-by columns, so the join repeats them once per key instead of once per
  /// row. The join is an inner join, or an outer join that keeps every row of the aggregated
  /// side. See `push_partial_aggregates_below_joins`.
  bool enable_partial_aggregate_below_join = config::DEFAULT_ENABLE_PARTIAL_AGGREGATE_BELOW_JOIN;

  /// Take the outer query's per-key aggregates (SUM, COUNT, MIN, MAX) from an IN subquery that
  /// already computed them over the same rows, instead of scanning and aggregating those rows again
  /// (TPC-H Q18). See `reuse_subquery_aggregates`.
  bool enable_subquery_aggregate_reuse = config::DEFAULT_ENABLE_SUBQUERY_AGGREGATE_REUSE;

  /// Under `delim_join_as_cte`, a subquery restricted to the outer rows' keys on one column also
  /// gets them on every column of another table an equality ties to it. See
  /// `carry_subquery_keys_across_equalities`.
  bool enable_subquery_key_carry = config::DEFAULT_ENABLE_SUBQUERY_KEY_CARRY;

  /// Drop a correlated `EXISTS` whose rows a scalar aggregate subquery of the same query also
  /// reads, and keep the outer rows that have a group. See `answer_exists_from_aggregate`.
  bool enable_exists_from_aggregate = config::DEFAULT_ENABLE_EXISTS_FROM_AGGREGATE;

  /// Engine-owned histogram budget; 0 = derive from GPU tier capacity. A key range that
  /// does not fit declines the fusion, leaving the ordinary join + aggregate.
  uint64_t dense_count_join_max_bytes = config::DEFAULT_DENSE_COUNT_JOIN_MAX_BYTES;

  /// Share of GPU tier capacity for the histogram when the budget above is 0.
  double dense_count_join_memory_fraction = config::DEFAULT_DENSE_COUNT_JOIN_MEMORY_FRACTION;

  /// Admission-time GPU allocation: target bytes of projected input per GPU.
  /// At query start, the engine estimates the bytes the query's scans decode from each scan's
  /// row count (the larger of the planner's estimate and the table's unfiltered count) × the
  /// width of the columns it reads (output and filter-only), plus the bytes each streaming
  /// source holds (its declared rows × the width of its columns while it is still open), then
  /// assigns ceil(total_bytes / admission_bytes_per_gpu) GPUs, clamped to
  /// [1, active_gpu_count].
  /// 0 disables dynamic estimation and falls back to topology.gpus_per_query.
  uint64_t admission_bytes_per_gpu = 0;

  /// Bytes assumed per variable-width column (VARCHAR, LIST, STRUCT) when computing per-row
  /// byte estimates; a fixed-size ARRAY is sized from its element type and length instead.
  /// Admission reads it only when admission_bytes_per_gpu > 0. The planner reads it for every
  /// RIGHT SEMI / RIGHT ANTI join, to size the join's kept side against
  /// max_build_probe_resident_bytes.
  uint64_t avg_variable_column_bytes = 32;

  /// Most uncached footers the footer-statistics pass reads for one scan, remote and local files
  /// apart: -1 no limit, 0 cached only. Explicit analysis and pin warming are exempt.
  std::int64_t parquet_footer_statistics_max_remote_reads = 1024;
  std::int64_t parquet_footer_statistics_max_local_reads  = 16384;
};

/// Distributed execution: whether this build registers its settings and functions.
struct distributed_config {
  /// Off in released extensions (SIRIUS_DISTRIBUTION_DEFAULTS), on otherwise.
  static bool const default_register_options;
};


class configuration_input_error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class parsed_sirius_config;

namespace config {
class node;
struct user_config;
}  // namespace config


struct sirius_config {
  sirius_config()  = default;
  ~sirius_config() = default;

  // Explicit hardware-resolving helpers for internal configuration consumers.
  // Runtime startup takes parsed_sirius_config instead.
  void load_from_file(const std::filesystem::path& config_path);
  /// Replace all settings with hardware-resolved defaults. Apply programmatic
  /// overrides afterwards; use parsed_sirius_config::resolve for a supplied topology.
  void apply_defaults();
  [[nodiscard]] int max_concurrent_queries() const noexcept { return _max_concurrent_queries; }

  /// The device backend's devices and the host's NUMA nodes this configuration was resolved for.
  [[nodiscard]] const accel::device_topology& get_hw_topology() const noexcept
  {
    return _hw_topology;
  }

  /// The `sirius.device_backend` name: the accelerator devices pipelines run on.
  [[nodiscard]] const std::string& get_device_backend() const noexcept { return _device_backend; }

  [[nodiscard]] const std::vector<sirius::accel::memory_space_config>&
  get_memory_space_configs() const noexcept;

  [[nodiscard]] const creator::task_creator_config& get_task_creator_config() const noexcept;


  [[nodiscard]] const exec::thread_pool_config& get_gpu_pipeline_executor_config() const noexcept;

  /// The CPUs this process may run on, as of resolution; every thread pool stays within them.
  [[nodiscard]] const std::vector<int>& get_startup_cpus() const noexcept { return _startup_cpus; }

  [[nodiscard]] const exec::downgrade_executor_config& get_downgrade_executor_config()
    const noexcept;

  [[nodiscard]] const operator_params& get_operator_params() const noexcept
  {
    return _operator_params;
  }

  [[nodiscard]] operator_params& get_operator_params() noexcept { return _operator_params; }


  /// How many GPUs to allocate per query. 0 = use all active GPUs (default).
  /// Limits each query to the first @c gpus_per_query entries of the sorted
  /// active-GPU list; the rest are left available for future concurrent queries.
  [[nodiscard]] int gpus_per_query() const noexcept { return _gpus_per_query; }

 private:
  friend class parsed_sirius_config;

  /// Restrict every thread pool's affinity to the startup CPUs.
  void restrict_pool_affinity();

  accel::device_topology _hw_topology{};
  std::string _device_backend{accel::default_device_backend_name};
  std::vector<int> _startup_cpus;
  int _gpus_per_query = 0;
  std::vector<sirius::accel::memory_space_config> _memory_space_configs;
  creator::task_creator_config _task_creator_config;
  /// Query admission limit (`sirius.max_concurrent_queries`).
  int _max_concurrent_queries{1};
  exec::thread_pool_config _gpu_pipeline_executor_config{
    .num_threads = exec::default_gpu_pipeline_num_threads, .thread_name_prefix = "gpu_pipeline"};
  exec::downgrade_executor_config _downgrade_executor_config;
  operator_params _operator_params;
};

/// Validated configuration intent. Construction and parsing never discover hardware.
/// Resolution produces a separate value and leaves the specification unchanged.
class parsed_sirius_config {
 public:
  parsed_sirius_config();
  /// The YAML file at @p path, which holds one document. @throws configuration_input_error naming
  /// @p path when it cannot be read, is not well-formed YAML, or a value or a rule fails.
  static parsed_sirius_config from_file(const std::filesystem::path& path);
  /// A document yaml-cpp has loaded; errors name @p source_path when given.
  static parsed_sirius_config from_node(const YAML::Node& root,
                                        const std::filesystem::path& source_path = {});
  /// A document config::parse_yaml has read; errors name @p source_path when given.
  /// @throws configuration_input_error when a value or a rule fails.
  static parsed_sirius_config from_document(const config::node& document,
                                            const std::filesystem::path& source_path = {});
  /// The same intent from the typed user configuration: its user-defined values are read back, so
  /// fallbacks fill in the rest and every block's rules hold, also for a configuration built in
  /// code. @throws configuration_input_error when a value or a rule fails.
  static parsed_sirius_config from_user_config(const config::user_config& user);
  /// What the user configured, read back: the values the user defined, fallbacks for the rest.
  [[nodiscard]] const config::user_config& get_user_config() const noexcept;
  [[nodiscard]] const operator_params& get_operator_params() const noexcept;
  /// The `sirius.device_backend` name.
  [[nodiscard]] const std::string& get_device_backend() const noexcept;
  [[nodiscard]] sirius_config resolve(const accel::device_topology& topology) const;

 private:
  struct Impl;
  explicit parsed_sirius_config(std::shared_ptr<const Impl> impl);
  /// from_user_config, naming @p source_path in resolution errors.
  static parsed_sirius_config from_user_config(const config::user_config& user,
                                               const std::filesystem::path& source_path);
  std::shared_ptr<const Impl> impl_;
};

/**
 * @brief Resolve what the user configured against this machine: memory spaces for the selected
 * devices and the NUMA nodes, hardware-derived defaults for every value the user left unset
 * (thread counts, batch sizes), and the checks that need them.
 *
 * @throws configuration_input_error when the configuration cannot work on @p topology.
 */
[[nodiscard]] sirius_config create_sirius_config(const config::user_config& user,
                                                 const accel::device_topology& topology);

/**
 * @brief The user configuration that reproduces @p resolved: @p user's values and fallbacks, plus
 * every value resolution derived from the machine for an option @p user left unset (thread
 * counts, batch sizes, the device count, and
 * the initial host pools when every NUMA node got the same count). Resolving it again on the same
 * machine gives a configuration that runs with the same values.
 */
[[nodiscard]] config::user_config effective_user_config(const config::user_config& user,
                                                        const sirius_config& resolved);

/**
 * @brief The YAML text of the effective configuration of @p resolved, resolved from @p user:
 * effective_user_config with every value spelled out, behind a comment saying what the file is.
 * Developer-only settings the user did not define are left out unless @p developer; the rest
 * still resolves to the same values, since only fallbacks and values derived alike are left out.
 */
[[nodiscard]] std::string effective_config_text(const sirius_config& resolved,
                                                const config::user_config& user,
                                                bool developer);

/**
 * @brief Write effective_config_text (developer-only settings in developer mode only) to @p path:
 * creates the directory and replaces the file whole. @throws std::exception when it cannot be
 * written.
 */
void write_effective_config(const std::filesystem::path& path,
                            const sirius_config& resolved,
                            const config::user_config& user);

}  // namespace sirius
