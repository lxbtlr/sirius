target_sources(
  sirius_objects
  PRIVATE  # [upmem-strip] removed sources: aggregate/aggregate_op_util.cpp
          partition/partition_exchange.cpp
          partition/consumer_partition_policy.cpp
          result/host_table_chunk_reader.cpp
          sirius_physical_column_data_scan.cpp
          sirius_physical_streaming_sink.cpp
          sirius_physical_streaming_source.cpp
          sirius_physical_concat.cpp
          sirius_physical_cte.cpp
          sirius_physical_empty_result.cpp
          sirius_physical_filter.cpp
          sirius_physical_gpu_values.cpp
          sirius_physical_grouped_aggregate.cpp
          sirius_physical_grouped_aggregate_merge.cpp
          plan_snapshot.cpp
          plan_walk.cpp
          sirius_physical_limit.cpp
          sirius_physical_operator.cpp
          sirius_physical_operator_type.cpp
          sirius_physical_partition.cpp
          sirius_physical_partition_consumer_operator.cpp
          sirius_physical_passthrough_sink.cpp
          sirius_physical_projection.cpp
          sirius_physical_replicate.cpp
          sirius_physical_result_collector.cpp
          pipeline_wake.cpp
          sirius_physical_table_scan.cpp
          sirius_physical_ungrouped_aggregate.cpp
          sirius_physical_union.cpp
          )  # [upmem-strip] removed sources: scan/equality_delete_mask.cu

# [upmem-strip] add_subdirectory(scan/arrow)
