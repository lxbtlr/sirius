target_sources(
  sirius_objects
  PRIVATE parquet_helpers.cpp
          path_utils.cpp
          scoped_object_store_configs.cpp
          )  # [upmem-strip] removed sources: s3/sirius_httpfs.cpp
