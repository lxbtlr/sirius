# Direct embedders register the adapter's profiler functions through libsirius.
set_source_files_properties(
  "${CMAKE_CURRENT_SOURCE_DIR}/sirius_extension.cpp" TARGET_DIRECTORY
  sirius_objects
  PROPERTIES INCLUDE_DIRECTORIES
             "${CMAKE_CURRENT_SOURCE_DIR}/../sirius-duckdb/src/profiler")
target_sources(
  sirius_objects
  PRIVATE ../sirius-duckdb/src/profiler/profiler_functions.cpp
          config.cpp
          config_loading.cpp
          debug_utils.cpp
          pin_table.cpp
          sirius_config.cpp
          sirius_context.cpp
          sirius_engine.cpp
          sirius_extension.cpp
          sirius_interface.cpp
          sirius_sql_rewrite.cpp)

# [upmem-strip] add_subdirectory(compression)
add_subdirectory(config)
add_subdirectory(creator)
# [upmem-strip] add_subdirectory(cuda)
add_subdirectory(data)
add_subdirectory(downgrade)
add_subdirectory(event)
# [upmem-strip] add_subdirectory(exchange)
add_subdirectory(exec)
add_subdirectory(expression)
# [upmem-strip] add_subdirectory(expression_evaluator)
add_subdirectory(helper)
add_subdirectory(io)
# [upmem-strip] add_subdirectory(late_mat)
add_subdirectory(log)
# [upmem-strip] add_subdirectory(meld)
add_subdirectory(memory)
# [upmem-strip] add_subdirectory(object_store_scope)
add_subdirectory(op)
add_subdirectory(parallel)
add_subdirectory(pipeline)
add_subdirectory(planner)
# [upmem-strip] add_subdirectory(scan_manager)
add_subdirectory(telemetry)
add_subdirectory(transparent)
add_subdirectory(util)
# [upmem-strip] add_subdirectory(vss)
