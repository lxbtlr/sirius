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

add_subdirectory(accel)
add_subdirectory(config)
add_subdirectory(creator)
add_subdirectory(data)
add_subdirectory(downgrade)
add_subdirectory(event)
add_subdirectory(exec)
add_subdirectory(expression)
add_subdirectory(helper)
add_subdirectory(io)
add_subdirectory(log)
add_subdirectory(op)
add_subdirectory(parallel)
add_subdirectory(pipeline)
add_subdirectory(planner)
add_subdirectory(transparent)
add_subdirectory(util)
