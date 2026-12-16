# The device-neutral memory and data layer: memory spaces, reservations, data batches,
# repositories and the device backends.
add_library(
  sirius_accel OBJECT
  data_batch.cpp
  device_backend.cpp
  host_block_pool.cpp
  host_table.cpp
  memory_space.cpp
  notification_channel.cpp
  representation_converter.cpp
  representations.cpp
  reservation_manager.cpp)
set_target_properties(
  sirius_accel
  PROPERTIES POSITION_INDEPENDENT_CODE ON
             CXX_VISIBILITY_PRESET hidden
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             CXX_SCAN_FOR_MODULES OFF)
target_include_directories(sirius_accel PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(sirius_accel PRIVATE sirius::duckdb_dependency)
target_sources(sirius_objects PRIVATE $<TARGET_OBJECTS:sirius_accel>)
