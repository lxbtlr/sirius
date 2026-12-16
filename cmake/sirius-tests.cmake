find_package(Catch2 3 REQUIRED CONFIG)

add_executable(sirius_unittest ${TEST_SOURCES} src/sirius_extension_entry.cpp
                               test/cpp/utils/sirius_extension_loader.cpp)
# Export DuckDB's host API for third-party extensions.
set_target_properties(sirius_unittest PROPERTIES ENABLE_EXPORTS ON)
# Load Sirius in a DuckDB-only host to avoid a second embedded engine copy.
add_executable(sirius_extension_host test/cpp/utils/duckdb_extension_host.cpp)
target_link_libraries(sirius_extension_host PRIVATE Catch2::Catch2WithMain
                                                    sirius::duckdb_dependency)
sirius_link_duckdb_extensions(sirius_extension_host PRIVATE)
target_include_directories(sirius_extension_host
                           PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/test/cpp")
target_compile_definitions(
  sirius_extension_host
  PRIVATE SIRIUS_PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
set_target_properties(
  sirius_extension_host
  PROPERTIES ENABLE_EXPORTS ON
             CXX_SCAN_FOR_MODULES OFF
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/cpp")
add_dependencies(sirius_unittest sirius_extension_host)

if(VCPKG_BUILD)
  set_target_properties(sirius_unittest PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)
  target_include_directories(sirius_unittest BEFORE PRIVATE ${_VCPKG_INC})
endif()

# Prefer our Catch2 compatibility header over package-provided shims.
target_include_directories(
  sirius_unittest BEFORE
  PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/test/cpp>)

target_include_directories(
  sirius_unittest
  PRIVATE ${SIRIUS_DUCKDB_SOURCE_DIR}/test/include
          ${SIRIUS_DUCKDB_SOURCE_DIR}/third_party/catch
          $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
          $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>)

target_link_libraries(
  sirius_unittest
  sirius_core
  duckdb_static
  ZLIB::ZLIB
  Catch2::Catch2
  ${SIRIUS_CURL_TARGET}
  ${CMAKE_DL_LIBS})

sirius_link_duckdb_extensions(sirius_unittest)

# DuckDB unity builds emit strong symbols for static constexpr members that
# conflict with inline definitions from headers included in test files.
target_link_options(sirius_unittest PRIVATE
                    "LINKER:--allow-multiple-definition")

set_target_properties(
  sirius_unittest
  PROPERTIES CXX_SCAN_FOR_MODULES OFF
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/cpp")

target_compile_definitions(
  sirius_unittest
  PRIVATE
    $<BUILD_INTERFACE:SIRIUS_DEFAULT_LOG_DIR="${CMAKE_BINARY_DIR}/log">
    $<BUILD_INTERFACE:SIRIUS_UNITTEST_LOG_DIR="${CMAKE_CURRENT_BINARY_DIR}/test/cpp/log">
    $<BUILD_INTERFACE:SIRIUS_PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}">)
