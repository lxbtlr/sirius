set_target_properties(sirius_objects PROPERTIES POSITION_INDEPENDENT_CODE ON
                                                CXX_VISIBILITY_PRESET hidden)
# Only the sources that include this header recompile when the option changes.
if(SIRIUS_DISTRIBUTION_DEFAULTS)
  set(SIRIUS_DISTRIBUTION_DEFAULTS_VALUE true)
else()
  set(SIRIUS_DISTRIBUTION_DEFAULTS_VALUE false)
endif()
file(
  CONFIGURE
  OUTPUT
  "${CMAKE_CURRENT_BINARY_DIR}/generated/distribution_defaults.hpp"
  CONTENT
  [=[
#pragma once

namespace sirius {

/// Whether this is a released extension build (SIRIUS_DISTRIBUTION_DEFAULTS).
inline constexpr bool distribution_defaults = @SIRIUS_DISTRIBUTION_DEFAULTS_VALUE@;

}  // namespace sirius
]=]
  @ONLY)
target_include_directories(sirius_objects
                           PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
if(SIRIUS_DEVELOPER_MODE)
  target_compile_definitions(sirius_objects PRIVATE SIRIUS_DEVELOPER_MODE)
endif()

add_library(sirius_core STATIC $<TARGET_OBJECTS:sirius_objects> $<TARGET_OBJECTS:sirius_accel>)
set_target_properties(sirius_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(sirius_shared SHARED src/sirius_library_anchor.cpp
                                 $<TARGET_OBJECTS:sirius_objects> $<TARGET_OBJECTS:sirius_accel>)
foreach(_target sirius_core sirius_shared)
  target_sources(${_target} PRIVATE $<TARGET_OBJECTS:sirius_spdlog_sink>)
endforeach()

# Shared configuration for the engine targets
set(SIRIUS_CLANG_CXX_WARNING_OPTIONS -Wunreachable-code -Wimplicit-fallthrough
                                     -Wrange-loop-analysis -Wnull-dereference)

set(SIRIUS_LINK_LIBRARIES
    spdlog::spdlog
    yaml-cpp::yaml-cpp
    $<BUILD_INTERFACE:sirius::duckdb_dependency>
    OpenSSL::Crypto
    absl::any_invocable
    Threads::Threads)

foreach(_target sirius_objects sirius_core sirius_shared)
  set_target_properties(
    ${_target} PROPERTIES CXX_SCAN_FOR_MODULES OFF CXX_STANDARD 20
                          CXX_STANDARD_REQUIRED ON)
  target_compile_options(
    ${_target}
    PRIVATE
      "$<$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang>:${SIRIUS_CLANG_CXX_WARNING_OPTIONS}>"
  )

  # In the vcpkg build, vcpkg include dir must be searched before DuckDB's
  # bundled fmt (which uses duckdb_fmt namespace, incompatible with spdlog).
  # NO_SYSTEM_FROM_IMPORTED prevents -isystem/-I collapse by GCC; BEFORE ensures
  # vcpkg includes precede DuckDB's in the search order.
  if(VCPKG_BUILD)
    set_target_properties(${_target} PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)
    target_include_directories(${_target} BEFORE PRIVATE ${_VCPKG_INC})
  endif()

  target_include_directories(
    ${_target}
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
           $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>)

  target_link_libraries(${_target} PRIVATE ${SIRIUS_LINK_LIBRARIES})
endforeach()

# Internal tests include engine headers; installed consumers use the public API.
target_link_libraries(sirius_core
                      PUBLIC "$<BUILD_INTERFACE:${SIRIUS_LINK_LIBRARIES}>")

add_library(sirius::sirius ALIAS sirius_shared)
set_target_properties(
  sirius_shared
  PROPERTIES OUTPUT_NAME sirius
             EXPORT_NAME sirius
             VERSION "${PROJECT_VERSION}"
             SOVERSION 0
             INSTALL_RPATH "$ORIGIN"
             INSTALL_REMOVE_ENVIRONMENT_RPATH ON)

# Keep the embedded DuckDB private when the host exposes another DuckDB
# globally.
foreach(target duckdb_static core_functions_extension parquet_extension)
  target_link_options(sirius_shared PRIVATE
                      "LINKER:--exclude-libs,$<TARGET_FILE_NAME:${target}>")
endforeach()

# Discard unused sections pulled in by whole archives.
target_link_options(sirius_shared PRIVATE "LINKER:--gc-sections"
                    "LINKER:--allow-multiple-definition")

if(NOT SIRIUS_BUILD_SHARED)
  set_target_properties(sirius_shared PROPERTIES EXCLUDE_FROM_ALL ON)
endif()
add_custom_target(sirius_library ALL)
if(SIRIUS_BUILD_SHARED)
  add_dependencies(sirius_library sirius_shared)
endif()
