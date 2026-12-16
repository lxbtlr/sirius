# =============================================================================
# Copyright 2025, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.
# =============================================================================

cmake_minimum_required(VERSION 3.30.4 FATAL_ERROR)

project(
  sirius
  VERSION 0.0.0
  LANGUAGES C CXX)

include(GNUInstallDirs)
option(SIRIUS_BUILD_SHARED "Build the shared Sirius library" ON)
option(SIRIUS_BUILD_TESTS "Build Sirius C++ tests" OFF)
option(
  SIRIUS_DISTRIBUTION_DEFAULTS
  "Default to DuckDB logging, no Quent telemetry and no distributed settings, for released extensions"
  OFF)
option(
  SIRIUS_DEVELOPER_MODE
  "Developer mode: the effective configuration Sirius writes includes developer-only settings"
  OFF)

if(VCPKG_BUILD)
  set(_VCPKG_INC "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/include")
endif()

include(cmake/sirius-duckdb-provider.cmake)

include(cmake/sirius-dependencies.cmake)

add_library(sirius_objects OBJECT)
add_subdirectory(src)

include(cmake/sirius-targets.cmake)

include(cmake/sirius-third-party.cmake)

include(cmake/sirius-install.cmake)

if(SIRIUS_BUILD_TESTS)
  include(cmake/sirius-test-sources.cmake)
  include(cmake/sirius-tests.cmake)
endif()
