# =============================================================================
# Copyright 2026, Sirius Contributors.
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

# Third-party code compiled into the Sirius library from this source tree.
# Dependencies found as packages carry their own notices, and sirius-duckdb adds
# DuckDB's from the host DuckDB tree.
include("${CMAKE_CURRENT_LIST_DIR}/sirius-third-party-component.cmake")
if(POLICY CMP0174)
  cmake_policy(SET CMP0174 NEW)
endif()

set(SIRIUS_THIRD_PARTY_BINARY_DIR "${CMAKE_BINARY_DIR}/third_party")
set(SIRIUS_THIRD_PARTY_INSTALL_DIR
    "${CMAKE_INSTALL_DATADIR}/sirius/third_party")

file(REMOVE_RECURSE "${SIRIUS_THIRD_PARTY_BINARY_DIR}")

# The accel layer and the exec primitives are derived from cuCascade.
sirius_third_party_component(
  "${SIRIUS_THIRD_PARTY_BINARY_DIR}/cuCascade"
  NAME
  "cuCascade"
  VERSION
  "d52e9b2d3908"
  LICENSE
  "Apache-2.0"
  HOMEPAGE
  "https://github.com/NVIDIA/cuCascade"
  FILES
  "${PROJECT_SOURCE_DIR}/licenses/cuCascade/LICENSE.md")

# Replace, not merge, so components dropped since the last install disappear.
cmake_path(ABSOLUTE_PATH SIRIUS_THIRD_PARTY_INSTALL_DIR BASE_DIRECTORY
           "\${CMAKE_INSTALL_PREFIX}" OUTPUT_VARIABLE third_party_install_path)
install(
  CODE "file(REMOVE_RECURSE \"\$ENV{DESTDIR}${third_party_install_path}\")"
  COMPONENT sirius_library)
install(
  DIRECTORY "${SIRIUS_THIRD_PARTY_BINARY_DIR}/"
  DESTINATION "${SIRIUS_THIRD_PARTY_INSTALL_DIR}"
  COMPONENT sirius_library)
