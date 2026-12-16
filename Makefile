# =============================================================================
# Copyright 2025, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing permissions and limitations under
# the License.
# =============================================================================

CMAKE ?= cmake
# Build root; each configuration gets its own subdirectory. For example:
# make BUILD_DIR=build-clang clang-release
BUILD_DIR ?= build
# Preserve the historical wrapper location for the default build.
WRAPPER_BUILD_DIR ?= $(if $(filter build,$(BUILD_DIR)),sirius-duckdb/build,$(BUILD_DIR)/wrapper)
DUCKDB_DIR ?= duckdb
TEST_BUILD_TARGET ?= sirius_unittest
MAIN_BUILD_TARGETS ?= sirius_library

BUILD_TARGETS := $(MAIN_BUILD_TARGETS) $(TEST_BUILD_TARGET)

.PHONY: all sirius-duckdb release debug relwithdebinfo \
	clang-release clang-debug clang-relwithdebinfo clang-asan clang-tsan \
	test test_release test_debug test_relwithdebinfo clean list-presets

CMAKE_INPUTS := CMakePresets.json cmake/CMakePresets.json CMakeLists.txt $(wildcard cmake/*.cmake)

all: sirius-duckdb

check-duckdb-free: $(BUILD_DIR)/release/build.ninja
	$(CMAKE) --build "$(BUILD_DIR)/release" --target

sirius-duckdb: release
	$(CMAKE) --install "$(BUILD_DIR)/release" --prefix "$(abspath $(BUILD_DIR))/release/install" --component sirius_library
	$(MAKE) -C sirius-duckdb sirius-release SIRIUS_DUCKDB_LINKAGE=shared \
		BUILD_DIR="$(abspath $(WRAPPER_BUILD_DIR))" \
		SIRIUS_INSTALL_DIR="$(abspath $(BUILD_DIR))/release/install" \
		EXT_FLAGS="$(EXT_FLAGS) -DCMAKE_C_COMPILER_LAUNCHER=sccache -DCMAKE_CXX_COMPILER_LAUNCHER=sccache"

# Development tooling from the Nix dev shell; set SIRIUS_CMAKE_FLAGS= without it.
SIRIUS_CMAKE_FLAGS ?= -DCMAKE_C_COMPILER_LAUNCHER=sccache \
	-DCMAKE_CXX_COMPILER_LAUNCHER=sccache \
	-DCMAKE_LINKER_TYPE=MOLD

$(BUILD_DIR)/%/build.ninja: $(CMAKE_INPUTS)
	$(CMAKE) --preset $* -B "$(BUILD_DIR)/$*" -DSIRIUS_DUCKDB_SOURCE_DIR="$(abspath $(DUCKDB_DIR))" $(SIRIUS_CMAKE_FLAGS)

release: $(BUILD_DIR)/release/build.ninja
	$(CMAKE) --build "$(BUILD_DIR)/release" --target $(BUILD_TARGETS)

debug: $(BUILD_DIR)/debug/build.ninja
	$(CMAKE) --build "$(BUILD_DIR)/debug" --target $(BUILD_TARGETS)

reldebug: relwithdebinfo

debug-release: relwithdebinfo

relwithdebinfo: $(BUILD_DIR)/relwithdebinfo/build.ninja
	$(CMAKE) --build "$(BUILD_DIR)/relwithdebinfo" --preset relwithdebinfo --target $(BUILD_TARGETS)

clang-release: $(BUILD_DIR)/clang-release/build.ninja
	$(CMAKE) --build "$(BUILD_DIR)/clang-release" --target $(BUILD_TARGETS)

clang-debug: $(BUILD_DIR)/clang-debug/build.ninja
	$(CMAKE) --build "$(BUILD_DIR)/clang-debug" --target $(BUILD_TARGETS)

clang-relwithdebinfo: $(BUILD_DIR)/clang-relwithdebinfo/build.ninja
	$(CMAKE) --build "$(BUILD_DIR)/clang-relwithdebinfo" --target $(BUILD_TARGETS)

# AddressSanitizer build (RelWithDebInfo + clang). Run inside `nix develop` with
# llvm-symbolizer on PATH:
#   ASAN_OPTIONS="protect_shadow_gap=0:detect_leaks=0:halt_on_error=0:abort_on_error=1" \
#     ./build/clang-asan/test/cpp/sirius_unittest
clang-asan: $(BUILD_DIR)/clang-asan/build.ninja
	$(CMAKE) --build "$(BUILD_DIR)/clang-asan" --target $(BUILD_TARGETS)

# ThreadSanitizer build (RelWithDebInfo + clang). Run inside `nix develop` with
# llvm-symbolizer on PATH:
#   TSAN_OPTIONS="suppressions=$$PWD/tsan.supp:ignore_noninstrumented_modules=1:halt_on_error=0:history_size=7:detect_deadlocks=0" \
#     ./build/clang-tsan/test/cpp/sirius_unittest
clang-tsan: $(BUILD_DIR)/clang-tsan/build.ninja
	$(CMAKE) --build "$(BUILD_DIR)/clang-tsan" --target $(BUILD_TARGETS)

# The C++ unit tests run through scripts/run_unit_tests.py, as in CI. Pass options through
# UNITTEST_ARGS, e.g. `make test UNITTEST_ARGS="--steps shards -- --order rand"`.
RUN_UNIT_TESTS = python3 scripts/run_unit_tests.py

test: test_release

test_release: export SIRIUS_EXTENSION_PATH ?= $(abspath $(WRAPPER_BUILD_DIR))/release/extension/sirius/sirius.duckdb_extension
test_release: sirius-duckdb
	$(RUN_UNIT_TESTS) --build-dir "$(BUILD_DIR)/release" $(UNITTEST_ARGS)

test_debug: debug
	$(RUN_UNIT_TESTS) --build-dir "$(BUILD_DIR)/debug" $(UNITTEST_ARGS)

test_relwithdebinfo: relwithdebinfo
	$(RUN_UNIT_TESTS) --build-dir "$(BUILD_DIR)/relwithdebinfo" $(UNITTEST_ARGS)

clean:
	rm -rf "$(BUILD_DIR)" "$(WRAPPER_BUILD_DIR)"

list-presets:
	$(CMAKE) --list-presets

