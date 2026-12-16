PROJ_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

DISABLE_SANITIZER ?= 1

SIRIUS_DUCKDB_LINKAGE ?= shared
# Scan verification resolves the DuckDB host's exported factories.
override EXT_FLAGS += -DEXPORT_DYNAMIC_SYMBOLS=ON -DSIRIUS_DUCKDB_LINKAGE=$(SIRIUS_DUCKDB_LINKAGE)
# Always passed, empty off the release commit, so a reused cache can't keep a stale version.
SIRIUS_DUCKDB_EXPLICIT_VERSION := $(if $(filter 8d78114e90a53823803660bf821f6073ac87da8c,$(shell git -C '$(PROJ_DIR)duckdb' rev-parse HEAD 2>/dev/null)),v2.0.1,)
override EXT_FLAGS += -DDUCKDB_EXPLICIT_VERSION=$(SIRIUS_DUCKDB_EXPLICIT_VERSION)
ifneq ($(strip $(SIRIUS_INSTALL_DIR)),)
override EXT_FLAGS += -Dsirius_ROOT='$(SIRIUS_INSTALL_DIR)'
endif

GEN ?= ninja

EXT_NAME=sirius
EXT_CONFIG=${PROJ_DIR}extension_config.cmake

include extension-ci-tools/makefiles/duckdb_extension.Makefile

# The upstream release target hardcodes build/release. Keep its flags and
# prerequisites, but allow the parent Sirius build to select an isolated root.
CMAKE ?= cmake
BUILD_DIR ?= build
.PHONY: sirius-release
sirius-release: ${EXTENSION_CONFIG_STEP}
	$(CMAKE) $(GENERATOR) $(BUILD_FLAGS) $(EXT_RELEASE_FLAGS) $(VCPKG_MANIFEST_FLAGS) \
		-DCMAKE_BUILD_TYPE=Release -S $(DUCKDB_SRCDIR) -B "$(BUILD_DIR)/release"
	$(CMAKE) --build "$(BUILD_DIR)/release" --config Release

.PHONY: configure_sirius_submodules
configure_ci: configure_sirius_submodules
configure_sirius_submodules:
	git -C '$(PROJ_DIR)..' submodule update --init -- duckdb
