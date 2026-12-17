# Sirius on UPMEM

A fork of [Sirius](https://github.com/sirius-db/sirius), the GPU-native SQL engine for DuckDB,
that keeps Sirius's programming and dispatch model and points it at UPMEM processing-in-memory
(PIM) instead of GPUs.

## The plan

Sirius loads as a DuckDB extension and intercepts plain SQL. It turns DuckDB's plan into its own
physical plan, splits that into pipelines, and dispatches pipeline tasks to one executor per
device. Data moves between DEVICE, HOST and DISK memory tiers under reservations, spilling when a
tier fills. Anything it cannot run falls back to DuckDB.

We keep all of that and replace the device underneath:

| Sirius (GPU) | This fork (UPMEM) |
| --- | --- |
| A device is a GPU | A device is a rank of 64 DPUs |
| DEVICE tier is GPU memory | DEVICE tier is the DPUs' MRAM |
| Operators run cuDF / CUDA kernels | Operators run DPU kernels |
| cuCascade manages memory and data | `sirius::accel`, in tree, behind a `device_backend` interface |

We get there in stages, each one additive:

| Stage | What | Status |
| --- | --- | --- |
| 0 | Strip the GPU backend. Sirius still intercepts and plans every query, then falls back to DuckDB | Done |
| 1 | An emulated backend: fake devices on host memory, with CPU reference kernels | Next |
| 2 | The UPMEM backend and the first DPU kernel, built and tested on the UPMEM machine | |
| 3 | Pin tables in MRAM, and more operators on the DPUs | |

## Quick Start

Everything builds with the Nix flake on a machine with no GPU and no UPMEM SDK:

```bash
git clone --no-recurse-submodules <this repo> sirius && cd sirius
git submodule update --init --depth=1 duckdb sirius-duckdb/duckdb sirius-duckdb/extension-ci-tools
nix develop -c make                # library, tests, extension and a DuckDB CLI
nix develop -c make test           # unit tests
scripts/upmem/stage0_check.sh      # the stage 0 checks
```

```sql
LOAD 'sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension';
SELECT * FROM sirius_device_info();    -- which backend, how many devices
SELECT * FROM sirius_fallback_log();   -- why each query went to DuckDB
```

<details>
<summary>Design notes and deviations from Sirius</summary>

- [Stage 0 architecture](upmem/README.md): the `accel` layer, memory tiers and device backend
- [Decisions](upmem/DECISIONS.md): choices made along the way, and where we differ from Sirius
- [Test triage](upmem/test-triage.md): which tests run, and which were removed and why
- [Super Sirius docs](super-sirius/README.md): the upstream GPU engine's design, for reference

</details>
