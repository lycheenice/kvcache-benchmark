# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Repo Is

A reproduction environment for the [vLLM x Mooncake Store blog post](https://vllm.ai/blog/mooncake-store), which demonstrates a distributed KV cache pool for agentic workloads using Mooncake's `MooncakeDistributedStore` integrated into vLLM's `KVConnector` interface. The environment is set up on 8× NVIDIA H200 with RDMA, using Python venv.

The vLLM submodule (`vllm/`) is on the `feat/mooncake-store-int` branch from `ivanium/vllm`, which contains both the MooncakeStoreConnector implementation and benchmark artifact scripts. The upstream vLLM contribution policy in `vllm/AGENTS.md` applies when making changes to that subtree.

## Common Commands

### Environment Activation

```bash
source .venv/bin/activate
source scripts/setup_env.sh   # sets VLLM_REPO, MOONCAKE_CONFIG_PATH, MODEL, CUDA_HOME, etc.
```

### Running

```bash
# Single-node: start master + vLLM with MooncakeStoreConnector
bash scripts/start_master.sh          # starts Mooncake Store master on port 50051
bash scripts/start_1p1d_local.sh both # TP4 standalone with Mooncake Store

# Single-node roles (for understanding config, not for actual standalone use)
bash scripts/start_1p1d_local.sh prefill  # TP4, kv_role=kv_both
bash scripts/start_1p1d_local.sh decode   # DP4+EP, kv_role=kv_producer

# Full 1P1D benchmark (requires 3-node Slurm cluster)
cd vllm/scripts/mooncake/artifacts
source export_1p1d_env.sh
bash launch_1p1d_slurm.sh                 # submits sbatch on 3 nodes
bash start_1p1d_router.sh                 # starts vllm-router on router node
NUM_PROMPTS=2 MAX_CONCURRENCY=2 bash run_1p1d_load_test.sh  # smoke test
```

### Building vLLM (after C++/CUDA changes)

```bash
source .venv/bin/activate
cd vllm && pip install -e .
```

Full rebuild from clean: `rm -rf vllm/build vllm/.deps` before `pip install -e .`.

### Testing and Linting (vLLM subtree)

```bash
# Lint
cd vllm && pre-commit run --all-files

# Single test
.venv/bin/python -m pytest vllm/tests/<path>/test_file.py -v
```

## Architecture

### Two Mooncake Integration Paths

There are two distinct connectors in `vllm/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/`:

1. **`MooncakeConnector`** (`mooncake_connector.py`) — P2P direct transfer between prefill/decode instances using `mooncake.engine.TransferEngine`. Used for PD disaggregation only.

2. **`MooncakeStoreConnector`** (the blog focus, across multiple files) — Shared KV pool using `mooncake.store.MooncakeDistributedStore`. Both producer and consumer independently put/get blocks via hash-based keys (`PoolKey`), enabling prefix deduplication across instances.

### MooncakeStoreConnector Internals

```
MooncakeStoreConnector (facade, delegates by role)
  ├── MooncakeStoreScheduler (scheduler process)
  │     └── LookupKeyClient -- ZMQ RPC to worker's LookupKeyServer for prefix hit lookup
  └── MooncakeStoreWorker (worker process)
        ├── MooncakeDistributedStore (C++ via pybind11)
        ├── ChunkedTokenDatabase -- maps tokens → store keys/addresses
        ├── KVCacheStoreSendingThread / KVCacheStoreRecvingThread -- background I/O
        └── LookupKeyServer -- ZMQ server answering prefix queries from scheduler
```

Key data flow: scheduler queries prefix hits via ZMQ IPC → worker checks `store.batch_is_exist()` → on `get_finished()`, worker issues async `batch_put` (store) and `batch_get_into` (load) on background threads, overlapping with GPU compute.

### Key Source Files

| File | Role |
|------|------|
| `vllm/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_store_connector.py` | Facade entry point |
| `vllm/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_store_scheduler.py` | Scheduler-side prefix lookup and request tracking |
| `vllm/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_store_worker.py` | Worker-side: store integration, GPU buffer registration, background transfer threads |
| `vllm/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_store_data.py` | `PoolKey`, `ChunkedTokenDatabase`, `ReqMeta`, `RequestTracker`, `LoadSpec` |
| `vllm/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py` | Chains multiple connectors (e.g., NixlConnector + MooncakeStoreConnector) |
| `Mooncake/mooncake-wheel/mooncake/mooncake_config.py` | `MooncakeConfig` dataclass, loaded from `MOONCAKE_CONFIG_PATH` env var |
| `Mooncake/mooncake-wheel/mooncake/cli.py` | Launches `mooncake_master` binary |

### Configuration

- `config/mooncake_config.json` — Client config: `local_hostname`, `metadata_server`, `protocol` (rdma/tcp), `device_name`, segment sizes. Consumed by `MooncakeConfig.from_file()`.
- `config/mooncake_master.json` — Master server config: `rpc_port` (50051), eviction policy, `cluster_id`, memory allocator settings. Consumed by `python -m mooncake.cli`.
- `MOONCAKE_CONFIG_PATH` env var — points to client config. Set by `scripts/setup_env.sh`.

### MultiConnector for Full Benchmarks

The artifact benchmark scripts use `MultiConnector` combining two sub-connectors:
- **NixlConnector** — NVLink intra-node KV transfer between prefill and decode
- **MooncakeStoreConnector** — RDMA inter-node distributed KV pool

The decode instance uses `kv_role=kv_producer` (only writes to pool), while prefill uses `kv_role=kv_both` (reads from pool + forwards to decode via Nixl).

Both pass `enable_cross_layers_blocks: true` which registers a unified tensor spanning all layers as a single store segment via `register_cross_layers_kv_caches()`.

### Benchmark Script Chain

```
export_1p1d_env.sh → launch_1p1d_slurm.sh → {start_1p1d_prefill.sh, start_1p1d_decode.sh}
                                       → start_1p1d_router.sh (separate terminal)
                                       → run_1p1d_load_test.sh → {gen_random_multi_turn.py, benchmark_serving_multi_turn.py}
```

Results land in `${LOG_DIR}/perf/multi_turn_stats.json`.

## CUDA Version Compatibility

The NVIDIA driver (570.148.08) supports CUDA ≤ 12.9. PyTorch must use `cu128` build:
```bash
pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```
On GB200 with CUDA 13.0+ drivers, use the default `cu130` build instead.
