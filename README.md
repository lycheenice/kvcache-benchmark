# vLLM x Mooncake Store 复现环境

复现 [Serving Agentic Workloads at Scale with vLLM x Mooncake](https://vllm.ai/blog/mooncake-store) 博文中的分布式 KV Cache 池方案。

## 环境概览

| 组件 | 版本 |
|------|------|
| OS | Linux 5.15.0, x86_64 |
| Python | 3.12.3 |
| NVIDIA Driver | 570.148.08 / CUDA 12.9 |
| GPU | 8 × NVIDIA H200 (143 GB) |
| RDMA NIC | mlx5 (400 Gb/s NDR, RoCE) |
| PyTorch | 2.11.0+cu128 |
| vLLM | 0.1.dev1+ge444f6278 (feat/mooncake-store-int 分支) |
| Mooncake | 0.3.10.post2 |
| FlashInfer | 0.6.8.post1 |

## 目录结构

```
vllm_mooncake/
├── .venv/                                  # Python venv
├── config/
│   ├── mooncake_config.json                # Mooncake 客户端配置
│   └── mooncake_master.json                # Mooncake Master 服务配置
├── data/
│   └── codex_swebenchpro_traces/           # Codex/SWE-bench Pro agentic traces
│       ├── codex_swebenchpro.json          # 数据集 (209 MB, 610 条 traces)
│       └── README.md
├── Mooncake/                               # Mooncake 源码 (kvcache-ai/Mooncake)
├── vllm/                                   # vLLM 源码 (ivanium/vllm feat/mooncake-store-int)
│   └── scripts/mooncake/artifacts/         # 博文 benchmark 脚本
│       ├── README.md
│       ├── export_1p1d_env.sh
│       ├── launch_1p1d_slurm.sh
│       ├── start_1p1d_prefill.sh
│       ├── start_1p1d_decode.sh
│       ├── start_1p1d_router.sh
│       └── run_1p1d_load_test.sh
└── scripts/                                # 适配本机的启动脚本
    ├── setup_env.sh
    ├── start_master.sh
    └── start_1p1d_local.sh
```

## 环境搭建 (从头开始)

以下步骤记录了完整的搭建过程。已搭建完毕则跳过，直接进入 [运行方式](#运行方式)。

### 1. Clone 代码

```bash
cd /home/lychee/mycode/vllm_mooncake

# Mooncake 源码
git clone https://github.com/kvcache-ai/Mooncake.git

# vLLM (含 Mooncake Store connector + benchmark artifacts)
git clone --depth 1 --single-branch --branch feat/mooncake-store-int \
  https://github.com/ivanium/vllm.git vllm
```

### 2. 创建 venv 并安装依赖

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel packaging

# 安装 Mooncake (预编译 wheel，含 .so 文件)
pip install mooncake-transfer-engine

# 安装 PyTorch (注意选择与驱动兼容的 CUDA 版本)
# 驱动 570.148.08 支持 CUDA 12.9，使用 cu128
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 torchaudio==2.11.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128

# 编译安装 vLLM (耗时约 20-40 分钟)
cd vllm
pip install -e .
cd ..
```

> **CUDA 版本说明**: 若驱动支持 CUDA 13.0+ (如 GB200)，使用默认的 `cu130`:
> ```bash
> pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0
> ```
> 可通过 `nvidia-smi` 查看驱动支持的 CUDA 版本。

### 3. 下载数据集

```bash
pip install huggingface_hub
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    'Inferact/codex_swebenchpro_traces',
    repo_type='dataset',
    local_dir='data/codex_swebenchpro_traces',
)
"
```

### 4. 配置 Mooncake Store

创建 `config/mooncake_config.json` (客户端配置):

```json
{
    "local_hostname": "<本机 IP>",
    "metadata_server": "<Master IP>:50051",
    "global_segment_size": 3355443200,
    "local_buffer_size": 1073741824,
    "protocol": "rdma",
    "device_name": "auto-discovery",
    "master_server_address": "<Master IP>:50051"
}
```

> 若无 RDMA 设备，将 `protocol` 改为 `"tcp"`，`device_name` 留空。

创建 `config/mooncake_master.json` (Master 配置):

```json
{
    "rpc_port": 50051,
    "rpc_address": "0.0.0.0",
    "cluster_id": "mooncake_cluster",
    "memory_allocator": "offset",
    "client_live_ttl_sec": 60
}
```

### 5. 验证安装

```bash
source .venv/bin/activate
python -c "
import torch, vllm
print(f'PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')
print(f'vLLM {vllm.__version__}')
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_store_connector import MooncakeStoreConnector
print('MooncakeStoreConnector: OK')
"
```

## 运行方式

### 方式一：单节点验证

适合在单机上验证 Mooncake Store 功能。

**Step 1 — 设置环境变量**

```bash
source scripts/setup_env.sh
```

**Step 2 — 启动 Mooncake Store Master**

```bash
bash scripts/start_master.sh
```

**Step 3 — 启动 vLLM (单节点, TP4)**

```bash
# 另开终端
source scripts/setup_env.sh
bash scripts/start_1p1d_local.sh both
```

该模式以 TP4 运行 vLLM，同时启用 MooncakeStoreConnector 做 KV cache offload。
启动后可通过 `http://localhost:8000` 发送推理请求。

**Step 4 — 发送测试请求**

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nvidia/Kimi-K2.5-NVFP4",
    "prompt": "Hello, world!",
    "max_tokens": 32
  }'
```

### 方式二：1P1D Benchmark (完整复现, 需多节点集群)

复现博文中的 Prefill-Decode 分离 + Mooncake Store 分布式 KV Cache 池 benchmark。

**集群要求**: 3 节点 Slurm 集群，每节点 ≥ 4 GPU (博文使用 12 × GB200)。

**Step 1 — 准备模型**

```bash
# 预下载 Kimi-K2.5-NVFP4 模型到 HF_HOME 目录
export HF_HOME=/home/${USER}/hf-models
huggingface-cli download nvidia/Kimi-K2.5-NVFP4
```

**Step 2 — 配置 mooncake_config.json**

在每个节点放置 Mooncake 配置文件，指向 Master 节点地址:

```bash
export MOONCAKE_CONFIG_PATH="$(pwd)/mooncake_config.json"
```

**Step 3 — 设置环境变量**

```bash
source vllm/scripts/mooncake/artifacts/export_1p1d_env.sh
```

根据实际情况修改以下变量:

```bash
export VLLM_REPO=/home/${USER}/vllm_mooncake/vllm
export VLLM_BENCH_REPO=/home/${USER}/vllm_mooncake/vllm
export ROUTER_REPO=/home/${USER}/router   # 需额外 clone vllm-router
export HF_HOME=/home/${USER}/hf-models
export HF_HUB_OFFLINE=true
export MOONCAKE_CONFIG_PATH=<path to mooncake_config.json>
```

**Step 4 — 通过 Slurm 启动 P/D**

```bash
cd vllm/scripts/mooncake/artifacts

# 默认参数: 3 节点, 每节点 4 GPU
bash launch_1p1d_slurm.sh

# 自定义参数
TOTAL_NODES=3 GPUS_PER_NODE=4 TIME_LIMIT=3:00:00 bash launch_1p1d_slurm.sh
```

该脚本会:
- 节点 0: 启动 Prefill 实例 (TP4)
- 节点 1-2: 启动 Decode 实例 (DP8 + EP, 每 2 节点 × 4 GPU)
- 将节点信息写入 `${LOG_DIR}/nodes.env`

**Step 5 — 启动 Router**

```bash
# 在 Prefill 节点上另开终端
export LOG_DIR=logs/<run-dir>
bash start_1p1d_router.sh
```

Router 默认监听 `0.0.0.0:8100`，使用 round-robin 策略分发请求。

**Step 6 — 运行 Load Test**

```bash
# 在 Router 节点上另开终端
export LOG_DIR=logs/<run-dir>
bash run_1p1d_load_test.sh

# 小规模 smoke test
NUM_PROMPTS=2 MAX_CONCURRENCY=2 bash run_1p1d_load_test.sh
```

Load test 参数说明:

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `NUM_PROMPTS` | 75 | 并发会话数 |
| `MAX_CONCURRENCY` | 75 | 最大并发 |
| `MULTI_TURN_NUM_TURNS` | 30 | 每会话轮次 |
| `RANDOM_PREFIX_LEN` | 20000 | 公共前缀长度 (tokens) |
| `RANDOM_INPUT_LEN` | 10000 | 首轮输入长度 |
| `PER_TURN_INPUT_LEN` | 2048 | 每轮新增输入 |
| `LIMIT_MIN_TOKENS` | 900 | 每轮最小输出 |
| `LIMIT_MAX_TOKENS` | 900 | 每轮最大输出 |

Load test 结果写入 `${LOG_DIR}/perf/`:
- `multi_turn_random.json` — 生成的请求数据集
- `multi_turn_stats.json` — 性能统计结果
- `load_test.log` — 运行日志

**Step 7 — 查看结果与停止**

```bash
# 查看性能结果
cat ${LOG_DIR}/perf/multi_turn_stats.json

# 停止 P/D (取消 Slurm job)
scancel <jobid>

# 停止 Router (若在后台运行)
kill %1
```

## PD 分离与多实例测试 (单机, Qwen3-8B)

使用小模型 Qwen3-8B 在单机 2~4 卡上完成 Prefill-Decode 分离以及多实例 KV 共享测试。

### 前置条件

- Mooncake Store Master 已启动
- 模型路径: `/mnt/afs/models/Qwen/Qwen3-8B` (16 GB, 36 层, GQA)
- 配置文件: `config/mooncake_config_pd.json` (segment sizes 已缩小适配小模型)

### 目录结构

```
scripts/pd/
  env.sh               # 环境变量设置
  start_master.sh      # 启动 Mooncake Store Master
  start_prefill.sh     # 启动 Prefill 实例 (kv_both)
  start_decode.sh      # 启动 Decode 实例 (kv_consumer)
  start_both.sh        # 启动 "both" 实例 (kv_both, 用于多实例测试)
  start_pd.sh          # 一键启动 (支持 pd2/multi2/multi3 场景)
  simple_proxy.py      # PD 分离代理 (prefill→decode 自动路由)
  test_kv_share.py     # 测试 KV 共享 (对比 TTFT)
  test_pd_disagg.py    # 测试 PD 分离端到端
  test_multi_instance.py  # 测试多实例 KV 共享
```

### 方式一: 一键启动

```bash
# PD 分离 (2 GPU: Prefill GPU0 + Decode GPU1)
bash scripts/pd/start_pd.sh pd2

# 多实例 KV 共享 (2 GPU, 各为独立实例)
bash scripts/pd/start_pd.sh multi2

# 多实例 KV 共享 (3 GPU)
bash scripts/pd/start_pd.sh multi3
```

启动后按提示运行测试脚本。

### 方式二: 手动分步启动

**Step 1 — 启动 Master**

```bash
source scripts/pd/env.sh
bash scripts/pd/start_master.sh
```

**Step 2a — PD 分离 (2 GPU)**

```bash
# 终端 2: Prefill (GPU 0, port 8000)
source scripts/pd/env.sh
GPU_ID=0 bash scripts/pd/start_prefill.sh

# 终端 3: Decode (GPU 1, port 8001)
source scripts/pd/env.sh
GPU_ID=1 bash scripts/pd/start_decode.sh
```

**Step 2b — 多实例 KV 共享 (2 GPU)**

```bash
# 终端 2: Instance A (GPU 0)
source scripts/pd/env.sh
GPU_ID=0 PORT=8000 INSTANCE_ID=0 bash scripts/pd/start_both.sh

# 终端 3: Instance B (GPU 1)
source scripts/pd/env.sh
GPU_ID=1 PORT=8001 INSTANCE_ID=1 bash scripts/pd/start_both.sh
```

**Step 3 — 运行测试**

```bash
source scripts/pd/env.sh

# 测试 KV 共享 (手动: 先发 prefill, 再发 decode)
python scripts/pd/test_kv_share.py

# 测试 PD 分离 (通过代理)
python scripts/pd/simple_proxy.py --port 9000 &
python scripts/pd/test_pd_disagg.py --proxy-url http://localhost:9000

# 测试多实例 KV 共享
python scripts/pd/test_multi_instance.py --urls http://localhost:8000,http://localhost:8001
```

**手动 curl 测试**

```bash
# 1. 发送到 Prefill (存储 KV 到 Mooncake Store)
curl -s http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"/mnt/afs/models/Qwen/Qwen3-8B","prompt":"Hello, world!","max_tokens":1}'

# 2. 发送相同 prompt 到 Decode (从 Store 加载 KV)
curl -s http://localhost:8001/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"/mnt/afs/models/Qwen/Qwen3-8B","prompt":"Hello, world!","max_tokens":32}'
```

### 配置说明

| 参数 | Prefill | Decode | Both |
|------|---------|--------|------|
| kv_connector | MooncakeStoreConnector | MooncakeStoreConnector | MooncakeStoreConnector |
| kv_role | kv_both | kv_consumer | kv_both |
| block_size | 16 | 16 | 16 |
| max_model_len | 8192 | 8192 | 8192 |
| kv_cache_dtype | auto (bf16) | auto (bf16) | auto (bf16) |
| enforce_eager | yes | no | yes |
| TP | 1 | 1 | 1 |

### 日志与排障

- 实例日志: `/tmp/vllm_pd_logs/`
- 查看 KV 传输统计: vLLM 日志中的 `save_put_count` / `load_get_count`
- KV 命中判定: Instance B 的 TTFT 明显低于 Instance A (speedup > 1.5x)

## 参考链接

- 博文: https://vllm.ai/blog/mooncake-store
- vLLM PR #40900: https://github.com/vllm-project/vllm/pull/40900
- Benchmark 脚本: https://github.com/ivanium/vllm/tree/feat/mooncake-store-int/scripts/mooncake/artifacts
- Mooncake 仓库: https://github.com/kvcache-ai/Mooncake
- 数据集: https://huggingface.co/datasets/Inferact/codex_swebenchpro_traces
- 论文: https://arxiv.org/abs/2602.21548
