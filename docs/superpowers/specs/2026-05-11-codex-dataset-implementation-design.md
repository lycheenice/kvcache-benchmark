# Codex 数据集性能测试实现设计

**Date:** 2026-05-11
**Status:** Design
**Supplements:** `docs/superpowers/specs/2026-05-11-mooncake-store-validation-design.md`

本文档补充 Validation Plan Spec 中未细化的实现细节，聚焦三个核心缺口：
1. 模型自适应的数据预处理
2. 修正后的指标采集（Prometheus label 名称 + 日志间隔）
3. 端到端数据流

---

## 1. 模型自适应截断策略

### 1.1 模型 Profile 系统

不同模型有不同的 `max_position_embeddings`，硬编码截断上限不可维护。设计两级参数解析：

**L1: 预定义 Profile** (`config/model_profiles.json`):

```json
{
  "Qwen3-8B": {
    "max_position_embeddings": 40960,
    "reserved_for_output": 4096,
    "max_input_tokens": 36864,
    "tokenizer_path": "/mnt/afs/models/Qwen/Qwen3-8B",
    "truncation_mode": "keep_recent",
    "min_turns": 3
  },
  "Qwen3-32B": {
    "max_position_embeddings": 131072,
    "reserved_for_output": 8192,
    "max_input_tokens": 122880,
    "tokenizer_path": "/mnt/afs/models/Qwen/Qwen3-32B",
    "truncation_mode": "keep_recent",
    "min_turns": 5
  }
}
```

**L2: 自动推导** — 当 `--model-path` 指定的模型不在 profile 中时，从 `config.json` 读取 `max_position_embeddings`，按以下规则推导：

| 参数 | 推导规则 |
|------|---------|
| `reserved_for_output` | `max(2048, max_position_embeddings * 0.1)` |
| `max_input_tokens` | `max_position_embeddings - reserved_for_output` |
| `truncation_mode` | `"keep_recent"` (默认) |
| `min_turns` | 3 |

### 1.2 三种截断模式

**MODE A: `keep_recent`** (默认，适合 agentic workload)

从后往前累加 token 数，保留末尾的 N 轮。保证至少保留第一轮 (system prompt + task description)。若单条 user message 超过 `max_input_tokens`：截取头 512 + 尾 `(max_input_tokens - 512)` tokens 拼接。

```
伪代码:
  total = 0
  kept = []
  for msg in reversed(messages):
      n = tokenize(msg.content)
      if total + n > max_input_tokens and len(kept) >= min_turns * 2:
          break
      kept.insert(0, msg)
      total += n
  # Always keep first message (shared system prompt)
  if messages[0] not in kept:
      kept[0] = messages[0]  # replace first kept with first original
  return kept
```

**MODE B: `keep_bookends`** (适合前缀缓存测试)

始终保留 first turn + last 2 turns，中间部分从后往前尽可能保留。保证共享前缀始终在上下文中。

**MODE C: `strict_pair`** (与现有 `prepare_swebench_dataset.py` 一致)

从前往后累加，在完整 user+assistant pair 边界截断。用于与 002 benchmark 结果对比。

### 1.3 截断效果对比

以 Qwen3-8B 为例（`max_input_tokens=36864`），处理一条原始 130K token 的 trial：

| 模式 | 保留内容 | 保留 token | 丢失的轮次 | 适用场景 |
|------|---------|-----------|-----------|---------|
| `keep_recent` | 最近 ~20 轮 | 36,864 | 早期 exploration | Agent 长上下文迭代 |
| `keep_bookends` | 首轮 + 最近 2 轮 + 中间 | 36,864 | 部分中间轮次 | 前缀缓存命中测试 |
| `strict_pair` | 前 ~12 轮 (完整 pair) | ~36,000 | 全部后期 iteration | 与 002 结果可对比 |

---

## 2. 数据预处理脚本

### 2.1 `prepare_codex_dataset.py`

**输入**: `codex_swebenchpro.json` (610 条 trial, Codex agent trace)  
**输出**: `codex_swebench_{N}trials.json` (ShareGPT 格式，可直接传入 `benchmark_serving_multi_turn.py`)

**命令行接口**:

```bash
# 使用预定义模型 profile
python prepare_codex_dataset.py \
    --input data/codex_swebenchpro_traces/codex_swebenchpro.json \
    --output codex_swebench_100trials.json \
    --model Qwen3-8B \
    --max-trials 100 \
    --subset random \
    --seed 42

# 显式覆盖截断参数
python prepare_codex_dataset.py \
    --input data/codex_swebenchpro_traces/codex_swebenchpro.json \
    --output codex_swebench_100trials_long.json \
    --model Qwen3-8B \
    --max-input-tokens 20480 \
    --truncation-mode keep_bookends

# 自动推导 (任意模型)
python prepare_codex_dataset.py \
    --model-path /mnt/afs/models/Meta/Llama-3.1-70B \
    --input data/codex_swebenchpro_traces/codex_swebenchpro.json \
    --output codex_llama_50trials.json
```

**核心转换算法**:

```
Codex trace 结构:
  conversations[i] = [
    {from: "human", value: "<system prompt + task desc>"},    ← Turn 0
    {from: "gpt",   value: "Lorem ipsum..."},                 ← 占位
    {from: "human", value: "Command: ... Output: ..."},       ← Turn 2: 工具结果
    {from: "gpt",   value: "Lorem ipsum..."},                 ← 占位
    ...
  ]

        ↓ 转换

ShareGPT 格式:
  {
    "id": "SWEBENCH_0001",
    "messages": [
      {"role": "system", "content": "<system prompt 部分, ~11.5K tokens>"},
      {"role": "user", "content": "<任务描述: ## Title ... ## Description ...>"},
      {"role": "assistant", "content": "..."},                   ← lorem ipsum 占位
      {"role": "user", "content": "<Command output from Turn 2>"},
      {"role": "assistant", "content": "..."},                   ← lorem ipsum 占位
      ...
    ]
  }
```

**关键处理细节**:

1. **System prompt 提取**: Turn 0 的 `value` 包含 `<permissions_instructions>`, `<skills_instructions>`, `<environment_context>` 和任务描述 (`## Title` 及之后)。将前三个 XML 块提取为 `role: "system"`，剩余部分作为第一条 `role: "user"`。

2. **Lorem ipsum 处理**: 全部 GPT 响应都是 lorem ipsum 占位文本。保留作为 `role: "assistant"` 消息，因为 `benchmark_serving_multi_turn.py` 在运行时会用模型真实输出覆盖这些占位内容。**不需要额外处理** — benchmark 的 `--verify-output` 模式可跳过（因为参考输出是 lorem ipsum）。

3. **"Plan updated" 消息**: 841 条 human turn 内容为 "Plan updated" 或 "Plan updated\nLorem ipsum..."。作为 `role: "user"` 保留，但添加 `--filter-plan-updates` 选项允许过滤。

4. **验证**: 转换后验证 user/assistant 严格交替（以 user 开头）、无空消息、每 conversation ≥ `min_turns` 轮。

5. **子集选取**: 默认随机选 N 条（`seed=42`），支持 `--subset longest`（取轮次最多的）和 `--subset repo <name>`（按 repo 筛选，需从 Turn 0 解析 repo 名）。

### 2.2 与已有脚本的关系

| 脚本 | 位置 | 用途 | 本设计中的处理 |
|------|------|------|--------------|
| `benchmarks/002-swebench-real/prepare_swebench_dataset.py` | 002 benchmark | Codex → ShareGPT 转换 + `strict_pair` 截断 | 保留作为参考，新模式可替代其 `strict_pair` 行为 |
| `benchmarks/001-mooncake-store-repro/generate_dataset.py` | 001 benchmark | 合成数据生成 | 抽取公共 tokenizer 工具函数，避免重复代码 |

---

## 3. 指标采集脚本

### 3.1 Prometheus 指标标签名修正

探索确认了实际 Prometheus 注册的 operation label 值，与 Validation Plan Spec 中的名称不同：

| Spec 中名称 | 实际 Prometheus label | 语义 | 调用位置 |
|------------|----------------------|------|---------|
| `batch_is_exist` | `save_exists` | 存储前 dedup 检查 | `KVCacheStoreSendingThread._handle_request():414` |
| `batch_is_exist` | `lookup_exists` | 前缀查询 | `MooncakeStoreWorker.lookup():1105` |
| `batch_get_into` | `load_get` | 从 Store 加载 KV cache | `KVCacheStoreRecvingThread._handle_request():656` |
| `batch_put` | `save_put` | 写入 Store | `KVCacheStoreSendingThread._handle_request():486` |

注意 `batch_is_exist` 拆成了两个独立 operation，分别用于写路径去重和读路径前缀查询，需要分别采集。

**修正后的派生指标公式**:

```python
# 读取 Prometheus counter delta (本次 scrape - 上次 scrape)
store_prefix_lookup  = counter["lookup_exists"]["ok"]      # 前缀查找总次数
store_load_count     = counter["load_get"]["ok"]            # 实际加载次数
store_load_bytes     = counter_bytes["load_get"]["ok"]      # 加载字节数
store_save_count     = counter["save_put"]["ok"]            # 存储次数
store_save_bytes     = counter_bytes["save_put"]["ok"]      # 存储字节数
store_dedup_count    = counter["save_exists"]["ok"]         # 去重检查次数
store_load_failed    = counter["load_get"]["error"]         # 加载失败次数

# 派生指标
store_hit_rate       = store_load_count / store_prefix_lookup   # 查询命中后实际加载的比例
store_dedup_rate     = 1 - (store_save_count / store_dedup_count)  # 已存在不重复写入的比例
store_load_bandwidth = store_load_bytes / interval_seconds / 1e6   # MB/s
```

### 3.2 `scripts/scrape_metrics.py`

后台进程，在 benchmark 运行期间周期性抓取所有 vLLM 实例的 `/metrics` 端点。

**CLI**:
```bash
python scripts/scrape_metrics.py \
    --ports 8192,8193,8194,8195 \
    --interval 5 \
    --output metrics_snapshot.jsonl
```

**实现逻辑**:
```
1. 首次 scrape: 记录所有 Counter 的 baseline 值
2. 循环 (interval=5s):
   for each port:
     resp = requests.get(f"http://127.0.0.1:{port}/metrics")
     for line in resp.text:
       if line matches vllm:mooncake_store_operation_total{...}:
         parse model_name, engine, operation, status, value
         compute delta = value - baseline[port][operation][status]
         baseline[port][operation][status] = value
       if line matches vllm:mooncake_store_operation_bytes_total{...}:
         same delta logic
       if line matches vllm:mooncake_store_operation_time_seconds_bucket{...}:
         accumulate histogram buckets
   write JSONL: {ts, port, counters: {op: {status: delta}}, histograms: {op: {le: cum_count}}}
3. 收到 SIGTERM: 最后一次 scrape → 写入 → 退出
```

**输出格式** (JSONL):
```json
{"ts": 1715432001.5, "port": "8192", "counters": {"lookup_exists": {"ok": 34, "error": 0}, "load_get": {"ok": 28, "error": 0}, "save_put": {"ok": 6, "error": 0, "partial_failure": 0}, "save_exists": {"ok": 34, "error": 0}}, "bytes": {"load_get": {"ok": 1234567890}, "save_put": {"ok": 234567890}}, "histograms": {"load_get": {"0.001": 0, "0.005": 2, "0.01": 10, ...}}}
```

### 3.3 `scripts/parse_kv_transfer_logs.py`

**日志间隔修正**: Spec 写 5s，实际默认 10s（`VLLM_LOG_STATS_INTERVAL` 控制）。

**CLI**:
```bash
python scripts/parse_kv_transfer_logs.py \
    --logs logs/vllm_inst*.log \
    --output kv_transfer_timeseries.csv
```

**解析逻辑**:
```
pattern = r'KV Transfer metrics: (.+)'
field_pat = r'(\w+)_(count|avg_ms|p90_ms|total_keys|total_bytes|failed_keys|error_count)=([0-9.]+)'

for each log file:
  port = extract port from filename or log content
  for each line matching pattern:
    ts = parse timestamp
    for each field matching field_pat:
      operation, metric, value = groups
      write CSV: ts, port, operation, metric, value
```

**输出 CSV schema**:
```
timestamp,port,operation,metric,value
1715432001.5,8192,save_exists,count,12
1715432001.5,8192,save_exists,avg_ms,0.651
1715432001.5,8192,save_exists,p90_ms,2.003
1715432001.5,8192,save_put,total_bytes,8870952960
...
```

---

## 4. 端到端数据流

### 4.1 整体流程图

```
┌─────────────────────────────────────────────────────────────────────┐
│                        PREPARATION                                   │
├─────────────────────────────────────────────────────────────────────┤
│  codex_swebenchpro.json (610 trials, 218MB)                          │
│         │                                                            │
│         ▼                                                            │
│  prepare_codex_dataset.py ── config/model_profiles.json              │
│         │                                                            │
│         ▼                                                            │
│  codex_swebench_{N}trials.json (ShareGPT format)                     │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        BENCHMARK (per run)                           │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  run_phase{N}.sh                                                    │
│  ┌──────────────────────────────────────────────────────────┐      │
│  │ 1. start_mooncake_master.sh                               │      │
│  │ 2. start N × vLLM instances                               │      │
│  │    → logs/vllm_inst{N}.log                                │      │
│  │    → GET :{port}/metrics                                  │      │
│  │ 3. start round_robin_proxy.py (port 8190)                 │      │
│  │ 4. start scrape_metrics.py (background)                   │      │
│  │    python scripts/scrape_metrics.py \                     │      │
│  │      --ports 8192,... --interval 5 \                      │      │
│  │      --output metrics_snapshot.jsonl &                    │      │
│  │ 5. run benchmark_serving_multi_turn.py                    │      │
│  │    --input-file codex_swebench_{N}trials.json \           │      │
│  │    --backend openai \                                     │      │
│  │    --base-url http://127.0.0.1:8190/v1 \                 │      │
│  │    --model Qwen3-8B \                                     │      │
│  │    --num-clients 30 \                                     │      │
│  │    --max-turns 0 \          # 0 = 播放全部轮次             │      │
│  │    --stats-json-output phase{N}_{run}_stats.json          │      │
│  │ 6. kill scrape_metrics                                    │      │
│  │ 7. stop proxy, vLLM, mooncake master                      │      │
│  └──────────────────────────────────────────────────────────┘      │
│                                                                     │
│  Outputs per run:                                                    │
│  ├── phase{N}_{run}_stats.json       (端到端指标)                    │
│  ├── metrics_snapshot.jsonl          (Prometheus 时序)              │
│  └── logs/vllm_inst*.log             (KV Transfer 日志行)           │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        ANALYSIS                                      │
├─────────────────────────────────────────────────────────────────────┤
│  parse_kv_transfer_logs.py → kv_transfer_timeseries.csv              │
│                                                                     │
│  analyze_phase{N}.py:                                                │
│    ├── phase{N}_stats.json → TTFT/throughput/cached_percent         │
│    ├── metrics_snapshot.jsonl → store_hit_rate 时序, per-instance   │
│    └── kv_transfer_timeseries.csv → per-window 延迟, 跨实例分布     │
│                                                                     │
│  analyze_all.py → report.md (跨 Phase 汇总)                          │
└─────────────────────────────────────────────────────────────────────┘
```

### 4.2 文件流转关系

| 步骤 | 输入 | 脚本 | 输出 | 消费者 |
|------|------|------|------|--------|
| 数据准备 | `codex_swebenchpro.json` | `prepare_codex_dataset.py` | `codex_swebench_{N}trials.json` | benchmark |
| Phase1 数据 | (无) | `generate_prefix_dataset.py` | `phase1_dataset_{A,B,C}.json` | benchmark |
| 指标采集 | `GET /metrics` | `scrape_metrics.py` | `metrics_snapshot.jsonl` | analyze |
| 日志解析 | `logs/vllm_inst*.log` | `parse_kv_transfer_logs.py` | `kv_transfer_timeseries.csv` | analyze |
| Benchmark | `*trials.json` | `benchmark_serving_multi_turn.py` | `*_stats.json` | analyze |
| Phase 分析 | 上述 3 种输出 | `analyze_phase{N}.py` | charts + tables | report |
| 汇总报告 | 所有 Phase 结果 | `analyze_all.py` | `report.md` | 最终交付 |

### 4.3 关键边界条件

- **Lorem ipsum 不干扰 benchmark**: `benchmark_serving_multi_turn.py` 在每轮会用模型真实输出覆盖 assistant content，lorem ipsum 仅作为初始占位。`--verify-output` 模式不可用（参考输出是 lorem ipsum），应关闭。
- **Garbage collection between runs**: 每次 Mooncake run 后需 `kill -9` mooncake_master + 清理共享内存段（`ipcrm`），确保下个 run 从冷启动开始。
- **GPU memory cleanup**: `nvidia-smi --query-compute-apps=pid` 检查是否有孤儿进程占用 GPU 显存。
- **RDMA device check**: 运行前 `ibstat mlx5_0` 确认 RDMA 设备正常。

---

## 5. 文件结构

本设计的实现产出物将与 Validation Plan Spec 的文件结构合并：

```
benchmarks/004-validation/
├── README.md
├── prepare_codex_dataset.py            # 新增：本文档第 2 节设计
├── config/
│   └── model_profiles.json             # 新增：本文档第 1 节设计
├── phase1_store_hit_rate/
│   ├── run_phase1.sh
│   ├── generate_prefix_dataset.py
│   └── analyze_phase1.py
├── phase2_memory_pressure/
│   ├── run_phase2.sh
│   └── analyze_phase2.py
├── phase3_max_instances/
│   ├── run_phase3.sh
│   └── analyze_phase3.py
├── phase4_pd_ratios/
│   ├── run_phase4.sh
│   └── analyze_phase4.py
├── scripts/
│   ├── scrape_metrics.py               # 新增：本文档第 3.2 节设计
│   ├── parse_kv_transfer_logs.py       # 新增：本文档第 3.3 节设计
│   └── common.sh
├── data/                               # 生成的数据集和实验结果
├── analyze_all.py
└── report.md
```
