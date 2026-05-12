# Mooncake Store 单机8卡验证方案设计

**Date:** 2026-05-11
**Status:** Design — awaiting review
**Constraint:** 单机 8× NVIDIA H200 (143GB)，不改 vLLM/Mooncake 源码，GPU 按需从少到多规划

---

## 1. 背景与目标

### 1.1 要验证的博客声明

[vLLM x Mooncake Store 博客](https://vllm.ai/blog/mooncake-store) 在 Kimi-2.5 NVFP4 + GB200 节点 + PD 分离 (prefill TP4, decode DP8+EP) 配置下报告：

| 声明 | 数值 |
|------|------|
| TTFT 提升 | 46× (P50) |
| E2E 延迟提升 | 8.6× |
| 吞吐量提升 | 3.8× |
| Cache hit rate (使用 Store) | 92.2% |
| Cache hit rate (未使用 Store) | 1.7% |

核心因果链：Agentic 请求的历史前缀占绝大部分输入 token → Scheduler 查找 block hash 命中 Store → Worker 通过 RDMA 将 KV block 加载到本地 GPU cache → Prefill 仅处理新增 delta token → TTFT 大幅降低。

### 1.2 现有三组实验的结论与不足

#### 已验证

| 发现 | 来源 |
|------|------|
| RDMA 是必要条件 (TCP LEASE_EXPIRED 46% 错误率) | 001 |
| 多实例 Round-robin 下 Mooncake Store 方向性正确 (TTFT -9.4% ~ -17.5%) | 001, 003 |
| 收益随实例数增长 (2→4 inst: 1.10× → 1.16×) | 001 |
| 高并发放大收益 (10→30 conc: -5.1% → -17.5%) | 002, 003 |
| 长上下文压缩收益 (28K 输入时 prefill compute 主导) | 002 |
| PD 分离是最强 TTFT 优化 (PD 2P+2D: TTFT -90.4%)，但代价是 E2E 和 GPU 效率 | 003 |

#### 关键缺口

1. **未直接测量 Store 级 cache 命中率** — 所有指标均为端到端 (TTFT, throughput)，`approx_cached_percent` 在 baseline 和 Mooncake 下几乎一致，无法量化 Store 的增量贡献
2. **未制造显存压力** — H200 143GB + Qwen3-8B 16GB 权重，GPU KV cache 始终充足。博客 1.7% → 92.2% 的命中率跃迁需要 GPU 显存受限、频繁 eviction 的前提
3. **实例数最大仅 4** — 每实例仍处理 25% 请求，跨实例 miss 率上限 75%。8 实例可推到 87.5%
4. **未做受控的 cache 命中率因果实验** — 不知道 prefix_size → store_hit_rate → TTFT_reduction 的定量关系
5. **PD 未探索非对称 prefill/decode 比例** — 仅测试 1:1 和 2:2
6. **未测量跨对话 prefix 去重** — 博客的核心价值场景（所有对话共享 system prompt 但路由到不同实例）

### 1.3 本方案的设计原则

1. **不改源码，只写脚本** — 利用 vLLM 已有的 `/metrics` Prometheus 端点 (`vllm:mooncake_store_operation_total`, `vllm:mooncake_store_operation_keys_total`, `vllm:mooncake_store_operation_bytes_total`) 和 vLLM 日志中的 `KV Transfer metrics` 获取 Store 级指标
2. **GPU 由少到多** — 4 个 Phase 分别需要 2/4/6-8/4-5 GPU，可独立运行，方便插空
3. **每个 Phase 填补一个具体缺口** — 不重复已有实验，每个 Phase 回答一个明确问题
4. **可复现性** — 固定 random seed、固定数据集、脚本化全流程

---

## 2. 新增可观测性：无侵入的 Store 级指标采集

### 2.1 数据来源

不改源码前提下，从三个来源采集 Store 级指标：

**来源 1: Prometheus `/metrics` 端点**

vLLM 每个实例暴露 `/metrics`，MooncakeStoreConnector 注册以下 Prometheus metrics (见 `mooncake_store_metrics.py:114-155`)：

```
vllm:mooncake_store_operation_time_seconds{operation,status}  # Histogram
vllm:mooncake_store_operation_total{operation,status}          # Counter
vllm:mooncake_store_operation_keys_total{operation,status}     # Counter
vllm:mooncake_store_operation_bytes_total{operation,status}    # Counter
vllm:mooncake_store_operation_failed_keys_total{operation,status}  # Counter
```

其中 `operation` label 取值为实际调用的 Mooncake Store 方法名。**注意**: 确切的 operation label 值需在首次 dry-run 时通过抓取 `/metrics` 确认。预期值包括 `batch_is_exist`, `batch_put`, `batch_get_into` 等。通过这些 counter 可以计算：

```
store_lookup_count = mooncake_store_operation_total{operation="batch_is_exist"}
store_load_count   = mooncake_store_operation_total{operation="batch_get_into"}
store_put_count    = mooncake_store_operation_total{operation="batch_put"}
store_hit_rate     = store_load_count / store_lookup_count  (当 lookup 命中时才会 load)
store_load_bytes   = mooncake_store_operation_bytes_total{operation="batch_get_into"}
store_put_bytes    = mooncake_store_operation_bytes_total{operation="batch_put"}
```

> **风险提示**: `batch_is_exist` 在写入路径 (dedup 检查) 和读取路径 (查询是否存在) 都会被调用。`store_hit_rate` 公式假设 `batch_get_into` 仅在 `batch_is_exist` 返回命中后才执行，但实际调度逻辑可能不同。Phase 1 的第一步是 dry-run 抓取 `/metrics`，验证 label 值和操作间的逻辑关系，必要时调整派生指标公式。

**来源 2: vLLM 日志中的 `KV Transfer metrics`**

vLLM 每 5 秒打印一次聚合后的 KV Transfer 指标 (见 `metrics.py:93-103`)：

```
KV Transfer metrics: lookup_exists_count=X, lookup_exists_avg_ms=Y, load_get_count=Z, load_get_avg_ms=W, ...
```

解析这些日志行可以获取：
- 每 5s 时间窗口内的操作次数和延迟
- 时间序列级别的 hit rate 变化（观察 warmup 过程）
- 跨实例对比（不同实例的 store 负载分布）

**来源 3: benchmark stats JSON**

benchmark 输出的 `*_stats.json` 包含每条请求的 `ttft_ms`, `latency_ms`, `input_tokens`, `output_tokens`, `approx_cached_percent`。通过 `approx_cached_percent` 区分 GPU 本地 prefix cache 命中 vs 需要从 Store 加载的请求。

### 2.2 新增采集脚本

`scripts/scrape_metrics.py` — 后台进程，在 benchmark 运行期间周期性抓取所有 vLLM 实例的 `/metrics` 端点：

```
Usage:
  python scripts/scrape_metrics.py \
    --ports 8192,8193,8194,8195 \
    --interval 5 \
    --output metrics_snapshot.jsonl

Output (JSONL, one line per scrape):
  {"ts": 1715432001.5, "port": 8192, "metrics": {
    "mooncake_store_operation_total": {
      "batch_is_exist_ok": 1234,
      "batch_get_into_ok": 567,
      "batch_put_ok": 890
    },
    "mooncake_store_operation_bytes_total": {...},
    ...
  }}
```

`scripts/parse_kv_transfer_logs.py` — 后处理脚本，从 vLLM 日志中提取 `KV Transfer metrics` 行，生成时间序列 CSV。

### 2.3 可计算的派生指标

| 派生指标 | 计算公式 | 含义 |
|---------|---------|------|
| store_hit_rate | `batch_get_into_count / batch_is_exist_count` | Store 查询命中后实际加载的比例 |
| store_dedup_rate | `1 - batch_put_count / request_count` | 写入去重率 (已存在的 key 不再 put) |
| avg_load_bandwidth_mbps | `load_bytes / load_time` | RDMA 加载带宽 |
| avg_put_bandwidth_mbps | `put_bytes / put_time` | RDMA 写入带宽 |
| per_instance_hit_rate | 按 port 分别计算 | 各实例的 Store 依赖程度 |
| baseline_local_hit_pct | `approx_cached_percent` in baseline stats | 无 Store 时的本地 GPU cache 命中率 |
| mooncake_effective_hit_pct | local hit + (1-local) × store_hit | Store 加入后的有效命中率 |

---

## 3. 数据集设计

### 3.1 主数据集：Codex SWE-bench Pro Agentic Traces

**来源**: `data/codex_swebenchpro_traces/codex_swebenchpro.json` — 这是博客使用的原始数据集。

**规模**:
| 指标 | 值 |
|------|-----|
| Trials | 610 (成功的) |
| 总 LLM calls | 20,230 |
| Avg calls/trial | 33 |
| Avg starting context | 12,367 tokens |
| Avg ending context | 84,482 tokens (P99: 180,943) |
| Input:output ratio | 131:1 |
| Shared system prompt | ~11,520 tokens |
| Observed cache hit rate (prefix cache) | 94.2% |

**格式**: `[{"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "lorem ipsum..."}, ...]}, ...]`

**适用 Phase**: Phase 2、Phase 3、Phase 4。是博客 benchmark 的确切数据，具有真实 agentic workload 的完整特征（长共享前缀、渐进式上下文增长、极高 cache 复用率）。

**预处理**: 需要 `prepare_codex_dataset.py` 脚本做两件事：
1. **格式转换**: Codex `conversations` → vLLM multi-turn benchmark 所需的 ShareGPT 格式（移除 `gpt` 占位回复，仅保留 `human` 消息作为 multi-turn 对话的 user turns）
2. **上下文截断**: Qwen3-8B `max_position_embeddings=40960`，数据集 P90 上下文达 130K。截断策略为：保留最近 N 轮使总 token 数 ≤ 36864（为 output tokens 留 ~4K 余量），优先保留后面的轮次（高轮次更体现 agentic 长上下文特性）

**子集选取**: 不同 Phase 使用不同子集以控制运行时间：
- Phase 2 (显存压力): 50 trials (约 1,650 个请求，预计 ~45 min)
- Phase 3 (最大实例): 100 trials (约 3,300 个请求，预计 ~30 min at 8 inst)
- Phase 4 (PD 比例): 50 trials (与 Phase 2 相同，便于对比)

### 3.2 Phase 1 专用数据集：受控共享前缀

Phase 1 不能用 Codex 数据集，因为它需要**精确控制**共享前缀大小来测量 `prefix_size → store_hit_rate` 的定量关系。Codex 数据集的 prefix 大小固定 (~12K) 且内容不完全一致。

生成器：`benchmarks/004-validation/phase1_store_hit_rate/generate_prefix_dataset.py`

```
3 个数据集，每个 20 conversations × 15 turns:

Dataset A (small prefix):
  shared_system_prompt: 2048 tokens
  per_turn_input: 1024 tokens
  per_turn_output: 256 tokens

Dataset B (medium prefix):
  shared_system_prompt: 8192 tokens
  per_turn_input: 1024 tokens
  per_turn_output: 256 tokens

Dataset C (large prefix):
  shared_system_prompt: 16384 tokens
  per_turn_input: 1024 tokens
  per_turn_output: 256 tokens
```

所有对话共享相同的 system prompt（用固定 seed 生成确定性的随机文本，确保内容完全一致 → block hash 完全一致 → Store 可以精确去重）。

**为什么 Codex 数据集不适合 Phase 1**: Codex 数据集的 12K system prompt 是真实文本，不同 trial 间可能有细微差异（README 显示有 11,520 / 12,032 / 12,672 / 12,160 等变体），且 prefix 大小是固定的，无法做 ablative study。

### 3.3 数据集选型理由

| Phase | 选用 | 理由 |
|-------|------|------|
| **Phase 1** (受控命中率) | **合成数据集** | 需要精确控制 prefix_size 做自变量 (2K/8K/16K)，Codex 的 12K prefix 是固定的，无法做 ablative |
| **Phase 2** (显存压力) | **Codex 50 trials** | 真实 agentic trace 的 ~12K 共享 prefix + 渐进式上下文增长，能最真实地反映显存压力下的 cache 驱逐模式。合成数据逐轮新增 token 恒定，缺乏真实 trace 的 "exploration (每轮 +6K) → coding (+2.5K) → iteration (+1.4K)" 三段式上下文增长特征 |
| **Phase 3** (最大实例) | **Codex 100 trials** | 需要足够的请求量 (3,300+) 和跨 trial 共享 prefix，Codex 的 93.8% trial 首轮即可跨 trial 命中 prefix 是最强测试。合成数据也能工作但缺乏跨 trial 去重的验证 |
| **Phase 4** (PD 比例) | **Codex 50 trials** | 与 Phase 2 相同子集，便于对比 standalone vs PD 两种部署模式下同一 workload 的表现 |

**Codex 数据集使用的注意事项**:
- 002 benchmark 已测试过 50 trials 子集 (2-inst round-robin)，可作为 Phase 2 的基线参考
- Qwen3-8B 的 `max_position_embeddings=40960` 是硬限制，只能截断保留最近 N 轮。这意味着丢失了 "80K 上下文、prefill 计算主导延迟" 的极端场景 — 博客 46× TTFT 恰恰来自这种场景
- `gpt` 回复为 lorem ipsum 占位文本，benchmark replay 时由模型重新生成，多轮对话会偏离原始 trace 的精确 token 分布

---

## 4. Phase 1: Store 命中率受控实验 (2 GPU)

### 4.1 目标

直接测量 Store 级 cache hit rate，建立 `prefix_size → store_hit_rate → TTFT_reduction` 因果链。

### 4.2 配置

```
GPU:         GPU 0, GPU 1
实例:         2× vLLM (port 8192, 8193)
角色:         kv_both (both instances)
路由:         round-robin proxy (port 8190)
模型:         Qwen3-8B, TP=1
max_model_len: 32768
gpu_memory_utilization: 0.85
并发:         10 (max_active_conversations)
```

### 4.3 实验矩阵

| Run | 数据集 | 配置 | 回答的问题 |
|-----|--------|------|-----------|
| 1A | Dataset A (2K prefix) | baseline (prefix cache only) | 本地 cache 对 2K prefix 的命中率 |
| 1B | Dataset A (2K prefix) | Mooncake Store | Store 对 2K prefix 的增量收益 |
| 2A | Dataset B (8K prefix) | baseline | 本地 cache 对 8K prefix 的命中率 |
| 2B | Dataset B (8K prefix) | Mooncake Store | Store 对 8K prefix 的增量收益 |
| 3A | Dataset C (16K prefix) | baseline | 本地 cache 对 16K prefix 的命中率 |
| 3B | Dataset C (16K prefix) | Mooncake Store | Store 对 16K prefix 的增量收益 |

### 4.4 采集流程

```
Baseline run (1A/2A/3A):
  1. 启动 2 个 vLLM 实例 (prefix cache only, no Mooncake)
  2. 启动 round-robin proxy
  3. 启动 metrics scraper (5s 间隔 → metrics_snapshot.jsonl)
  4. 运行 benchmark
  5. 停止 scraper, proxy, vLLM

Mooncake run (1B/2B/3B):
  1. 启动 Mooncake Master + metadata server
  2. 启动 2 个 vLLM 实例 (MooncakeStoreConnector, kv_both)
  3. 启动 round-robin proxy
  4. 启动 metrics scraper
  5. 运行 benchmark
  6. 停止 scraper, proxy, vLLM, Mooncake Master

后处理: parse_kv_transfer_logs.py + analyze_phase1.py
```

### 4.5 预期输出

- 每个 run 的 `store_hit_rate` 时间序列 (从 0 → 稳定值，观察 warmup)
- `prefix_size vs store_hit_rate` 曲线
- `store_hit_rate vs TTFT_reduction` 散点图
- Per-turn TTFT 对比表 (baseline vs Mooncake, 按 prefix 大小分组)
- Store 带宽利用率 (load_bytes / benchmark_runtime)

### 4.6 判定标准

- **成功**: 能计算并展示 store_hit_rate 指标；prefix 越大 → store_hit_rate 越高 → TTFT 改善越大
- **博客对齐**: 当 store_hit_rate ≈ 90% 时，TTFT 改善应该在 1.5-2× 区间；博客 46× 需要 >99% hit rate + 超大 prefix to 增量 token ratio

---

## 5. Phase 2: 显存压力阶梯实验 (4 GPU)

### 5.1 目标

证明 Mooncake Store 的收益随 GPU 显存压力增大而放大，直接验证博客 1.7% → 92.2% 命中率跃迁的机制。

### 5.2 配置

```
GPU:         GPU 0-3
实例:         4× vLLM (port 8192-8195)
角色:         kv_both
路由:         round-robin proxy (port 8190)
模型:         Qwen3-8B, TP=1
max_model_len: 32768
数据集:        准备后的 Codex 50 trials (from codex_swebenchpro.json)
并发:         20
```

### 5.3 实验矩阵

变量: `gpu_memory_utilization` (控制 GPU KV cache 大小)

| Run | gpu_memory_utilization | 配置 | 预期 local hit | 预期 store hit |
|-----|----------------------|------|---------------|---------------|
| M1A | 0.95 | baseline | ~80% | N/A |
| M1B | 0.95 | Mooncake | ~80% | ~85% |
| M2A | 0.80 | baseline | ~60% | N/A |
| M2B | 0.80 | Mooncake | ~60% | ~80% |
| M3A | 0.65 | baseline | ~35% | N/A |
| M3B | 0.65 | Mooncake | ~35% | ~75% |
| M4A | 0.50 | baseline | ~15% | N/A |
| M4B | 0.50 | Mooncake | ~15% | ~70% |
| M5A | 0.35 | baseline | <5% | N/A |
| M5B | 0.35 | Mooncake | <5% | ~65% |

> 注: local hit 值是基于 H200 143GB / Qwen3-8B KV cache 容量的粗略估计，实际值以测量为准。0.35 是预期使 baseline 接近博客 1.7% 水平的设置点。

### 5.4 采集流程

同 Phase 1，但增加 `gpu_memory_utilization` 作为变量。每个 M 档位：
1. 启动 4 个 baseline 实例 (相同 gpu_memory_utilization) → benchmark → 停止
2. 启动 4 个 Mooncake 实例 → benchmark → 停止
3. 换下一个 gpu_memory_utilization

### 5.5 预期输出

**核心图表**: `gpu_memory_utilization vs (baseline_TTFT / Mooncake_TTFT)` 曲线
- X 轴: gpu_memory_utilization (从 0.95 到 0.35)
- Y 轴: TTFT speedup (Mooncake / baseline)
- 预期形状: 在 0.95 时 ~1.05×，在 0.35 时达到 5-10× 甚至更高

**辅助输出**:
- 每个档位下的 local cache hit rate (baseline) vs effective hit rate (Mooncake)
- Store load 带宽随显存压力变化
- Per-turn TTFT 对比 (显存压力对高轮次影响更大)

### 5.6 判定标准

- **成功**: 展示单调上升的 `memory_pressure → benefit` 曲线
- **博客对齐**: 当 baseline local hit rate 降到 ~1-5% 时，Mooncake 的 TTFT 改善应接近或超过 10×

---

## 6. Phase 3: 最大实例数 Scaling 实验 (6-8 GPU)

### 6.1 目标

在单机约束下最大化 Mooncake Store 收益，验证 scaling 趋势 (2→4→6→8 inst 的 benefit 增长)。

### 6.2 配置

```
GPU:         GPU 0-7 (6 inst 用 0-5, 8 inst 用 0-7)
实例:         6 or 8 × vLLM
角色:         kv_both
路由:         round-robin proxy
模型:         Qwen3-8B, TP=1
max_model_len: 40960 (Codex 数据集截断至 36864 + output 余量)
gpu_memory_utilization: 0.85
数据集:        准备后的 Codex 100 trials (from codex_swebenchpro.json, ~3,300 个请求)
并发:         30 (使每个实例都有持续负载)
```

### 6.3 实验矩阵

| Run | 实例数 | 配置 | 预期 per-inst miss rate | 预期 benefit |
|-----|--------|------|------------------------|-------------|
| S6A | 6 | baseline (prefix cache only) | 83% | — |
| S6B | 6 | Mooncake Store (kv_both) | — | 1.25-1.40× |
| S8A | 8 | baseline (prefix cache only) | 87.5% | — |
| S8B | 8 | Mooncake Store (kv_both) | — | 1.30-1.50× |

结合 Phase 1 的 2-inst 结果和 003 的 4-inst 结果，形成完整的 2→4→6→8 scaling 曲线。

### 6.4 特殊考量

**NUMA 影响**: H200 GPU 0-3 在 NUMA node 0 (靠近 mlx5_0 RDMA 设备)，GPU 4-7 在 NUMA node 1。6 实例使用 GPU 0-5 时，GPU 4-5 的 RDMA 路径跨 NUMA，可能导致 load_get 延迟增加。8 实例则全部 GPU 都涉及。

**应对策略**:
- 记录每个实例的 `load_get_avg_ms` (从 `/metrics` 抓取)
- 按 GPU 位置 (NUMA 0 vs NUMA 1) 分组分析 Store 延迟差异
- 若跨 NUMA RDMA 延迟显著增加，在报告中标记为单机扩展的限制因素

### 6.5 预期输出

**核心图表**: `instance_count vs TTFT_speedup` 曲线
- X 轴: 实例数 (2, 4, 6, 8)
- Y 轴: TTFT speedup (Mooncake / baseline)
- 预期: 单调上升但增速递减 (diminishing returns)

**辅助输出**:
- Per-instance store hit rate 分布 (验证高实例数下 store hit rate 是否保持)
- Per-NUMA store latency 对比
- 与博客 scaling 实验 (12→60 GPU) 的趋势对比

### 6.6 判定标准

- **成功**: 8 实例 TTFT 改善 > 1.25×，且 per-instance store hit rate > 70%
- **博客对齐**: scaling 趋势与博客的 "95%+ hit rate at all scales" 方向一致

---

## 7. Phase 4: PD 非对称比例实验 (4-5 GPU)

### 7.1 目标

探索最优 prefill/decode 比例，扩展 003 仅测试的 1:1 对称配置。

### 7.2 配置

```
模型:         Qwen3-8B, TP=1
max_model_len: 40960
gpu_memory_utilization: 0.90
数据集:        准备后的 Codex 50 trials (from codex_swebenchpro.json)
并发:         30
Proxy:        pd_lb_proxy.py (来自 003，已修复 3 个 bug)
```

### 7.3 实验矩阵

| Run | Prefill GPU | Decode GPU | 总 GPU | 测试目的 |
|-----|------------|------------|--------|---------|
| P1 | GPU 0 (1) | GPU 1 (1) | 2 | 1P1D baseline (对照 003) |
| P2 | GPU 0 (1) | GPU 1-2 (2) | 3 | decode-heavy: 更多 decode 带宽 |
| P3 | GPU 0 (1) | GPU 1-3 (3) | 4 | decode-heavy extreme |
| P4 | GPU 0-1 (2) | GPU 2 (1) | 3 | prefill-heavy: 更快 prefill |
| P5 | GPU 0-2 (3) | GPU 3 (1) | 4 | prefill-heavy extreme |
| P6 | GPU 0-1 (2) | GPU 2-3 (2) | 4 | 2P2D balanced (对照 003) |

所有 run 使用 Mooncake Store: prefill 实例 `kv_both`, decode 实例 `kv_consumer`。003 已提供 1P1D 和 2P2D 的 baseline (no Mooncake) 数据，本 Phase 专注于 PD+Mooncake 组合下的比例优化。

### 7.4 采集流程

同 Phase 1/2，但使用 `pd_lb_proxy.py` 替代 round-robin proxy。

特殊的：PD proxy 的两阶段 (prefill→decode) 需要在分析中单独记录：
- `prefill_time`: prefill 实例完成 max_tokens=1 的耗时
- `decode_time`: decode 实例完成剩余 token 生成的耗时
- `store_load_time`: decode 从 Store 加载 KV cache 的耗时

### 7.5 预期输出

| 配置 | 预期 TTFT | 预期 TPOT | 预期 E2E | 预期 GPU 效率 |
|------|----------|----------|---------|-------------|
| 1P1D | ~2400ms | ~31ms | ~18200ms | 0.80 r/s/GPU |
| 1P2D | ~2400ms | ~18ms | ~11600ms | ~0.70 r/s/GPU |
| 1P3D | ~2400ms | ~13ms | ~9000ms | ~0.60 r/s/GPU |
| 2P1D | ~1200ms | ~31ms | ~17100ms | ~0.75 r/s/GPU |
| 3P1D | ~800ms | ~31ms | ~16700ms | ~0.70 r/s/GPU |
| 2P2D | ~1200ms | ~23ms | ~13000ms | 0.59 r/s/GPU |

### 7.6 判定标准

- **成功**: 找到 TTFT vs E2E 的最优 tradeoff 点；prefill-heavy 配置的 TTFT 明显更低
- **博客对齐**: 博客使用 1P1D 但 prefill TP4 + decode DP8+EP (不对称)。验证不对称比例在单机上的收益方向

---

## 8. 文件结构

```
benchmarks/004-validation/
├── README.md                           # 快速开始指南
├── prepare_codex_dataset.py            # Codex traces → ShareGPT 转换 + 截断
├── phase1_store_hit_rate/
│   ├── run_phase1.sh                   # Phase 1 编排脚本
│   ├── generate_prefix_dataset.py       # 受控前缀数据集生成
│   └── analyze_phase1.py               # Phase 1 分析脚本
├── phase2_memory_pressure/
│   ├── run_phase2.sh                   # Phase 2 编排脚本
│   └── analyze_phase2.py               # Phase 2 分析脚本
├── phase3_max_instances/
│   ├── run_phase3.sh                   # Phase 3 编排脚本
│   └── analyze_phase3.py               # Phase 3 分析脚本
├── phase4_pd_ratios/
│   ├── run_phase4.sh                   # Phase 4 编排脚本
│   └── analyze_phase4.py               # Phase 4 分析脚本
├── scripts/
│   ├── scrape_metrics.py               # Prometheus /metrics 抓取器
│   ├── parse_kv_transfer_logs.py       # vLLM 日志 KV Transfer metrics 解析
│   └── common.sh                       # 共享 bash 函数
├── data/                               # 生成的数据集和实验结果
├── analyze_all.py                      # 跨 Phase 汇总分析
└── report.md                           # 最终汇总报告
```

---

## 9. 汇总分析：`analyze_all.py`

横跨所有 Phase 的统一分析脚本，生成最终验证报告。

### 9.1 输入

- Phase 1-4 的所有 `*_stats.json` 文件
- Phase 1-4 的所有 `metrics_snapshot.jsonl` 文件
- Phase 1-4 的所有 vLLM 日志 (KV Transfer metrics 行)
- 已有实验 (001-003) 的汇总数据 (手动整理为 YAML/JSON)

### 9.2 输出

```markdown
# Mooncake Store 单机8卡全面验证报告

## 1. 博客声明 vs 实测对比

| 声明 | 博客值 | 001 最佳 | 003 最佳 | Phase1 最佳 | Phase2 最佳 | Phase3 最佳 | 差距分析 |
|------|--------|---------|---------|------------|------------|------------|---------|
| TTFT 提升 | 46× | 1.28× | 1.17× | TBD | TBD | TBD | 规模/显存压力/模型差异 |
| Store hit rate | 92.2% | — | — | TBD | TBD | TBD | 首次直接测量 |
| Baseline hit rate | 1.7% | — | — | TBD | TBD | TBD | 显存压力阶梯 |
| Throughput | 3.8× | 1.16× | 1.21× | TBD | TBD | TBD | — |
| E2E latency | 8.6× | 1.16× | 1.14× | TBD | TBD | TBD | — |

## 2. Store 命中率因果链验证

[store_hit_rate vs TTFT_reduction 散点图数据]

## 3. 显存压力-收益曲线

[gpu_memory_utilization vs benefit 数据, 外推到博客场景]

## 4. 实例数 Scaling 趋势

[2/4/6/8 inst benefit 趋势，外推到 12/60 GPU]

## 5. PD 最优比例

[prefill/decode ratio vs GPU efficiency, TTFT, E2E 汇总]

## 6. 综合结论

- 博客机制验证: ✓ / ✗ (逐项)
- 收益差距归因: 模型规模 (8B vs Kimi-2.5), 显存压力, 节点数, PD 配置
- 单机8卡可达到的上限: 预估 X× TTFT 改善
- 要达到博客 46× 需要: [具体条件列表]
```

---

## 10. 风险与缓解

| 风险 | 影响 | 缓解措施 |
|------|------|---------|
| gpu_memory_utilization=0.35 时 vLLM 可能无法启动 (KV cache 不足以容纳单个 max_model_len 请求) | Phase 2 低显存档位失败 | 同时降低 max_model_len (如 16384 或 8192) 以适配小 KV cache |
| 8 实例全部连接同一 Mooncake Master 可能触发 handle 耗尽 | Phase 3 8-inst 失败 | Mooncake 配置中调大 max_handles；降级为 6-inst |
| NUMA 跨节点 RDMA 延迟过高 | Phase 3 GPU 4-7 的 Store 延迟偏大，影响整体 benefit | 记录并按 NUMA 分组分析；如严重则 Phase 3 仅使用 GPU 0-3 (4-inst 但增大并发和 prefix) |
| Prometheus metrics 中 operation label 的实际值与预期不同 | scrape_metrics.py 解析失败 | 先跑一次 dry-run 确认实际 label 值，再调整解析逻辑 |
| 已有实验数据不完整 (缺少部分日志) | 对比基线不完整 | 优先使用新采集的 Phase 数据做自洽分析；001-003 数据作为定性参考 |

---

## 11. 执行优先级与时间估算

| 优先级 | Phase | GPU | 预计运行时间 | 理由 |
|--------|-------|-----|-------------|------|
| P0 | Phase 1 | 2 | ~2h | 填补最大缺口 (store hit rate 直接测量)，GPU 需求最低 |
| P1 | Phase 2 | 4 | ~4h | 验证博客核心机制 (显存压力 → 收益)，信息密度最高 |
| P2 | Phase 3 | 6-8 | ~2h | 探索单机上限，完成 scaling 曲线 |
| P3 | Phase 4 | 3-5 | ~3h | 扩展已有 PD 实验，非对称比例探索 |

总计约 11 GPU-hours (各 Phase 可并行插空运行)。
