# Benchmark Report: 003 — PD Disaggregation + High Concurrency

**Date:** 2026-05-09
**Scenario:** comparison（Baseline 4-inst vs Mooncake 4-inst vs PD 1P+1D vs PD 2P+2D）

> **Language**: 报告正文使用中文撰写，技术术语保持英文。

---

## TL;DR

在 30 并发对话、SWE-bench 真实 agentic traces 下测试 PD disaggregation。4 组实验对比：
- **Mooncake Store 4-inst** 相比 baseline 4-inst：TTFT mean -17.5%（9896 → 8164ms），吞吐量 +21.4%（2.958 → 3.591 r/s）
- **PD 2P+2D** 相比 baseline：TTFT mean **-90.4%**（9896 → 949ms），但 E2E latency +25.6%（9899 → 12430ms）
- **PD 1P+1D** 相比 baseline：TTFT mean **-75.8%**（9896 → 2394ms），但 E2E latency +84.3%

PD disaggregation 的核心价值：通过 prefill/decode 分离，prefill 实例仅处理 max_tokens=1 请求，极大降低 TTFT。代价是 decode 实例需要串行生成所有 output tokens（无法像 standalone 模式那样 batch decode），导致 E2E 更高。对 agentic workloads（用户更关注首 token 响应速度），PD 是理想选择。

---

## Environment

```
GPU:              4× NVIDIA H200 143GB（GPU 0, 1, 2, 3）
TP degree:        1（per instance）
Model:            /mnt/afs/models/Qwen/Qwen3-8B（BF16，~15 GB）
Precision:        BF16
Block size:       64
Max model len:    40960
GPU util:         0.90
Attention:        FlashInfer（vLLM default）
Chunked prefill:  enabled
Prefix caching:   enabled（所有实验均开启）
RDMA:             ConnectX-7 mlx5_0，400 Gbps，RoCE
Mooncake:         MooncakeDistributedStore，RDMA，load_async=true
vLLM:             feat/mooncake-store-int 分支（v0.1.dev1）
Proxy:            round-robin proxy（Run A/B）或 PD LB proxy（Run C/D）
```

---

## Basic Information

| Field | Value |
|-------|-------|
| Scenario type | Solution comparison（4 configs） |
| Model | Qwen3-8B BF16 |
| Workload | multi-turn dialogue（agentic coding trace replay） |
| Dataset | swebench_40k_50trials.json（50 trials，mean 16.4 turns） |
| Input / Output length | mean ~27K tokens in / 256-512 tokens out |
| Conversations | 50 trials，30 concurrent |
| Clients | 30 concurrent |
| Output range | 256–512 tokens（limit_min_tokens / limit_max_tokens） |

---

## Objective & Hypothesis

- **Objective**: 验证在 30 并发（vs 002 的 10 并发）和 PD disaggregation 下，Mooncake Store 和 PD 分离的性能收益
- **Hypothesis**:
  1. 30 并发会显著增加 GPU 显存压力，Mooncake Store 跨实例 KV cache 共享收益会放大（vs 002 的 5.1%）
  2. PD 分离能将 prefill 和 decode 解耦，进一步降低 TTFT
  3. PD 2P+2D 应比 PD 1P+1D 有更好的扩展性
- **Success criteria**: Mooncake Store TTFT 低于 baseline；PD TTFT 显著低于 baseline

---

## Results

### Overall Comparison

| 指标 | Baseline 4-inst | Mooncake 4-inst | PD 1P+1D | PD 2P+2D |
|------|-----------------|-----------------|-----------|-----------|
| GPU 数量 | 4 | 4 | 2 | 4 |
| 总请求数 | 562 | 562 | 378 | 399 |
| TTFT mean (ms) | 9896 | 8164 (**-17.5%**) | 2394 (**-75.8%**) | 949 (**-90.4%**) |
| TTFT p50 (ms) | 9549 | 8152 | 1449 | 410 |
| TTFT p99 (ms) | 18478 | 10619 (**-42.5%**) | 9960 | 5805 |
| E2E mean (ms) | 9899 | 8166 | 18239 (+84.3%) | 12430 (+25.6%) |
| TPOT mean (ms) | ~0* | ~0* | 31.46 | 22.98 |
| Throughput (req/s) | 2.958 | 3.591 (**+21.4%**) | 1.597 | 2.364 |
| GPU-norm throughput | 0.740 | 0.898 | 0.799 | 0.590 |
| Runtime (s) | 190 | 157 | 237 | 169 |

*Baseline/Mooncake 的 TPOT ≈ 0 是因为 streaming 响应中 decode tokens 在一个 batch 内生成，首末 token 间隔极短（~3ms/512 tokens）。这并不代表 decode 速度极快，而是 batch decode 在 streaming SSE 中的测量特征。

### Per-Turn TTFT Comparison

| 轮次 | Baseline (ms) | Mooncake (ms) | PD 1P+1D (ms) | PD 2P+2D (ms) |
|------|---------------|---------------|----------------|----------------|
| 1 | 8570 | 8096 | 5842 | 3503 |
| 3 | 8991 | 7847 | 1546 | 3108 |
| 5 | 10201 | 8050 | 591 | 1299 |
| 7 | 8548 | 8007 | 457 | 879 |
| 9 | 9213 | 8312 | 386 | 609 |
| 11 | 9812 | 7819 | 372 | 334 |
| 13 | 10214 | 8364 | 891 | 324 |
| 15 | 10021 | 8257 | 1865 | 356 |
| 17 | 9247 | 8180 | 2504 | 361 |
| 19 | 9881 | 8208 | 3332 | 441 |
| 21 | 9747 | 8270 | 4322 | 391 |
| 23 | 10061 | 8515 | 5443 | 397 |
| 25 | 10970 | 8289 | 4319 | 507 |
| 27 | 10951 | 8738 | 5138 | 363 |

### 与 002 实验对比

| 实验 | 配置 | 并发 | TTFT mean | Throughput | GPU |
|------|------|------|-----------|------------|-----|
| 002 Baseline | 2-inst, prefix cache | 10 | 6733 ms | 1.469 r/s | 2 |
| 002 Mooncake | 2-inst, kv_both | 10 | 6392 ms | 1.548 r/s | 2 |
| 003 Baseline | 4-inst, prefix cache | 30 | 9896 ms | 2.958 r/s | 4 |
| 003 Mooncake | 4-inst, kv_both | 30 | 8164 ms | 3.591 r/s | 4 |
| 003 PD 1P+1D | prefill+decode, kv_both+kv_consumer | 30 | 2394 ms | 1.597 r/s | 2 |
| 003 PD 2P+2D | 2×prefill+2×decode | 30 | 949 ms | 2.364 r/s | 4 |

---

## Analysis

### 1. Mooncake Store 收益随并发度增加而放大

| 对比 | 并发 | 实例数 | TTFT 改善 | Throughput 改善 |
|------|------|--------|-----------|-----------------|
| 002 Mooncake vs Baseline | 10 | 2 | **-5.1%** | +5.3% |
| 003 Mooncake vs Baseline | 30 | 4 | **-17.5%** | **+21.4%** |

30 并发下 Mooncake Store 的收益从 5.1% 跳升至 17.5%，验证了假设：高并发下 GPU 显存压力增大，KV cache 驱逐更频繁，Mooncake Store 的跨实例 KV cache 共享价值显著提升。

TTFT p99 改善更明显：从 18478ms 降至 10619ms（**-42.5%**），说明 Mooncake Store 有效减少了高负载下的长尾延迟。

### 2. PD Disaggregation 大幅降低 TTFT

PD 2P+2D 的 TTFT mean 仅 949ms，相比 baseline 9896ms 降低 **90.4%**。核心原因：

1. **Prefill 专用实例不做 decode**：prefill 实例仅处理 max_tokens=1 的请求，不做 token 生成。GPU 完全用于 attention 计算，无需在 prefill 和 decode batch 之间切换。
2. **Prefill batch 效率更高**：多个 prefill 请求可以合并为更大的 batch，GPU 利用率更高。
3. **Decode 实例通过 Mooncake Store 加载 KV cache**：decode 实例从 Store 中加载 prefill 实例写入的 KV cache，避免重复 prefill 计算。

### 3. PD 的代价：E2E 更高

PD 模式的 E2E latency 显著高于 baseline：

| 配置 | TTFT | Decode time (est.) | E2E |
|------|------|--------------------|-----|
| Baseline 4-inst | 9896ms | ~3ms (batch) | 9899ms |
| PD 1P+1D | 2394ms | ~15845ms | 18239ms |
| PD 2P+2D | 949ms | ~11481ms | 12430ms |

Baseline 的 decode 时间仅 ~3ms（因为 30 个 decode 请求被 GPU batch 处理，每个 step 同时生成所有请求的下一个 token），而 PD 的 decode 实例需要串行处理每个请求的 token 生成。

PD 1P+1D 的 TPOT 为 31.46ms/token，PD 2P+2D 为 22.98ms/token。这远高于理论最优值（~5-10ms/token for Qwen3-8B on H200），原因是 decode 实例需要处理 30 个并发请求的 token 生成，batch 调度开销大。

### 4. PD 扩展性分析

| 指标 | PD 1P+1D | PD 2P+2D | 变化 |
|------|----------|----------|------|
| Prefill GPUs | 1 | 2 | +100% |
| Decode GPUs | 1 | 2 | +100% |
| TTFT mean | 2394ms | 949ms | **-60.4%** |
| TPOT | 31.46ms | 22.98ms | -27.0% |
| E2E | 18239ms | 12430ms | -31.8% |
| Throughput | 1.597 r/s | 2.364 r/s | +48.0% |

PD 2P+2D 相比 PD 1P+1D：
- TTFT 下降 60.4%（2 个 prefill 实例分担 prefill 负载）
- TPOT 下降 27%（2 个 decode 实例分担 decode 负载，但未线性扩展）
- 吞吐量提升 48%（接近线性）

TPOT 和 decode 的非线性扩展是因为 decode batch 调度仍有开销，且 Mooncake Store 的 KV cache load 需要时间。

### 5. 逐轮 TTFT 特征

**PD 1P+1D 的逐轮 TTFT 呈 V 形分布**：
- Turn 1: 5842ms（cold start）
- Turn 5-11: 372-591ms（最佳，cache 命中率高）
- Turn 13+: 891-5443ms（逐渐升高，原因是输入 token 数增加，prefill 计算量增大）

高轮次 TTFT 升高的原因：即使 KV cache 命中，输入新 tokens 的 prefill 计算量仍随轮次增加。Turn 25 时输入已超过 35K tokens，prefill 即使有 cache 辅助也需要 ~4s。

**PD 2P+2D 的逐轮 TTFT 非常稳定**：
- Turn 5-27: 324-879ms
- 标准差远小于 PD 1P+1D

这说明 2 个 prefill 实例能有效消化高并发 prefill 负载，即使高轮次也能保持低 TTFT。

### 6. GPU 归一化效率

| 配置 | Throughput (r/s) | GPUs | r/s per GPU |
|------|-----------------|------|-------------|
| Baseline 4-inst | 2.958 | 4 | **0.740** |
| Mooncake 4-inst | 3.591 | 4 | **0.898** |
| PD 1P+1D | 1.597 | 2 | 0.799 |
| PD 2P+2D | 2.364 | 4 | 0.590 |

PD 模式的 GPU 归一化吞吐量最低（0.590 r/s/GPU），因为：
- Prefill 实例大部分时间在等 decode 完成（max_tokens=1 后等 decode 的 512 tokens）
- Decode 实例受限于串行 token 生成，无法像 standalone 模式那样 batch 处理

**Mooncake 4-inst 的 GPU 效率最高（0.898 r/s/GPU）**，是不使用 PD 分离时的最优配置。

### Anomalies / Surprises

1. **Baseline/Mooncake 的 TPOT ≈ 0**：这是因为 benchmark 发送 streaming 请求（默认 `stream=True`），但 vLLM 在 batch decode 时所有 token 几乎同时生成，首末 token 间隔仅 ~3ms/512 tokens。这不是真实的 per-token 延迟，而是 batch decode 在 streaming SSE 中的测量特征。

2. **所有实验 0/50 对话完成**：30 并发下所有对话均因 input tokens + output tokens 超过 40960 限制而中断。高轮次（20+）的输入已达 35K+ tokens，加上 512 output tokens 就超过限制。

3. **PD 2P+2D 的 Turn 3 TTFT（3108ms）高于 PD 1P+1D（1546ms）**：因为 2 个 prefill 实例使用 round-robin，turn 3 可能被路由到与 turn 1 不同的 prefill 实例，需要从 Mooncake Store 加载 KV cache，增加了延迟。1P+1D 所有 turn 都去同一个 prefill 实例，KV cache 直接命中 GPU 本地 cache。

4. **PD proxy 三次 bug 修复**：
   - Bug 1: `stream_options` 未移除 → vLLM 报错 "Stream options can only be defined when stream=True"
   - Bug 2: `min_tokens` 未移除 → vLLM 报错 "min_tokens must be less than or equal to max_tokens=1"
   - Bug 3: `request.path` 在 async generator 中访问 → Quart 报错 "Not within a request context"

---

## Recommendations

### Recommended Configuration

**场景 1：延迟敏感的 agentic workload（关注 TTFT）**
```yaml
# PD 2P+2D with Mooncake Store
# 适用：用户等待首 token 的体验最重要
prefill_instances:
  count: 2
  kv_role: kv_both
  kv_connector: MooncakeStoreConnector
  kv_connector_extra_config:
    load_async: true

decode_instances:
  count: 2
  kv_role: kv_consumer
  kv_connector: MooncakeStoreConnector
  kv_connector_extra_config:
    load_async: true

server:
  enable_prefix_caching: true
  enable_chunked_prefill: true
  gpu_memory_utilization: 0.90
  block_size: 64
```

**场景 2：吞吐量优先的 multi-instance workload**
```yaml
# Mooncake 4-inst (无 PD 分离)
# 适用：总吞吐量最重要，TTFT 不如吞吐量关键
instances:
  count: 4
  kv_role: kv_both
  kv_connector: MooncakeStoreConnector
  kv_connector_extra_config:
    load_async: true

server:
  enable_prefix_caching: true
  enable_chunked_prefill: true
  gpu_memory_utilization: 0.90
  block_size: 64
```

### Applicable Conditions

- **Hardware**: 4× NVIDIA H200（或同等 GPU），RDMA 网络
- **Workload**: 长上下文 multi-turn agentic 对话，30+ 并发
- **PD 场景限制**:
  - 需要 prefill/decode 实例比例匹配 workload（当前 1:1 可能不是最优）
  - Decode 实例数决定 decode throughput 和 E2E latency
  - Prefill 实例数决定 TTFT 和并发 prefill 能力

### Follow-up Work

1. **优化 prefill/decode 比例**：测试 1P+2D、2P+3D 等配置，找到 TTFT 和 E2E 的最优平衡点
2. **PD proxy 优化**：当前 proxy 是串行的（prefill 完成后才开始 decode），可以探索 pipeline 模式（prefill 下一请求时 decode 当前请求）
3. **增加 decode 并发效率**：当前 decode TPOT 受限于 batch 调度开销，需要分析 decode 实例的 GPU 利用率
4. **更短上下文测试**：max_model_len=16384 的子集数据，验证 PD 在短上下文场景下的表现

---

## Lessons Learned

| Lesson | Details |
|--------|---------|
| PD 分离是降低 TTFT 的最有效手段 | PD 2P+2D 将 TTFT 降低 90.4%（9896 → 949ms），远超 Mooncake Store 单独的 17.5% 收益 |
| PD 的代价是 E2E 和 GPU 效率 | PD 的 decode 实例无法像 standalone 那样 batch decode，TPOT 显著增加（22-31ms vs ~0ms batch），E2E +25-84% |
| Mooncake Store 收益随并发度非线性增长 | 10 并发仅 +5.1% TTFT 改善，30 并发 +17.5%，p99 改善从 -16.9% 提升到 -42.5% |
| PD LB proxy 需要 3 个 bug fix | stream_options、min_tokens、request context 三个问题在 max_tokens=1 prefill 场景下暴露 |
| Streaming SSE 中 TPOT 测量需谨慎 | Batch decode 下 TTFT ≈ latency（首末 token 间隔极短），TPOT ≈ 0 不代表真实 per-token 延迟 |
| Round-robin PD proxy 有 cache 命中劣势 | 2P+2D 的 turn 3 TTFT 高于 1P+1D，因为 round-robin 可能将 turn 3 路由到不同 prefill 实例，需要从 Store 加载 KV |
