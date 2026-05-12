# Benchmark Report: 002 — SWE-bench Real Dataset

**Date:** 2026-05-09
**Scenario:** comparison（Mooncake Store vs prefix cache only）

> **Language**: 报告正文使用中文撰写，技术术语保持英文。

---

## TL;DR

使用 codex_swebenchpro 真实 agentic coding traces（50 个 SWE-bench trial，822 个请求）替代合成随机数据，测试 Mooncake Store RDMA 的 KV cache 共享收益。Qwen3-8B max_model_len=40960，2 实例 round-robin。

**结果**：Mooncake Store RDMA 相比 prefix cache only baseline，TTFT mean 提升 5.1%（6733 → 6392 ms），TTFT p99 提升 16.9%（9158 → 7611 ms），吞吐量 +5.3%（1.470 → 1.548 r/s）。收益显著低于 001 合成数据实验的 9.4%。主要原因：真实数据的输入上下文极长（mean 28.4K tokens），prefill compute 主导延迟，KV cache load 节省的时间占比更小。此外，两种配置的 `approx_cached_percent` 几乎一致（因 prefix cache 本身已覆盖 ~12K token 系统提示词），Mooncake Store 的增量收益来自跨实例的 KV cache 共享。

---

## Environment

```
GPU:              2× NVIDIA H200 143GB（GPU 0, GPU 1）
TP degree:        1（per instance）
Model:            /mnt/afs/models/Qwen/Qwen3-8B（BF16，~15 GB）
Precision:        BF16
Block size:       64
Max model len:    40960（受 Qwen3-8B max_position_embeddings 限制）
GPU util:         0.90
Attention:        FlashInfer（vLLM default）
Chunked prefill:  enabled
Prefix caching:   enabled（两组实验均开启）
RDMA:             ConnectX-7 mlx5_0，400 Gbps，RoCE
Mooncake:         MooncakeDistributedStore，RDMA，load_async=true
                  Master 端口 50051，metadata 端口 9090
vLLM:             feat/mooncake-store-int 分支（v0.1.dev1）
Proxy:            round-robin HTTP proxy → 127.0.0.1:8192 + 127.0.0.1:8193
```

---

## Basic Information

| Field | Value |
|-------|-------|
| Scenario type | Solution comparison（Mooncake Store vs prefix cache） |
| Model | Qwen3-8B BF16 |
| Workload | multi-turn dialogue（agentic coding trace replay） |
| Dataset | codex_swebenchpro（真实 SWE-bench agentic traces） |
| Input / Output length | mean 28.4K tokens in / 502-506 tokens out |
| Conversations | 50 trials，10 concurrent |
| Clients | 10 concurrent |
| Output range | 256–512 tokens（limit_min_tokens / limit_max_tokens） |

### 数据集特征

| 属性 | 值 |
|------|-----|
| 源数据集 | codex_swebenchpro（610 trials） |
| 选取标准 | human turns >= 10，截断至 40960 tokens |
| 选取数量 | top 50 by turn count |
| Human turns/trial | min=12, max=30, mean=16.4, median=16 |
| 总请求数 | 822（50 trials × mean 16.4 turns） |
| 共享 prefix（turn 1） | ~12,672–13,059 tokens（system prompt） |
| 输入 token 分布 | mean=28,408, min=12,504, max=43,366 |

---

## Objective & Hypothesis

- **Objective**: 用真实 agentic coding traces 验证 Mooncake Store 的跨实例 KV cache 共享收益，与 001 合成数据实验结果对比。
- **Hypothesis**: 真实数据有 ~12K token 的共享系统提示词（跨所有对话），加上每对话内的 prefix cache 命中，Mooncake Store 应能在 round-robin 路由下避免 cache miss 带来的重复 prefill，但收益可能小于合成数据实验——因为真实数据上下文更长（28K vs 5K），prefill compute 占比更高。
- **Success criteria**: Mooncake Store TTFT mean 低于 baseline；逐轮分析中高轮次（turn > 5）显示稳定的 TTFT 差异。

---

## Results

### Overall Comparison

| 指标 | Baseline（prefix cache） | Mooncake RDMA | 变化 |
|------|------------------------|---------------|------|
| TTFT mean (ms) | 6733 | 6392 | **-5.1%** |
| TTFT p50 (ms) | 6721 | 6559 | -2.4% |
| TTFT p99 (ms) | 9158 | 7611 | **-16.9%** |
| E2E mean (ms) | 6736 | 6395 | **-5.1%** |
| TPOT mean (ms) | 5.43 | 5.32 | -2.0% |
| Throughput (req/s) | 1.470 | 1.548 | **+5.3%** |
| Total requests | 737 | 742 | +0.7% |
| Completed convos | 33/50 | 32/50 | — |
| Runtime (s) | 501 | 479 | -4.4% |

### Per-Turn TTFT Comparison（关键轮次）

| 轮次 | #请求 | Baseline TTFT (ms) | Mooncake TTFT (ms) | 加速比 | Δ% |
|------|-------|--------------------|--------------------|--------|-----|
| 1 | 50 | 6641 | 6452 | 1.03× | -2.9% |
| 3 | 50 | 6505 | 5830 | **1.12×** | **-10.4%** |
| 5 | 50 | 6804 | 6187 | **1.10×** | -9.1% |
| 7 | 48-49 | 6824 | 6419 | 1.06× | -5.9% |
| 11 | 47-48 | 6517 | 6184 | 1.05× | -5.1% |
| 21 | 41 | 6750 | 6470 | 1.04× | -4.2% |
| 31 | 20-21 | 6834 | 6761 | 1.01× | -1.1% |

### Per-Turn Cache Hit Rate

| 轮次 | Baseline cached% | Mooncake cached% | 说明 |
|------|-----------------|------------------|------|
| 1 | 0.0% | 0.0% | 首轮无 cache |
| 3 | 82.8% | 82.8% | prefix cache 命中 ~12K system prompt |
| 5 | 80.4% | 80.8% | 接近 |
| 11 | 97.7% | 97.7% | 几乎全部 cached |
| 21 | 98.0% | 98.0% | 几乎全部 cached |
| 31+ | 98.0% | 98.1% | 几乎全部 cached |

### Turn Bracket Analysis

| 轮次范围 | Baseline avg TTFT | Mooncake avg TTFT | 差异 |
|---------|-------------------|-------------------|------|
| 1 | 6641 ms | 6452 ms | -189 ms |
| 2-5 | 6654 ms | 6005 ms | **-649 ms** |
| 6-10 | 6739 ms | 6400 ms | -339 ms |
| 11-20 | 6747 ms | 6326 ms | **-421 ms** |
| 21-40 | 6804 ms | 6576 ms | -228 ms |
| 41-60 | 6419 ms | 6545 ms | +126 ms |

### 与 001 合成数据实验对比

| 实验 | 数据集 | 上下文长度 | Baseline TTFT | Mooncake TTFT | 加速比 |
|------|--------|-----------|---------------|---------------|--------|
| 001 (2-inst RDMA) | 合成随机文本 | mean ~5K | 2657 ms | 2408 ms | **1.10×** |
| 002 (2-inst RDMA) | SWE-bench real | mean ~28K | 6733 ms | 6392 ms | **1.05×** |

---

## Analysis

### TTFT

**为什么真实数据的 Mooncake 收益（5.1%）小于合成数据（9.4%）？**

1. **Prefill 计算主导**：真实数据输入 mean 28.4K tokens（是合成数据的 5-6 倍），prefill 阶段的 attention 计算量与序列长度呈二次方关系。即使 Mooncake Store 加载了另一实例已缓存的 KV cache，节省的 prefill 时间在总 prefill 时间中的占比更小。

2. **Cache 命中率已经很高**：两种配置的 `approx_cached_percent` 几乎一致。这是因为 12K token 的共享系统提示词通过 GPU prefix cache 就能有效命中。Mooncake Store 的增量收益仅来自 round-robin 路由导致的跨实例 cache miss——即对话前几轮被路由到不同实例时，从 Store 中加载另一实例已缓存的 KV blocks。

3. **Turn 3 收益最大（1.12×）**：这是因为 turn 3 是第一个真正受益于跨实例 KV 共享的轮次。Turn 1 无 cache（两配置差异小），turn 3 时 prefix cache 命中 ~12K system prompt（82.8% cached），而 Mooncake Store 能加载另一实例缓存的 turn 1-2 的 KV blocks。此时 prefill 还不算太长（16K tokens），cache 节省的相对收益最大。

4. **高轮次收益衰减**：轮次 21+ 时，输入已达 32K+ tokens，prefill 计算量巨大，Mooncake Store 节省的 ~12K system prompt KV 加载时间相对于 ~20K 新 tokens 的 prefill 计算变得微不足道。

5. **TTFT p99 差异显著（-16.9%）**：这是 Mooncake Store 最有价值的贡献——减少长尾延迟。Baseline p99 为 9158 ms，Mooncake 为 7611 ms。这可能是因为 Mooncake Store 减少了 GPU KV cache 驱逐后的重新 prefill，使高负载场景下的延迟更加稳定。

### TPOT

TPOT 在两种配置下几乎相同（5.43 vs 5.32 ms/token），差异仅 -2.0%。这与预期一致——Mooncake Store 仅影响 prefill 阶段（KV cache load/store），不影响 decode 阶段的 token 生成速度。

### Anomalies / Surprises

1. **高轮次（41+）Mooncake 反而更慢**：turn 41-60 区间 Mooncake avg TTFT 比 baseline 高 126 ms。这可能是因为样本量很小（baseline 28, mooncake 22），统计噪声大。高轮次的对话往往是 token 最长的那些，更容易触发 max_model_len 限制（40960），部分请求失败后重试导致了差异。

2. **完成对话数接近（33 vs 32）**：baseline 完成了 33/50 对话，Mooncake 32/50。差异不显著。未完成的对话主要因为最后几轮的 input tokens + output tokens 超过 40960 限制（HTTP 400 错误）。

3. **Turn 1 TTFT 差异仅 189ms（3%）**：首轮无 KV cache，两种配置的 prefill 计算量完全相同。差异可能来自 Mooncake Store 的初始化开销、RDMA 内存注册等因素。

---

## Recommendations

### Recommended Configuration

```yaml
# Mooncake Store RDMA for multi-instance agentic workloads
# 适用条件：2+ 实例 round-robin，长上下文 multi-turn 对话
kv_transfer_config:
  kv_connector: MooncakeStoreConnector
  kv_role: kv_both
  kv_connector_extra_config:
    load_async: true

server:
  enable_prefix_caching: true
  enable_chunked_prefill: true
  gpu_memory_utilization: 0.90
  block_size: 64
```

### Applicable Conditions

- **Hardware**: 2× NVIDIA H200（或同等 GPU），RDMA 网络（ConnectX-7 / 400 Gbps）
- **Workload**: 长上下文 multi-turn agentic 对话，input > 10K tokens，multi-turn > 5 轮
- **Model**: Qwen3-8B 或类似 ~8B 模型，BF16
- **Caveats**:
  - 收益随上下文长度增加而递减——prefill compute 越大，KV cache load 的相对收益越小
  - 需要 RDMA 网络；TCP 不可用（001 实验证实 LEASE_EXPIRED 错误率 46%）
  - 2 实例的收益有限（5%）；更多实例时 round-robin 导致的 cache miss 比例更高，Mooncake 收益会增大

### Follow-up Work

1. **增加实例数测试**：4 实例或 8 实例 + round-robin proxy，观察 cache miss 比例增加后 Mooncake Store 的收益是否线性增长
2. **更短上下文对比**：使用 max_model_len=16384 或 8192 的子集数据，验证短上下文场景下的收益是否恢复到 001 水平（~10%）
3. **跨对话 cache 共享分析**：利用 ~12K 共享 system prompt，在不同实例间分析 Store 的跨对话 deduplication 效果
4. **混合 workload 测试**：agentic traces + 随机短请求混合，模拟生产环境中的干扰负载

---

## Lessons Learned

| Lesson | Details |
|--------|---------|
| 长上下文压缩 Mooncake 收益 | 输入 28K tokens 时 prefill compute 主导延迟，KV cache load 节省的时间相对占比从 9.4%（5K input）降至 5.1%（28K input） |
| TTFT p99 改善更显著 | Mooncake Store 最大价值在降低长尾延迟（p99 -16.9%），而非均值 |
| `approx_cached_percent` 不能区分两种 cache | prefix cache 和 Mooncake Store 都贡献 cached%，但 `approx_cached_percent` 指标无法区分来源。需要 Mooncake Store 级别的 hit/miss 统计来量化跨实例 cache 共享的增量收益 |
| Qwen3-8B RoPE 限制 | max_position_embeddings=40960，限制了可用的上下文长度。部分高轮次请求（40K+ tokens）触发 HTTP 400 错误 |
| 真实数据有系统性 system prompt | 12K token 的系统提示词在所有对话间共享，这既是 Mooncake Store 的优势场景（跨对话 dedup），也是 prefix cache 能有效处理的场景（单实例内复用） |
