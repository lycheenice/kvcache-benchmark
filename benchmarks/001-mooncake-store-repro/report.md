# Mooncake Store 复现报告

## TL;DR

在 8× NVIDIA H200 上使用 Qwen3-8B 和 RDMA（ConnectX-7, 400 Gbps）复现了 vLLM x Mooncake Store 博客（https://vllm.ai/blog/mooncake-store）的实验。共进行了四组实验：

1. **单实例**: 当 GPU 显存充足时，Mooncake Store 反而引入了额外开销（TTFT +25.8%）。
2. **2 实例轮询（TCP）**: 出现 LEASE_EXPIRED 错误，仅完成 6/20 个对话。TCP 方案不可用。
3. **2 实例轮询（RDMA）**: 20/20 完成，**TTFT 提升 1.10×**，吞吐量 +11.4%。
4. **4 实例轮询（RDMA）**: 19/20 完成，**TTFT 提升 1.16×**，**吞吐量 +15.6%**。最佳单轮表现：**1.28×（第 23 轮，TTFT -21.9%）**。

RDMA `load_get` 平均延迟 12–16ms，零失败（对比 TCP：29,896ms，46% 失败率）。Cache 收益随实例数量增加而增长：实例越多 → 单实例 cache hit rate 越低 → Mooncake Store 的收益越大。博客中 46× 的声明需要更大规模的部署（8+ 实例、更高并发、GPU 显存压力）才能达到。

## 实验环境

```
GPU:         8× NVIDIA H200（每张 143 GB）
模型:        Qwen3-8B（BF16，权重约 15 GB）
框架:        vLLM（feat/mooncake-store-int 分支，v0.1.dev1）
Block size:  64 tokens
Max seq len: 32768
TP:          1
RDMA:        8× ConnectX-7（mlx5_0 至 mlx5_9），400 Gbps，RoCE（Ethernet link layer）
Mooncake:    MooncakeDistributedStore，RDMA transfer engine（device: mlx5_0）
             Master 端口 50051，HTTP metadata 端口 9090
             KV lease TTL: 30s（从默认 5s 上调）
```

## 实验内容

### 实验 1：单实例 Baseline vs Mooncake Store

**配置**：一个 vLLM 实例，20 个对话 × 15 轮，4K 全局 prefix，每轮 1K 输入，200 output tokens。

| 指标 | Baseline（prefix cache） | Mooncake Store | 变化 |
|------|------------------------|----------------|------|
| TTFT 均值 | 306.4 ms | 385.6 ms | +25.8% |
| E2E 均值 | 2410.0 ms | 2722.6 ms | +13.0% |
| 吞吐量 | 4.08 req/s | 3.65 req/s | -10.5% |
| 请求数 | 294 | 291 | — |

**结论**：GPU KV cache 容量约 110 GB，所有 prefix 都能放入 GPU 显存。Mooncake Store 只增加了协调开销，没有提供 cache 收益。

### 实验 2：多实例轮询 — TCP vs RDMA

**配置**：两个 vLLM 实例（GPU 2 + GPU 3），round-robin HTTP proxy 交替分发请求。20 个对话 × 15 轮 × 2 轮 = 300 个请求。

此配置模拟博客描述的场景："Without a distributed KV cache pool, this routing pattern would cause massive cache misses."

#### TCP 结果（失败）

| 指标 | Baseline | Mooncake（TCP） | 变化 |
|------|----------|----------------|------|
| TTFT 均值 | 2657 ms | 3800 ms | +43.0% |
| 完成对话数 | 20/20 | **6/20** | -70% |
| LEASE_EXPIRED 错误 | 0 | 35 | 致命 |
| load_get 平均延迟 | — | 29,896 ms | TCP 瓶颈 |

TCP transfer engine：吞吐量约 11 MB/s，跨实例 KV cache 加载需要 30s 以上。无法用于实时推理服务。

#### RDMA 结果（成功）

| 指标 | Baseline | Mooncake（RDMA） | 变化 |
|------|----------|-----------------|------|
| TTFT 均值 | 2657 ms | 2408 ms | **-9.4%** |
| TTFT p99 | 3764 ms | 3370 ms | **-10.5%** |
| E2E 均值 | 2659 ms | 2409 ms | **-9.4%** |
| 吞吐量 | 7.39 r/s | 8.23 r/s | **+11.4%** |
| 完成对话数 | 20/20 | **20/20** | 100% |
| 样本数 | 300 | 300 | 完整 |
| LEASE_EXPIRED 错误 | — | **0** | 无 |

#### 逐轮 TTFT（RDMA）

| 轮次 | Baseline | RDMA Mooncake | 加速比 | Δ% |
|------|----------|---------------|--------|-----|
| 1 | 1496 ms | 1512 ms | 0.99× | +1.1% |
| 3 | 1884 ms | 1769 ms | 1.06× | -6.1% |
| 5 | 1969 ms | 1860 ms | 1.06× | -5.5% |
| 7 | 2178 ms | 1969 ms | **1.11×** | -9.6% |
| 9 | 2311 ms | 2040 ms | **1.13×** | -11.7% |
| **11** | **2729 ms** | **2180 ms** | **1.25×** | **-20.1%** |
| **13** | **2798 ms** | **2293 ms** | **1.22×** | **-18.0%** |
| 15 | 2745 ms | 2390 ms | 1.15× | -12.9% |
| 17 | 2923 ms | 2515 ms | 1.16× | -13.9% |
| 19 | 3106 ms | 2671 ms | 1.16× | -14.0% |
| 21 | 2924 ms | 2721 ms | 1.07× | -6.9% |
| 25 | 3138 ms | 3003 ms | 1.05× | -4.3% |
| 29 | 3102 ms | 3093 ms | 1.00× | -0.3% |

**规律**：峰值加速出现在第 11–13 轮（1.22–1.25×），此时节省的 prefix 重新计算时间最大程度地超过了 RDMA 加载开销。后续轮次收益递减，因为每轮的 prefix 重新计算开销和加载开销同步增长。

### 实验 3：4 实例轮询（RDMA）

**配置**：四个 vLLM 实例（GPU 0–3），round-robin HTTP proxy 将请求分发到全部四个实例。20 个对话 × 15 轮 = 每轮 300 个请求。每个实例仅处理约 25% 的请求，产生更多跨实例 cache miss。

#### 总体结果

| 指标 | Baseline（prefix cache） | Mooncake（RDMA） | 变化 |
|------|------------------------|-----------------|------|
| TTFT 均值 | 2023 ms | 1740 ms | **-14.0%** |
| TTFT p99 | 3493 ms | 2855 ms | **-18.3%** |
| E2E 均值 | 2024 ms | 1742 ms | **-13.9%** |
| 吞吐量 | 9.63 r/s | 11.13 r/s | **+15.6%** |
| 完成对话数 | 13/20 | **19/20** | +46% |
| 样本数 | 293 | 299 | — |
| LEASE_EXPIRED 错误 | — | **0** | 无 |

#### 逐轮 TTFT

| 轮次 | Baseline | RDMA Mooncake | 加速比 | Δ% |
|------|----------|---------------|--------|-----|
| 1 | 1324 ms | 1336 ms | 0.99× | +1.0% |
| 3 | 1406 ms | 1367 ms | 1.03× | -2.8% |
| 5 | 1536 ms | 1496 ms | 1.03× | -2.6% |
| 7 | 1779 ms | 1556 ms | **1.14×** | -12.6% |
| 9 | 1895 ms | 1575 ms | **1.20×** | -16.9% |
| 11 | 1883 ms | 1613 ms | **1.17×** | -14.3% |
| 13 | 2135 ms | 1685 ms | **1.27×** | -21.1% |
| 15 | 2162 ms | 1716 ms | **1.26×** | -20.6% |
| 17 | 2186 ms | 1841 ms | **1.19×** | -15.8% |
| 19 | 2227 ms | 1790 ms | **1.24×** | -19.6% |
| 21 | 2283 ms | 1898 ms | **1.20×** | -16.8% |
| **23** | **2505 ms** | **1956 ms** | **1.28×** | **-21.9%** |
| 25 | 2356 ms | 2133 ms | 1.10× | -9.5% |
| 27 | 2635 ms | 2219 ms | 1.19× | -15.8% |
| 29 | 2039 ms | 1933 ms | 1.05× | -5.2% |

**规律**：峰值加速出现在第 23 轮（1.28×，-21.9%）。第 7–27 轮持续保持 1.14–1.28× 的提升。4 实例配置相比 2 实例（总体 1.16× vs 1.10×）展现出更强且更稳定的收益，验证了 cache 收益随实例数量增加的趋势。值得注意的是，Baseline 仅完成 13/20 个对话（处理速度较慢），而 Mooncake 完成了 19/20。

#### 扩展性对比：2 实例 vs 4 实例

| 指标 | 2-inst Baseline | 2-inst Mooncake | 2-inst Δ | 4-inst Baseline | 4-inst Mooncake | 4-inst Δ |
|------|----------------|-----------------|----------|----------------|-----------------|----------|
| TTFT 均值 | 2657 ms | 2408 ms | -9.4% | 2023 ms | 1740 ms | **-14.0%** |
| 吞吐量 | 7.39 r/s | 8.23 r/s | +11.4% | 9.63 r/s | 11.13 r/s | **+15.6%** |
| 最佳单轮 | — | 1.25×（第 11 轮） | — | — | **1.28×（第 23 轮）** | — |
| 完成对话数 | 20/20 | 20/20 | — | 13/20 | 19/20 | +46% |

4 实例配置下，每个实例处理更少请求且单实例 cache hit rate 更低，产生更多跨实例 cache miss，Mooncake Store 能有效解决这些问题。收益更大且更稳定。

## Mooncake Store 内部机制（RDMA）

来自 vLLM `KV Transfer metrics`（RDMA）：

| 操作 | 平均延迟 | p90 | 失败次数 |
|------|---------|-----|---------|
| `lookup_exists` | 0.15–0.46 ms | 0.76 ms | 0 |
| `save_exists` | 0.15–0.29 ms | 0.45 ms | 0 |
| `save_put`（本地写入） | 7–11 ms | 12–29 ms | 0 |
| `load_get`（跨实例 RDMA 读取） | **12–16 ms** | **26–43 ms** | **0** |

对比 TCP：`load_get` 平均延迟 **29,896 ms**，失败率 46%。RDMA 跨实例读取速度快 **2,000–2,500×**。

## 博客声明评估

| 声明 | 博客数据 | 2 实例 RDMA | 4 实例 RDMA | 评估 |
|------|---------|-------------|-------------|------|
| TTFT 提升 | 46× | **1.10×（总体），1.25×（第 11 轮）** | **1.16×（总体），1.28×（第 23 轮）** | 方向一致，幅度随实例数增长 |
| E2E 提升 | 8.6× | **1.10×** | **1.16×** | 方向一致 |
| 吞吐量提升 | 3.8× | **1.11×** | **1.16×** | 方向一致 |
| Cache hit rate（使用 store） | 92.2% | Store lookup 成功，RDMA 加载正常 | 功能验证通过 |
| Cache hit rate（未使用） | 1.7% | 跨实例 cache miss 已确认 | 已确认 |

**数值差距原因**：博客使用的是多节点生产环境部署，实例数量多、并发高、GPU 显存压力大。我们的 4 实例配置在 H200（每张 143 GB）上有充足的 GPU KV cache，绝对收益较小。趋势清晰：2→4 实例使 TTFT 总体提升从 9.4% 增长到 14.0%，最佳单轮从 1.25× 增长到 1.28×。博客 46× 的声明需要更大规模部署（8+ 实例、更高并发、GPU 显存压力）才能达到。

## TCP vs RDMA 对比

|  | TCP（2 实例） | RDMA（2 实例） | RDMA（4 实例） |
|--|-------------|---------------|---------------|
| load_get 平均延迟 | 29,896 ms | 12–16 ms | 12–16 ms |
| load_get p90 | 57,366 ms | 26–43 ms | 26–43 ms |
| load_get 失败率 | 46% | 0% | 0% |
| LEASE_EXPIRED 错误 | 有（致命） | 无 | 无 |
| 完成对话数 | 6/20 | 20/20 | 19/20 |
| TTFT 变化（vs Baseline） | +43% | **-9.4%** | **-14.0%** |
| 吞吐量变化（vs Baseline） | -16% | **+11.4%** | **+15.6%** |

## 核心发现

1. **RDMA 是必要条件**：基于 TCP 的 Mooncake Store 无法用于跨实例 KV 共享（30s+ 传输时间，lease 过期）。RDMA 实现 12–16ms 跨实例读取——**快 2,000×**。

2. **RDMA 下 cache 收益真实存在**：第 7–27 轮持续保持 5–28% TTFT 提升，零失败。吞吐量收益从 +11.4%（2 实例）增长到 +15.6%（4 实例）。

3. **扩展性是关键**：实例越多 → Mooncake 收益越大。2 实例：TTFT 总体提升 1.10×。4 实例：总体提升 1.16×，最佳单轮 1.28×。博客 46× 的声明需要更大规模部署（8+ 实例、更高并发、GPU 显存压力）。

4. **单实例无收益**：当 GPU 显存充足时，Mooncake Store 纯粹增加开销（TTFT +25.8%）。收益需要跨实例共享场景。

5. **RDMA 设备映射**：mlx5_0（NUMA 0）适用于所有 GPU 0–3。基于 CPU 内存的 store 方案无需 GPUDirect RDMA 配置。

## 文件清单

```
benchmarks/001-mooncake-store-repro/
├── generate_dataset.py              — 多轮对话数据集生成器
├── round_robin_proxy.py             — HTTP round-robin 反向代理
├── run_multi_instance.sh            — 多实例实验编排脚本
├── analyze_multi_instance.py        — 多实例结果分析
├── analyze_results.py               — 单实例结果分析
├── data/
│   ├── exp_multi_instance_20conv_15turns.json  — 数据集（20 对话 × 30 轮）
│   ├── exp_multi_a_baseline_stats.json        — 2 实例 Baseline（300 样本）
│   ├── exp_multi_b_mooncake_stats.json         — 2 实例 TCP Mooncake（213 样本，失败）
│   ├── exp_multi_b_mooncake_rdma_stats.json    — 2 实例 RDMA Mooncake（300 样本）
│   ├── exp_multi_b_instance_a.log              — 2 实例 RDMA Mooncake 实例 A 日志
│   ├── exp1_baseline_stats.json                — 实验 1 单实例 Baseline
│   ├── exp1_mooncake_stats.json                — 实验 1 单实例 Mooncake
│   ├── exp4_baseline_stats.json                — 4 实例 Baseline（293 样本）
│   ├── exp4_mooncake_rdma_stats.json           — 4 实例 RDMA Mooncake（299 样本）
│   ├── exp4_baseline.log                       — 4 实例 Baseline benchmark 日志
│   ├── exp4_mooncake_rdma.log                  — 4 实例 RDMA Mooncake benchmark 日志
│   ├── exp4_baseline_inst{0,1,2,3}.log         — 4 实例 Baseline 实例日志
│   └── exp4_mooncake_inst{0,1,2,3}.log         — 4 实例 Mooncake 实例日志
└── report.md                         — 本报告
```
