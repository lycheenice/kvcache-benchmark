#!/usr/bin/env python3
"""Analyze SWE-bench real dataset benchmark results.

Compares Baseline (prefix cache only) vs Mooncake Store (RDMA)
with real agentic coding traces from codex_swebenchpro.
"""
import json
import sys
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"


def load_json(path: Path):
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        print(f"  Warning: Failed to load {path}: {e}")
        return None


def compute_stats(records: list[dict]) -> dict:
    if not records:
        return {}

    by_turn = {}
    for r in records:
        turn = r.get("input_num_turns", r.get("turn", 0))
        by_turn.setdefault(turn, []).append(r)

    per_turn = {}
    for turn_num in sorted(by_turn.keys()):
        recs = by_turn[turn_num]
        ttfts = [r["ttft_ms"] for r in recs if "ttft_ms" in r]
        lats = [r["latency_ms"] for r in recs if "latency_ms" in r]
        cached = [r.get("approx_cached_percent", 0) for r in recs]
        per_turn[turn_num] = {
            "num_requests": len(recs),
            "ttft_mean_ms": sum(ttfts) / len(ttfts) if ttfts else None,
            "ttft_p50_ms": sorted(ttfts)[len(ttfts) // 2] if ttfts else None,
            "e2e_mean_ms": sum(lats) / len(lats) if lats else None,
            "cached_mean": sum(cached) / len(cached) if cached else None,
        }

    all_ttft = [r["ttft_ms"] for r in records if "ttft_ms" in r]
    all_lat = [r["latency_ms"] for r in records if "latency_ms" in r]

    return {
        "total_requests": len(records),
        "total_failed": sum(1 for r in records if r.get("failed", False)),
        "mean_ttft_ms": sum(all_ttft) / len(all_ttft) if all_ttft else None,
        "p50_ttft_ms": sorted(all_ttft)[len(all_ttft) // 2] if all_ttft else None,
        "p99_ttft_ms": sorted(all_ttft)[int(len(all_ttft) * 0.99)] if all_ttft else None,
        "mean_e2e_ms": sum(all_lat) / len(all_lat) if all_lat else None,
        "throughput_rps": 0,  # computed from log
        "per_turn_metrics": per_turn,
    }


def analyze():
    print("\n" + "=" * 70)
    print("  SWE-bench Real Dataset: Baseline vs Mooncake Store (RDMA)")
    print("=" * 70)

    baseline_raw = load_json(DATA_DIR / "baseline_2inst_stats.json")
    mooncake_raw = load_json(DATA_DIR / "mooncake_2inst_stats.json")

    if not baseline_raw:
        print("\n  No baseline results found at baseline_2inst_stats.json")
    if not mooncake_raw:
        print("\n  No Mooncake results found at mooncake_2inst_stats.json")
    if not baseline_raw or not mooncake_raw:
        print("\n  Cannot compare. Check if experiments completed.")
        return

    baseline = compute_stats(baseline_raw) if isinstance(baseline_raw, list) else baseline_raw
    mooncake = compute_stats(mooncake_raw) if isinstance(mooncake_raw, list) else mooncake_raw

    # Extract throughput from logs
    for label, stats in [("Baseline", baseline), ("Mooncake", mooncake)]:
        log_file = DATA_DIR / f"{label.lower()}_2inst.log"
        if log_file.exists():
            with open(log_file) as f:
                for line in f:
                    if "requests per second" in line:
                        try:
                            rps = float(line.split("requests per second:")[1].strip().split()[0])
                            stats["throughput_rps"] = rps
                        except (ValueError, IndexError):
                            pass

    # ── Overall comparison ──
    print(f"\n  {'指标':<20} {'Baseline':>15} {'Mooncake RDMA':>15} {'变化':>12}")
    print(f"  {'-'*20} {'-'*15} {'-'*15} {'-'*12}")

    comparisons = [
        ("总请求数", "total_requests"),
        ("失败请求数", "total_failed"),
        ("TTFT 均值 (ms)", "mean_ttft_ms"),
        ("TTFT p50 (ms)", "p50_ttft_ms"),
        ("TTFT p99 (ms)", "p99_ttft_ms"),
        ("E2E 均值 (ms)", "mean_e2e_ms"),
        ("吞吐量 (req/s)", "throughput_rps"),
    ]

    for label, key in comparisons:
        b_val = baseline.get(key)
        m_val = mooncake.get(key)
        if b_val is not None and m_val is not None:
            if isinstance(b_val, (int, float)) and isinstance(m_val, (int, float)) and b_val != 0:
                change = ((m_val - b_val) / b_val) * 100
                print(f"  {label:<20} {b_val:>15.2f} {m_val:>15.2f} {change:>+11.1f}%")
            else:
                print(f"  {label:<20} {str(b_val):>15} {str(m_val):>15}")

    # ── Per-turn TTFT comparison ──
    b_turns = baseline.get("per_turn_metrics", {})
    m_turns = mooncake.get("per_turn_metrics", {})

    if b_turns and m_turns:
        print(f"\n  逐轮 TTFT 对比 (ms):")
        print(f"  {'轮次':<6} {'#请求':<8} {'Baseline TTFT':>15} {'Mooncake TTFT':>15} {'加速比':>10} {'Δ%':>8}")
        print(f"  {'-'*6} {'-'*8} {'-'*15} {'-'*15} {'-'*10} {'-'*8}")

        common_turns = sorted(set(b_turns.keys()) & set(m_turns.keys()))
        for turn_num in common_turns:
            b_ttft = b_turns[turn_num].get("ttft_mean_ms")
            m_ttft = m_turns[turn_num].get("ttft_mean_ms")
            n_reqs = b_turns[turn_num].get("num_requests", "?")

            if b_ttft and m_ttft and b_ttft > 0:
                speedup = b_ttft / m_ttft
                change = ((m_ttft - b_ttft) / b_ttft) * 100
                bold = "**" if speedup >= 1.10 else ""
                print(f"  {turn_num:<6} {n_reqs:<8} {b_ttft:>15.1f} {m_ttft:>15.1f} {bold}{speedup:>8.2f}×{bold} {change:>+7.1f}%")

    # ── Per-turn cached percentage ──
    if b_turns and m_turns:
        print(f"\n  逐轮 Cache 百分比:")
        print(f"  {'轮次':<6} {'Baseline Cached%':>18} {'Mooncake Cached%':>18}")
        print(f"  {'-'*6} {'-'*18} {'-'*18}")
        for turn_num in common_turns:
            b_cached = b_turns[turn_num].get("cached_mean")
            m_cached = m_turns[turn_num].get("cached_mean")
            if b_cached is not None and m_cached is not None:
                print(f"  {turn_num:<6} {b_cached:>17.1f}% {m_cached:>17.1f}%")

    # ── Blog claim comparison ──
    print(f"\n  {'='*70}")
    print(f"  博客声明对比")
    print(f"  {'='*70}")
    b_ttft = baseline.get("mean_ttft_ms") or 0
    m_ttft = mooncake.get("mean_ttft_ms") or 0
    b_tput = baseline.get("throughput_rps") or 0
    m_tput = mooncake.get("throughput_rps") or 0

    if b_ttft > 0 and m_ttft > 0:
        print(f"  TTFT 提升: {b_ttft/m_ttft:.2f}×")
    if b_tput > 0 and m_tput > 0:
        print(f"  吞吐量提升: {m_tput/b_tput:.2f}×")

    # ── Comparison with 001 synthetic experiment ──
    print(f"\n  {'='*70}")
    print(f"  与 001 合成数据实验对比")
    print(f"  {'='*70}")
    exp001_dir = Path(__file__).parent.parent / "001-mooncake-store-repro" / "data"
    exp001_rdma = load_json(exp001_dir / "exp_multi_b_mooncake_rdma_stats.json")
    exp001_base = load_json(exp001_dir / "exp_multi_a_baseline_stats.json")

    if exp001_base and exp001_rdma:
        e1_base_ttft = sum(r["ttft_ms"] for r in exp001_base) / len(exp001_base)
        e1_mc_ttft = sum(r["ttft_ms"] for r in exp001_rdma) / len(exp001_rdma)
        e1_speedup = e1_base_ttft / e1_mc_ttft if e1_mc_ttft > 0 else 0

        cur_speedup = b_ttft / m_ttft if m_ttft > 0 else 0

        print(f"  {'实验':<25} {'数据集':<15} {'Baseline TTFT':>15} {'Mooncake TTFT':>15} {'加速比':>10}")
        print(f"  {'-'*25} {'-'*15} {'-'*15} {'-'*15} {'-'*10}")
        print(f"  {'001 合成数据 (2-inst)':<25} {'随机文本':<15} {e1_base_ttft:>15.0f} {e1_mc_ttft:>15.0f} {e1_speedup:>9.2f}×")
        print(f"  {'002 真实数据 (2-inst)':<25} {'SWE-bench':<15} {b_ttft:>15.0f} {m_ttft:>15.0f} {cur_speedup:>9.2f}×")

    print(f"\n{'='*70}")


if __name__ == "__main__":
    analyze()
