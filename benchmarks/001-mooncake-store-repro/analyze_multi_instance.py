#!/usr/bin/env python3
"""Analyze multi-instance round-robin benchmark results.

Compares Run A (prefix caching only) vs Run B (Mooncake Store shared pool)
when requests are round-robin routed across two vLLM instances.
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


def compute_turn_stats(records: list[dict]) -> dict:
    """Compute per-turn and overall metrics from benchmark request records."""
    if not records:
        return {}

    # Group by turn number
    by_turn = {}
    for r in records:
        turn = r.get("input_num_turns", r.get("turn", 0))
        by_turn.setdefault(turn, []).append(r)

    per_turn = {}
    for turn_num in sorted(by_turn.keys()):
        recs = by_turn[turn_num]
        ttfts = [r["ttft_ms"] for r in recs if "ttft_ms" in r]
        tpots = [r["tpot_ms"] for r in recs if "tpot_ms" in r]
        lats = [r["latency_ms"] for r in recs if "latency_ms" in r]
        per_turn[turn_num] = {
            "num_requests": len(recs),
            "ttft_mean_ms": sum(ttfts) / len(ttfts) if ttfts else None,
            "ttft_p50_ms": sorted(ttfts)[len(ttfts) // 2] if ttfts else None,
            "tpot_mean_ms": sum(tpots) / len(tpots) if tpots else None,
            "e2e_mean_ms": sum(lats) / len(lats) if lats else None,
            "e2e_p50_ms": sorted(lats)[len(lats) // 2] if lats else None,
        }

    # Overall
    all_ttft = [r["ttft_ms"] for r in records if "ttft_ms" in r]
    all_tpot = [r["tpot_ms"] for r in records if "tpot_ms" in r]
    all_lat = [r["latency_ms"] for r in records if "latency_ms" in r]

    total_time_s = max(r.get("start_time", 0) for r in records) - min(r.get("start_time", 0) for r in records) if records else 1
    throughput = len(records) / total_time_s if total_time_s > 0 else 0

    return {
        "total_requests": len(records),
        "total_failed": sum(1 for r in records if r.get("failed", False)),
        "mean_ttft_ms": sum(all_ttft) / len(all_ttft) if all_ttft else None,
        "p50_ttft_ms": sorted(all_ttft)[len(all_ttft) // 2] if all_ttft else None,
        "p99_ttft_ms": sorted(all_ttft)[int(len(all_ttft) * 0.99)] if all_ttft else None,
        "mean_tpot_ms": sum(all_tpot) / len(all_tpot) if all_tpot else None,
        "mean_e2e_ms": sum(all_lat) / len(all_lat) if all_lat else None,
        "p50_e2e_ms": sorted(all_lat)[len(all_lat) // 2] if all_lat else None,
        "throughput_rps": throughput,
        "per_turn_metrics": per_turn,
    }


def analyze():
    print("\n" + "=" * 70)
    print("  Multi-Instance Round-Robin: Baseline vs Mooncake Store")
    print("=" * 70)

    # Load results - the stats file is a list of request records
    baseline_raw = load_json(DATA_DIR / "exp_multi_a_baseline_stats.json")
    mooncake_raw = load_json(DATA_DIR / "exp_multi_b_mooncake_stats.json")

    if not baseline_raw:
        print("\n  No baseline results found at exp_multi_a_baseline_stats.json")
    if not mooncake_raw:
        print("\n  No Mooncake results found at exp_multi_b_mooncake_stats.json")
    if not baseline_raw or not mooncake_raw:
        print("\n  Cannot compare. Check if experiments completed.")
        return

    # Handle both list-of-records and pre-computed stats formats
    if isinstance(baseline_raw, list):
        baseline = compute_turn_stats(baseline_raw)
    else:
        baseline = baseline_raw

    if isinstance(mooncake_raw, list):
        mooncake = compute_turn_stats(mooncake_raw)
    else:
        mooncake = mooncake_raw

    # ── Overall comparison ──
    print(f"\n  {'Metric':<30} {'Baseline':>15} {'Mooncake':>15} {'Change':>12}")
    print(f"  {'-'*30} {'-'*15} {'-'*15} {'-'*12}")

    comparisons = [
        ("Total requests", "total_requests"),
        ("Failed requests", "total_failed"),
        ("TTFT mean (ms)", "mean_ttft_ms"),
        ("TTFT p50 (ms)", "p50_ttft_ms"),
        ("TTFT p99 (ms)", "p99_ttft_ms"),
        ("TPOT mean (ms)", "mean_tpot_ms"),
        ("E2E mean (ms)", "mean_e2e_ms"),
        ("E2E p50 (ms)", "p50_e2e_ms"),
        ("Throughput (req/s)", "throughput_rps"),
    ]

    for label, key in comparisons:
        b_val = baseline.get(key)
        m_val = mooncake.get(key)
        if b_val is not None and m_val is not None:
            if isinstance(b_val, (int, float)) and isinstance(m_val, (int, float)) and b_val != 0:
                change = ((m_val - b_val) / b_val) * 100
                print(f"  {label:<30} {b_val:>15.2f} {m_val:>15.2f} {change:>+11.1f}%")
            else:
                print(f"  {label:<30} {str(b_val):>15} {str(m_val):>15}")
        elif b_val is not None:
            print(f"  {label:<30} {str(b_val):>15} {'N/A':>15}")
        elif m_val is not None:
            print(f"  {label:<30} {'N/A':>15} {str(m_val):>15}")

    # ── Per-turn TTFT comparison ──
    b_turns = baseline.get("per_turn_metrics", {})
    m_turns = mooncake.get("per_turn_metrics", {})

    if b_turns and m_turns:
        print(f"\n  Per-turn TTFT comparison (ms):")
        print(f"  {'Turn':<6} {'#Reqs':<8} {'Baseline TTFT':>15} {'Mooncake TTFT':>15} {'Speedup':>10} {'Δ%':>8}")
        print(f"  {'-'*6} {'-'*8} {'-'*15} {'-'*15} {'-'*10} {'-'*8}")

        for turn_num in sorted(set(b_turns.keys()) & set(m_turns.keys())):
            b = b_turns[turn_num]
            m = m_turns[turn_num]
            b_ttft = b.get("ttft_mean_ms")
            m_ttft = m.get("ttft_mean_ms")
            n_reqs = b.get("num_requests", "?")

            if b_ttft and m_ttft and b_ttft > 0:
                speedup = b_ttft / m_ttft
                change = ((m_ttft - b_ttft) / b_ttft) * 100
                print(f"  {turn_num:<6} {n_reqs:<8} {b_ttft:>15.1f} {m_ttft:>15.1f} {speedup:>9.2f}x {change:>+7.1f}%")
            elif b_ttft or m_ttft:
                print(f"  {turn_num:<6} {n_reqs:<8} {b_ttft or 'N/A':>15} {m_ttft or 'N/A':>15}")

    # ── Per-turn E2E comparison ──
    if b_turns and m_turns:
        print(f"\n  Per-turn E2E latency comparison (ms):")
        print(f"  {'Turn':<6} {'Baseline E2E':>15} {'Mooncake E2E':>15} {'Speedup':>10}")
        print(f"  {'-'*6} {'-'*15} {'-'*15} {'-'*10}")

        for turn_num in sorted(set(b_turns.keys()) & set(m_turns.keys())):
            b_e2e = b_turns[turn_num].get("e2e_mean_ms")
            m_e2e = m_turns[turn_num].get("e2e_mean_ms")
            if b_e2e and m_e2e and b_e2e > 0:
                speedup = b_e2e / m_e2e
                print(f"  {turn_num:<6} {b_e2e:>15.1f} {m_e2e:>15.1f} {speedup:>9.2f}x")

    # ── Blog claim comparison ──
    print(f"\n  {'='*70}")
    print(f"  Blog Claim Comparison")
    print(f"  {'='*70}")
    b_ttft = baseline.get("mean_ttft_ms") or 0
    m_ttft = mooncake.get("mean_ttft_ms") or 0
    b_e2e = baseline.get("mean_e2e_ms") or 0
    m_e2e = mooncake.get("mean_e2e_ms") or 0
    b_tput = baseline.get("throughput_rps") or 0
    m_tput = mooncake.get("throughput_rps") or 0

    print(f"  {'Claim':<35} {'Blog':>12} {'Measured':>12}")
    print(f"  {'-'*35} {'-'*12} {'-'*12}")

    if b_ttft > 0 and m_ttft > 0:
        ttft_improvement = b_ttft / m_ttft
        print(f"  {'TTFT improvement':<35} {'46x':>12} {ttft_improvement:>11.1f}x")

    if b_e2e > 0 and m_e2e > 0:
        e2e_improvement = b_e2e / m_e2e
        print(f"  {'E2E latency improvement':<35} {'8.6x':>12} {e2e_improvement:>11.1f}x")

    if b_tput > 0 and m_tput > 0:
        tput_improvement = m_tput / b_tput
        print(f"  {'Throughput improvement':<35} {'3.8x':>12} {tput_improvement:>11.1f}x")

    print(f"  {'Cache hit rate (baseline)':<35} {'1.7%':>12} {'see logs':>12}")
    print(f"  {'Cache hit rate (mooncake)':<35} {'92.2%':>12} {'see logs':>12}")

    print(f"\n  Note: Check server logs for cache hit rates:")
    print(f"    {DATA_DIR}/exp_multi_a_instance_a.log")
    print(f"    {DATA_DIR}/exp_multi_b_instance_a.log")

    print(f"\n{'='*70}")


if __name__ == "__main__":
    analyze()
