#!/usr/bin/env python3
"""Analyze benchmark results and generate comparison tables."""
import json
import os
import sys
from pathlib import Path


DATA_DIR = Path(__file__).parent / "data"


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        print(f"  Warning: Failed to load {path}: {e}")
        return None


def load_vllm_bench_result(path: Path) -> dict | None:
    """Load vllm bench serve result format."""
    data = load_json(path)
    if not data:
        return None
    # vllm bench serve saves in a specific format
    if "metrics" in data:
        m = data["metrics"]
        return {
            "ttft_mean_ms": m.get("ttft_mean", m.get("mean_ttft_ms")),
            "ttft_p50_ms": m.get("ttft_median", m.get("p50_ttft_ms")),
            "ttft_p99_ms": m.get("ttft_p99"),
            "tpot_mean_ms": m.get("tpot_mean", m.get("mean_tpot_ms")),
            "tpot_p50_ms": m.get("tpot_median", m.get("p50_tpot_ms")),
            "tpot_p99_ms": m.get("tpot_p99"),
            "throughput_rps": m.get("request_throughput"),
            "output_tps": m.get("output_throughput"),
            "num_prompts": m.get("num_requests"),
            "status": "ok",
        }
    return data


def extract_multi_turn_metrics(stats: dict) -> dict:
    """Extract metrics from multi-turn benchmark stats JSON."""
    result = {
        "config_name": stats.get("config_name", "unknown"),
        "status": stats.get("status", "unknown"),
        "num_conversations": stats.get("num_conversations"),
        "total_requests": stats.get("total_requests"),
        "total_failed": stats.get("total_failed"),
    }

    # Extract per-turn metrics
    if "per_turn_metrics" in stats:
        turns = {}
        for turn_data in stats["per_turn_metrics"]:
            turn_num = turn_data.get("turn", turn_data.get("turn_number", "?"))
            turns[turn_num] = {
                "ttft_mean_ms": turn_data.get("ttft_mean_ms", turn_data.get("mean_ttft_ms")),
                "ttft_p50_ms": turn_data.get("ttft_p50_ms", turn_data.get("median_ttft_ms")),
                "ttft_p99_ms": turn_data.get("ttft_p99_ms"),
                "tpot_mean_ms": turn_data.get("tpot_mean_ms", turn_data.get("mean_tpot_ms")),
                "tpot_p50_ms": turn_data.get("tpot_p50_ms", turn_data.get("median_tpot_ms")),
                "e2e_mean_ms": turn_data.get("e2e_mean_ms", turn_data.get("mean_e2e_ms")),
                "e2e_p50_ms": turn_data.get("e2e_p50_ms", turn_data.get("median_e2e_ms")),
                "num_requests": turn_data.get("num_requests"),
            }
        result["per_turn_metrics"] = turns

    # Overall metrics
    for key in ["overall_mean_ttft_ms", "overall_mean_tpot_ms", "overall_mean_e2e_ms",
                "mean_ttft_ms", "mean_tpot_ms", "mean_e2e_ms",
                "overall_throughput_rps", "request_throughput",
                "cache_hit_rate", "prefix_cache_hit_rate",
                "total_input_tokens", "total_output_tokens"]:
        if key in stats:
            result[key] = stats[key]

    return result


def analyze_exp1():
    """Analyze Experiment 1: Multi-turn Baseline vs Mooncake Store."""
    print("\n" + "=" * 70)
    print("  Experiment 1: Multi-turn Baseline vs Mooncake Store")
    print("=" * 70)

    baseline = load_json(DATA_DIR / "exp1_baseline_stats.json")
    mooncake = load_json(DATA_DIR / "exp1_mooncake_stats.json")

    if not baseline:
        print("  No baseline results found")
        return
    if not mooncake:
        print("  No Mooncake Store results found")
        return

    # Print comparison
    print(f"\n  {'Metric':<30} {'Baseline':>15} {'Mooncake':>15} {'Change':>12}")
    print(f"  {'-'*30} {'-'*15} {'-'*15} {'-'*12}")

    # Extract overall metrics
    def get_val(d, *keys):
        for k in keys:
            if k in d:
                v = d[k]
                if v is not None:
                    return v
        return None

    metrics_to_compare = [
        ("TTFT mean (ms)", "mean_ttft_ms", "overall_mean_ttft_ms"),
        ("TTFT p50 (ms)", "ttft_p50_ms", "overall_median_ttft_ms"),
        ("TPOT mean (ms)", "mean_tpot_ms", "overall_mean_tpot_ms"),
        ("E2E mean (ms)", "mean_e2e_ms", "overall_mean_e2e_ms"),
        ("Throughput (req/s)", "request_throughput", "overall_throughput_rps"),
        ("Cache hit rate", "cache_hit_rate", "prefix_cache_hit_rate"),
        ("Total requests", "total_requests"),
        ("Failed requests", "total_failed"),
    ]

    for label, *keys in metrics_to_compare:
        b_val = get_val(baseline, *keys)
        m_val = get_val(mooncake, *keys)

        if b_val is not None and m_val is not None:
            if isinstance(b_val, (int, float)) and isinstance(m_val, (int, float)):
                if b_val != 0:
                    change = ((m_val - b_val) / b_val) * 100
                    change_str = f"{change:+.1f}%"
                else:
                    change_str = "N/A"
                print(f"  {label:<30} {b_val:>15.2f} {m_val:>15.2f} {change_str:>12}")
            else:
                print(f"  {label:<30} {str(b_val):>15} {str(m_val):>15}")
        elif b_val is not None:
            print(f"  {label:<30} {str(b_val):>15} {'N/A':>15}")
        elif m_val is not None:
            print(f"  {label:<30} {'N/A':>15} {str(m_val):>15}")

    # Per-turn analysis
    if "per_turn_metrics" in baseline and "per_turn_metrics" in mooncake:
        print(f"\n  Per-turn TTFT comparison (ms):")
        print(f"  {'Turn':<8} {'Baseline TTFT':>15} {'Mooncake TTFT':>15} {'Speedup':>10}")
        print(f"  {'-'*8} {'-'*15} {'-'*15} {'-'*10}")

        for turn_num in sorted(set(baseline["per_turn_metrics"].keys()) &
                                set(mooncake["per_turn_metrics"].keys())):
            b_ttft = baseline["per_turn_metrics"][turn_num].get("ttft_mean_ms") or \
                     baseline["per_turn_metrics"][turn_num].get("ttft_p50_ms")
            m_ttft = mooncake["per_turn_metrics"][turn_num].get("ttft_mean_ms") or \
                     mooncake["per_turn_metrics"][turn_num].get("ttft_p50_ms")

            if b_ttft and m_ttft and b_ttft > 0:
                speedup = b_ttft / m_ttft
                print(f"  {turn_num:<8} {b_ttft:>15.1f} {m_ttft:>15.1f} {speedup:>10.1f}x")
            elif b_ttft or m_ttft:
                print(f"  {turn_num:<8} {b_ttft or 'N/A':>15} {m_ttft or 'N/A':>15}")


def analyze_exp2():
    """Analyze Experiment 2: Turn Scaling Study."""
    print("\n" + "=" * 70)
    print("  Experiment 2: Turn Scaling Study")
    print("=" * 70)

    results = {}
    for turns in [3, 10, 20, 30]:
        stats = load_json(DATA_DIR / f"exp2_mooncake_{turns}turns_stats.json")
        if stats:
            results[turns] = stats

    if not results:
        print("  No results found")
        return

    print(f"\n  {'Metric':<25}", end="")
    for turns in sorted(results.keys()):
        print(f" {turns:>8} turns", end="")
    print()
    print(f"  {'-'*25}", end="")
    for _ in results:
        print(f" {'-'*12}", end="")
    print()

    metrics = [
        ("TTFT mean (ms)", "mean_ttft_ms", "overall_mean_ttft_ms"),
        ("E2E mean (ms)", "mean_e2e_ms", "overall_mean_e2e_ms"),
        ("Throughput (req/s)", "request_throughput", "overall_throughput_rps"),
        ("Cache hit rate", "cache_hit_rate", "prefix_cache_hit_rate"),
    ]

    for label, *keys in metrics:
        print(f"  {label:<25}", end="")
        for turns in sorted(results.keys()):
            val = None
            for k in keys:
                if k in results[turns]:
                    val = results[turns][k]
                    break
            if val is not None:
                if isinstance(val, float):
                    print(f" {val:>12.2f}", end="")
                else:
                    print(f" {str(val):>12}", end="")
            else:
                print(f" {'N/A':>12}", end="")
        print()


def analyze_exp3():
    """Analyze Experiment 3: Single-turn Overhead."""
    print("\n" + "=" * 70)
    print("  Experiment 3: Single-turn Overhead Measurement")
    print("=" * 70)

    # Try both vllm bench format and manual stats
    baseline_files = [
        DATA_DIR / "exp3_baseline_bench.json",
        DATA_DIR / "exp3_baseline_stats.json",
    ]
    mooncake_files = [
        DATA_DIR / "exp3_mooncake_bench.json",
        DATA_DIR / "exp3_mooncake_stats.json",
    ]

    baseline = None
    mooncake = None
    for f in baseline_files:
        if f.exists():
            baseline = load_json(f)
            if baseline:
                break

    for f in mooncake_files:
        if f.exists():
            mooncake = load_json(f)
            if mooncake:
                break

    if not baseline:
        print("  No baseline results found")
        return
    if not mooncake:
        print("  No Mooncake Store results found")
        return

    # Handle different result formats
    def extract_bench_metrics(data):
        if "metrics" in data:
            return data["metrics"]
        return data

    b_m = extract_bench_metrics(baseline)
    m_m = extract_bench_metrics(mooncake)

    print(f"\n  {'Metric':<30} {'Baseline':>15} {'Mooncake':>15} {'Overhead':>12}")
    print(f"  {'-'*30} {'-'*15} {'-'*15} {'-'*12}")

    for label, b_key, m_key in [
        ("TTFT mean (ms)", "ttft_mean", "ttft_mean"),
        ("TPOT mean (ms)", "tpot_mean", "tpot_mean"),
        ("Throughput (req/s)", "request_throughput", "request_throughput"),
        ("Output throughput (tps)", "output_throughput", "output_throughput"),
    ]:
        b_val = b_m.get(b_key)
        m_val = m_m.get(m_key)
        if b_val and m_val:
            overhead = ((m_val - b_val) / b_val) * 100
            print(f"  {label:<30} {b_val:>15.2f} {m_val:>15.2f} {overhead:>+11.1f}%")


def main():
    print("\n" + "=" * 70)
    print("  Mooncake Store Reproduction - Results Analysis")
    print("=" * 70)
    print(f"  Data directory: {DATA_DIR}")

    # List available data files
    if DATA_DIR.exists():
        files = sorted(DATA_DIR.glob("*.json"))
        if files:
            print(f"\n  Available result files:")
            for f in files:
                size = f.stat().st_size
                print(f"    {f.name} ({size:,} bytes)")
        else:
            print("\n  No result files found yet. Run experiments first.")
            return
    else:
        print("\n  Data directory does not exist. Run experiments first.")
        return

    analyze_exp1()
    analyze_exp2()
    analyze_exp3()

    print("\n" + "=" * 70)
    print("  Analysis complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
