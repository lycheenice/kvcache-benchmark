#!/usr/bin/env python3
"""Analyze 003 PD disaggregation benchmark results.

Compares 4 runs: baseline 4-inst, Mooncake 4-inst, PD 1P+1D, PD 2P+2D.
"""
import json
import statistics
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
EXP002_DIR = Path(__file__).parent.parent / "002-swebench-real" / "data"
EXP001_DIR = Path(__file__).parent.parent / "001-mooncake-store-repro" / "data"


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

    all_ttft = [r["ttft_ms"] for r in records if "ttft_ms" in r]
    all_lat = [r["latency_ms"] for r in records if "latency_ms" in r]
    all_tpot = [r["tpot_ms"] for r in records if "tpot_ms" in r]
    all_tokens = [r["input_num_tokens"] for r in records if "input_num_tokens" in r]

    by_turn = {}
    for r in records:
        turn = r.get("input_num_turns", r.get("turn", 0))
        by_turn.setdefault(turn, []).append(r)

    per_turn = {}
    for turn_num in sorted(by_turn.keys()):
        recs = by_turn[turn_num]
        ttfts = [r["ttft_ms"] for r in recs if "ttft_ms" in r]
        per_turn[turn_num] = {
            "num_requests": len(recs),
            "ttft_mean_ms": statistics.mean(ttfts) if ttfts else None,
            "ttft_p50_ms": sorted(ttfts)[len(ttfts) // 2] if ttfts else None,
        }

    return {
        "total_requests": len(records),
        "total_failed": sum(1 for r in records if r.get("failed", False)),
        "mean_ttft_ms": statistics.mean(all_ttft) if all_ttft else None,
        "p50_ttft_ms": sorted(all_ttft)[len(all_ttft) // 2] if all_ttft else None,
        "p99_ttft_ms": sorted(all_ttft)[int(len(all_ttft) * 0.99)] if all_ttft else None,
        "mean_e2e_ms": statistics.mean(all_lat) if all_lat else None,
        "mean_tpot_ms": statistics.mean(all_tpot) if all_tpot else None,
        "mean_input_tokens": statistics.mean(all_tokens) if all_tokens else None,
        "per_turn_metrics": per_turn,
    }


def extract_throughput(log_file: Path) -> float:
    if not log_file.exists():
        return 0
    import re
    with open(log_file) as f:
        for line in f:
            if "requests per second" in line:
                try:
                    raw = line.split("requests per second:")[1].strip().split()[0]
                    # Strip ANSI escape codes (e.g. 2.958[0m)
                    clean = re.sub(r'\x1b\[[0-9;]*m', '', raw)
                    return float(clean)
                except (ValueError, IndexError):
                    pass
    return 0


def analyze():
    print("\n" + "=" * 78)
    print("  003 PD Disaggregation Benchmark: Multi-Instance vs PD (30 concurrent)")
    print("=" * 78)

    runs = {
        "Baseline 4-inst": ("baseline_4inst", 4),
        "Mooncake 4-inst": ("mooncake_4inst", 4),
        "PD 1P+1D": ("pd_1p1d", 2),
        "PD 2P+2D": ("pd_2p2d", 4),
    }

    results = {}
    for label, (prefix, gpu_count) in runs.items():
        raw = load_json(DATA_DIR / f"{prefix}_stats.json")
        tput = extract_throughput(DATA_DIR / f"{prefix}.log")
        if raw and isinstance(raw, list):
            stats = compute_stats(raw)
            stats["throughput_rps"] = tput
            stats["gpu_count"] = gpu_count
            results[label] = stats
        else:
            print(f"\n  No results for: {label}")

    if not results:
        print("\n  No results found. Run experiments first.")
        return

    # ── Overall comparison ──
    print(f"\n  {'指标':<22}", end="")
    for label in results:
        print(f" {label:>18}", end="")
    print()
    print(f"  {'-'*22}", end="")
    for _ in results:
        print(f" {'-'*18}", end="")
    print()

    comparisons = [
        ("总请求数", "total_requests"),
        ("TTFT 均值 (ms)", "mean_ttft_ms"),
        ("TTFT p50 (ms)", "p50_ttft_ms"),
        ("TTFT p99 (ms)", "p99_ttft_ms"),
        ("E2E 均值 (ms)", "mean_e2e_ms"),
        ("TPOT 均值 (ms)", "mean_tpot_ms"),
        ("输入 tokens 均值", "mean_input_tokens"),
        ("吞吐量 (req/s)", "throughput_rps"),
        ("GPU 数量", "gpu_count"),
    ]

    for label_str, key in comparisons:
        vals = []
        for name, stats in results.items():
            v = stats.get(key)
            if v is not None:
                vals.append((name, v))
        if vals:
            print(f"  {label_str:<22}", end="")
            for name, stats in results.items():
                v = stats.get(key)
                if v is not None:
                    if isinstance(v, float):
                        print(f" {v:>18.2f}", end="")
                    else:
                        print(f" {str(v):>18}", end="")
                else:
                    print(f" {'—':>18}", end="")
            print()

    # ── GPU-normalized throughput ──
    print(f"\n  {'='*78}")
    print(f"  GPU 归一化吞吐量 (req/s per GPU)")
    print(f"  {'='*78}")
    for name, stats in results.items():
        tput = stats.get("throughput_rps", 0)
        gpus = stats.get("gpu_count", 1)
        if tput > 0:
            print(f"  {name:<22}  {tput:.3f} / {gpus} = {tput/gpus:.4f} req/s/GPU")

    # ── Per-turn TTFT comparison ──
    all_turns = {}
    for name, stats in results.items():
        for turn_num, turn_data in stats.get("per_turn_metrics", {}).items():
            all_turns.setdefault(turn_num, {})[name] = turn_data

    if all_turns:
        common_turns = sorted(
            t for t in all_turns
            if len(all_turns[t]) == len(results)
        )

        if common_turns:
            print(f"\n  {'='*78}")
            print(f"  逐轮 TTFT 对比 (ms)")
            print(f"  {'='*78}")
            header = f"  {'轮次':<6}"
            for name in results:
                short = name.split()[0][:8]
                header += f" {short:>12}"
            print(header)
            print(f"  {'-'*6}" + (" " + "-" * 12) * len(results))

            for turn_num in common_turns[:20]:
                line = f"  {turn_num:<6}"
                for name in results:
                    ttft = all_turns[turn_num].get(name, {}).get("ttft_mean_ms")
                    if ttft:
                        line += f" {ttft:>12.1f}"
                    else:
                        line += f" {'—':>12}"
                print(line)

    # ── Comparison with 002 ──
    print(f"\n  {'='*78}")
    print(f"  与 002 实验 (2-inst, 10 concurrent) 对比")
    print(f"  {'='*78}")

    e002_base = load_json(EXP002_DIR / "baseline_2inst_stats.json")
    e002_mc = load_json(EXP002_DIR / "mooncake_2inst_stats.json")

    print(f"  {'实验':<25} {'配置':<20} {'TTFT mean':>12} {'吞吐量':>12} {'GPU':>6}")
    print(f"  {'-'*25} {'-'*20} {'-'*12} {'-'*12} {'-'*6}")

    if e002_base and isinstance(e002_base, list):
        e002b_stats = compute_stats(e002_base)
        e002b_tput = extract_throughput(EXP002_DIR / "baseline_2inst.log")
        print(f"  {'002 Baseline':<25} {'2-inst, 10 conv':<20} {e002b_stats['mean_ttft_ms']:>12.0f} {e002b_tput:>12.3f} {'2':>6}")

    if e002_mc and isinstance(e002_mc, list):
        e002m_stats = compute_stats(e002_mc)
        e002m_tput = extract_throughput(EXP002_DIR / "mooncake_2inst.log")
        print(f"  {'002 Mooncake':<25} {'2-inst, 10 conv':<20} {e002m_stats['mean_ttft_ms']:>12.0f} {e002m_tput:>12.3f} {'2':>6}")

    for name, stats in results.items():
        ttft = stats.get("mean_ttft_ms", 0) or 0
        tput = stats.get("throughput_rps", 0) or 0
        gpus = stats.get("gpu_count", 0)
        print(f"  {('003 ' + name):<25} {f'{gpus}-inst, 30 conv':<20} {ttft:>12.0f} {tput:>12.3f} {gpus:>6}")

    print(f"\n{'='*78}")


if __name__ == "__main__":
    analyze()
