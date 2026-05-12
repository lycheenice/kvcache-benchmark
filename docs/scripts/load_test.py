#!/usr/bin/env python3
"""
Load test tool: replay multi-turn SWE-bench agentic traces against an
OpenAI-compatible endpoint with configurable concurrency.

Measures TTFT, TPOT, latency, throughput, and KV cache hit rate.
"""

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp
import numpy as np
from tqdm.asyncio import tqdm


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class RequestMetric:
    trial_idx: int
    turn_idx: int
    status: str  # "success" | "error"
    latency_ms: float
    ttft_ms: float
    tpot_ms: float  # avg time between output tokens
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    output_tokens: int  # actual tokens received (may differ from completion_tokens)
    error_msg: str = ""

    @property
    def cache_hit_rate(self) -> float:
        if self.prompt_tokens > 0:
            return self.cached_tokens / self.prompt_tokens
        return 0.0


@dataclass
class MetricsAccumulator:
    """Thread-safe metrics accumulator (only accessed from asyncio coroutines)."""
    requests: list[RequestMetric] = field(default_factory=list)
    start_time: float = 0.0
    end_time: float = 0.0

    def add(self, m: RequestMetric):
        self.requests.append(m)

    @property
    def total(self) -> int:
        return len(self.requests)

    @property
    def succeeded(self) -> int:
        return sum(1 for r in self.requests if r.status == "success")

    @property
    def failed(self) -> int:
        return sum(1 for r in self.requests if r.status != "success")

    @property
    def elapsed(self) -> float:
        return self.end_time - self.start_time

    @property
    def overall_cache_rate(self) -> float:
        total_prompt = sum(r.prompt_tokens for r in self.requests if r.status == "success")
        total_cached = sum(r.cached_tokens for r in self.requests if r.status == "success")
        return total_cached / total_prompt if total_prompt > 0 else 0.0

    def percentiles(self, values: list[float]) -> dict:
        if not values:
            return {"p50": 0, "p90": 0, "p99": 0, "mean": 0, "min": 0, "max": 0}
        arr = np.array(values)
        return {
            "p50": float(np.percentile(arr, 50)),
            "p90": float(np.percentile(arr, 90)),
            "p99": float(np.percentile(arr, 99)),
            "mean": float(np.mean(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def load_trials(path: str, max_trials: int | None, max_turns: int | None) -> list[list[dict]]:
    """Load multi-turn conversation traces.

    Each trial becomes a list of messages in OpenAI chat-completion format
    (role: user/assistant). Only the "human" turns are sent as requests;
    "gpt" turns are added to the history after we receive a real response.
    """
    with open(path) as f:
        raw = json.load(f)

    trials: list[list[dict]] = []
    for record in raw[:max_trials]:
        messages: list[dict] = []
        for turn in record["conversations"]:
            role = "user" if turn["from"] == "human" else "assistant"
            if role == "assistant" and len(messages) == 0:
                # Skip leading assistant messages (shouldn't happen)
                continue
            messages.append({"role": role, "content": turn["value"]})
        if max_turns is not None:
            # Keep at most max_turns user turns (×2 for user+assistant)
            messages = messages[: max_turns * 2]
        if messages:
            trials.append(messages)

    return trials


# ---------------------------------------------------------------------------
# Streaming request
# ---------------------------------------------------------------------------

async def send_request_streaming(
    session: aiohttp.ClientSession,
    endpoint: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    timeout: int,
) -> RequestMetric:
    """Send a chat completion request with SSE streaming, measuring TTFT and TPOT."""
    url = f"{endpoint.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
    }

    t_start = time.monotonic()
    ttft_ms = 0.0
    tpot_intervals: list[float] = []
    last_token_ts = t_start
    completion_tokens = 0
    output_content = ""
    usage = {}

    try:
        timeout_obj = aiohttp.ClientTimeout(total=timeout)
        async with session.post(url, json=payload, timeout=timeout_obj) as resp:
            if resp.status != 200:
                body = await resp.text()
                elapsed = (time.monotonic() - t_start) * 1000
                return RequestMetric(
                    trial_idx=-1, turn_idx=-1, status="error",
                    latency_ms=elapsed, ttft_ms=0, tpot_ms=0,
                    prompt_tokens=0, completion_tokens=0, cached_tokens=0,
                    output_tokens=0, error_msg=f"HTTP {resp.status}: {body[:200]}",
                )

            async for line in resp.content:
                line = line.decode("utf-8").strip()
                if not line or not line.startswith("data:"):
                    continue

                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break

                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                now = time.monotonic()

                choices = chunk.get("choices", [])
                if choices:
                    delta = choices[0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        if completion_tokens == 0:
                            ttft_ms = (now - t_start) * 1000
                        else:
                            tpot_intervals.append((now - last_token_ts) * 1000)
                        last_token_ts = now
                        completion_tokens += 1
                        output_content += content

                u = chunk.get("usage")
                if u:
                    usage = u

        elapsed = (time.monotonic() - t_start) * 1000
        return RequestMetric(
            trial_idx=-1, turn_idx=-1,
            status="success",
            latency_ms=elapsed,
            ttft_ms=ttft_ms,
            tpot_ms=np.mean(tpot_intervals).item() if tpot_intervals else 0.0,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=completion_tokens,
            cached_tokens=usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
            output_tokens=completion_tokens,
        )

    except asyncio.TimeoutError:
        elapsed = (time.monotonic() - t_start) * 1000
        return RequestMetric(
            trial_idx=-1, turn_idx=-1, status="error",
            latency_ms=elapsed, ttft_ms=0, tpot_ms=0,
            prompt_tokens=0, completion_tokens=0, cached_tokens=0,
            output_tokens=0, error_msg="timeout",
        )
    except Exception as e:
        elapsed = (time.monotonic() - t_start) * 1000
        return RequestMetric(
            trial_idx=-1, turn_idx=-1, status="error",
            latency_ms=elapsed, ttft_ms=0, tpot_ms=0,
            prompt_tokens=0, completion_tokens=0, cached_tokens=0,
            output_tokens=0, error_msg=str(e)[:200],
        )


# ---------------------------------------------------------------------------
# Trial runner
# ---------------------------------------------------------------------------

async def run_trial(
    session: aiohttp.ClientSession,
    trial_idx: int,
    messages: list[dict],
    sem: asyncio.Semaphore,
    endpoint: str,
    model: str,
    max_tokens: int,
    timeout: int,
    metrics: MetricsAccumulator,
    pbar: tqdm | None,
    stream: bool,
) -> None:
    """Replay a single multi-turn trial.

    Walks through all messages in order, building conversation history.
    Sends API requests only for "user" turns (measuring serving perf).
    Original "assistant" turns from the trace are appended to history
    so subsequent prompts have coherent context.
    """
    history: list[dict] = []
    turn_idx = 0

    for msg in messages:
        history.append(msg)

        if msg["role"] == "user":
            async with sem:
                metric = await send_request_streaming(
                    session, endpoint, model, history, max_tokens, timeout,
                )

            metric.trial_idx = trial_idx
            metric.turn_idx = turn_idx
            metrics.add(metric)
            turn_idx += 1

            if pbar:
                pbar.update(1)
                cache_pct = metric.cache_hit_rate * 100
                pbar.set_postfix_str(
                    f"cache={cache_pct:.0f}% ttft={metric.ttft_ms:.0f}ms "
                    f"lat={metric.latency_ms:.0f}ms"
                )
        # else: assistant message from trace, appended to history for context,
        # but no API call is made — we use the original trace content.


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

async def run(
    dataset: str,
    endpoint: str,
    model: str,
    concurrency: int,
    max_trials: int | None,
    max_turns: int | None,
    max_tokens: int,
    timeout: int,
    stream: bool,
) -> MetricsAccumulator:
    trials = load_trials(dataset, max_trials, max_turns)
    total_requests = sum(
        sum(1 for m in t if m["role"] == "user") for t in trials
    )

    print(f"Loaded {len(trials)} trials, ~{total_requests} requests")
    print(f"Endpoint: {endpoint}  Model: {model}  Concurrency: {concurrency}")
    print(f"Max tokens/request: {max_tokens}  Timeout: {timeout}s")
    print()

    sem = asyncio.Semaphore(concurrency)
    metrics = MetricsAccumulator()

    connector = aiohttp.TCPConnector(limit=concurrency + 10, limit_per_host=concurrency + 10)
    async with aiohttp.ClientSession(connector=connector) as session:
        metrics.start_time = time.monotonic()

        pbar = tqdm(total=total_requests, unit="req", desc="Replaying")

        # Launch all trials concurrently; the semaphore governs in-flight requests
        tasks = [
            run_trial(
                session, i, msgs, sem, endpoint, model,
                max_tokens, timeout, metrics, pbar, stream,
            )
            for i, msgs in enumerate(trials)
        ]
        await asyncio.gather(*tasks)

        pbar.close()
        metrics.end_time = time.monotonic()

    return metrics


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_report(metrics: MetricsAccumulator):
    success = [r for r in metrics.requests if r.status == "success"]
    if not success:
        print("No successful requests.")
        return

    latencies = [r.latency_ms for r in success]
    ttfts = [r.ttft_ms for r in success if r.ttft_ms > 0]
    tpots = [r.tpot_ms for r in success if r.tpot_ms > 0]
    cache_rates = [r.cache_hit_rate for r in success]

    lat_p = metrics.percentiles(latencies)
    ttft_p = metrics.percentiles(ttfts)
    tpot_p = metrics.percentiles(tpots)

    total_prompt = sum(r.prompt_tokens for r in success)
    total_cached = sum(r.cached_tokens for r in success)
    total_completion = sum(r.completion_tokens for r in success)

    elapsed = metrics.elapsed
    req_per_sec = len(success) / elapsed if elapsed > 0 else 0
    tok_per_sec = total_completion / elapsed if elapsed > 0 else 0

    print()
    print("=" * 72)
    print("  LOAD TEST RESULTS")
    print("=" * 72)
    print(f"  Duration:           {elapsed:,.1f}s")
    print(f"  Requests:           {metrics.total} ({metrics.succeeded} OK, {metrics.failed} ERR)")
    print(f"  Throughput:         {req_per_sec:,.1f} req/s, {tok_per_sec:,.0f} tok/s")
    print()
    print(f"  --- Cache ---")
    print(f"  Total prompt tokens:  {total_prompt:,.0f}")
    print(f"  Total cached tokens:  {total_cached:,.0f}")
    print(f"  Overall cache rate:   {metrics.overall_cache_rate*100:.1f}%")
    print(f"  Per-request cache rate: P50={np.percentile(cache_rates,50):.1f}%  "
          f"P90={np.percentile(cache_rates,90):.1f}%  P99={np.percentile(cache_rates,99):.1f}%")
    print()
    print(f"  --- Latency (ms) ---")
    print(f"  E2E:    mean={lat_p['mean']:,.0f}  P50={lat_p['p50']:,.0f}  "
          f"P90={lat_p['p90']:,.0f}  P99={lat_p['p99']:,.0f}")
    if ttfts:
        print(f"  TTFT:   mean={ttft_p['mean']:,.0f}  P50={ttft_p['p50']:,.0f}  "
              f"P90={ttft_p['p90']:,.0f}  P99={ttft_p['p99']:,.0f}")
    if tpots:
        print(f"  TPOT:   mean={tpot_p['mean']:,.1f}  P50={tpot_p['p50']:,.1f}  "
              f"P90={tpot_p['p90']:,.1f}  P99={tpot_p['p99']:,.1f}")
    print()

    # Per-turn cache breakdown (first 20 turns)
    turn_cache: dict[int, list[float]] = {}
    for r in success:
        turn_cache.setdefault(r.turn_idx, []).append(r.cache_hit_rate)

    if len(turn_cache) > 1:
        print(f"  --- Cache Rate by Turn ---")
        print(f"  {'Turn':<6} {'N':<6} {'Avg Cache%':<12} {'Median%':<10}")
        for turn_idx in sorted(turn_cache.keys())[:30]:
            rates = turn_cache[turn_idx]
            avg = np.mean(rates) * 100
            med = np.median(rates) * 100
            print(f"  {turn_idx+1:<6} {len(rates):<6} {avg:<12.1f} {med:<10.1f}")

    print("=" * 72)

    # Error summary
    errors = [r for r in metrics.requests if r.status != "success"]
    if errors:
        print(f"\n  Errors ({len(errors)}):")
        from collections import Counter
        err_counts = Counter(r.error_msg[:80] for r in errors)
        for msg, count in err_counts.most_common(5):
            print(f"    [{count}x] {msg}")


def save_results(metrics: MetricsAccumulator, path: str):
    """Save per-request metrics as JSON lines."""
    records = []
    for r in metrics.requests:
        records.append({
            "trial_idx": r.trial_idx,
            "turn_idx": r.turn_idx,
            "status": r.status,
            "latency_ms": r.latency_ms,
            "ttft_ms": r.ttft_ms,
            "tpot_ms": r.tpot_ms,
            "prompt_tokens": r.prompt_tokens,
            "completion_tokens": r.completion_tokens,
            "cached_tokens": r.cached_tokens,
            "cache_hit_rate": r.cache_hit_rate,
            "error_msg": r.error_msg,
        })
    with open(path, "w") as f:
        json.dump(records, f, indent=2)
    print(f"Results saved to {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Load test: replay SWE-bench traces against an LLM endpoint"
    )
    parser.add_argument(
        "--dataset", required=True,
        help="Path to the JSON trace file (e.g. data/codex_swebenchpro_traces/codex_swebenchpro.json)",
    )
    parser.add_argument(
        "--endpoint", default="http://106.75.235.215:8088/v1",
        help="OpenAI-compatible API base URL",
    )
    parser.add_argument(
        "--model", default="GLM-5.1-FP8",
        help="Model name to send in requests",
    )
    parser.add_argument(
        "--concurrency", type=int, default=4,
        help="Max concurrent in-flight requests (default: 4)",
    )
    parser.add_argument(
        "--max-trials", type=int, default=None,
        help="Cap number of trials to replay (default: all)",
    )
    parser.add_argument(
        "--max-turns", type=int, default=None,
        help="Cap turns per trial (default: all)",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=512,
        help="Max output tokens per request (default: 512)",
    )
    parser.add_argument(
        "--timeout", type=int, default=120,
        help="Per-request timeout in seconds (default: 120)",
    )
    parser.add_argument(
        "--stream", action="store_true", default=True,
        help="Use streaming responses for accurate TTFT (default: True)",
    )
    parser.add_argument(
        "--no-stream", dest="stream", action="store_false",
        help="Use non-streaming responses",
    )
    parser.add_argument(
        "--output", default=None,
        help="Save per-request metrics to JSON file",
    )

    args = parser.parse_args()

    if not Path(args.dataset).exists():
        print(f"Dataset not found: {args.dataset}", file=sys.stderr)
        sys.exit(1)

    metrics = asyncio.run(run(
        dataset=args.dataset,
        endpoint=args.endpoint,
        model=args.model,
        concurrency=args.concurrency,
        max_trials=args.max_trials,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        stream=args.stream,
    ))

    print_report(metrics)

    if args.output:
        save_results(metrics, args.output)


if __name__ == "__main__":
    main()
