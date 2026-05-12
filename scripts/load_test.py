#!/usr/bin/env python3
"""
Load test tool: replay multi-turn SWE-bench agentic traces against an
OpenAI-compatible endpoint with configurable concurrency.

Measures latency, throughput, and KV cache hit rate — aligned with
server-side TensorRT-LLM Prometheus metrics for cross-validation.

Usage:
  python scripts/load_test.py --dataset data/codex_swebenchpro_traces/codex_swebenchpro.json

  # Observe cache hit rate under different concurrency levels:
  python scripts/load_test.py --concurrency 1  --max-trials 20 --save-content
  python scripts/load_test.py --concurrency 8  --max-trials 20 --save-content
  python scripts/load_test.py --concurrency 32 --max-trials 20 --save-content
"""

import argparse
import asyncio
import json
import os
import re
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
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    error_msg: str = ""
    # Full content (only populated when --save-content)
    input_messages: list[dict] | None = None
    output_content: str = ""

    @property
    def cache_hit_rate(self) -> float:
        if self.prompt_tokens > 0:
            return self.cached_tokens / self.prompt_tokens
        return 0.0


@dataclass
class PromMetrics:
    """Server-side KV cache metrics from Prometheus endpoint."""
    reused_blocks: int = 0
    missed_blocks: int = 0
    full_reused_blocks: int = 0
    partial_reused_blocks: int = 0
    used_blocks: int = 0
    free_blocks: int = 0
    max_blocks: int = 0
    hit_rate_gauge: float = 0.0
    alloc_new_blocks: int = 0
    alloc_gen_blocks: int = 0

    @property
    def block_hit_rate(self) -> float:
        total = self.reused_blocks + self.missed_blocks
        return self.reused_blocks / total if total > 0 else 0.0

    @property
    def utilization(self) -> float:
        return self.used_blocks / self.max_blocks if self.max_blocks > 0 else 0.0

    @classmethod
    def from_text(cls, text: str) -> "PromMetrics":
        def get(name: str) -> float:
            m = re.search(rf'{name}\{{.*?\}}\s+([\d.e+-]+)', text)
            return float(m.group(1)) if m else 0.0
        return cls(
            reused_blocks=int(get("trtllm_kv_cache_reused_blocks_total")),
            missed_blocks=int(get("trtllm_kv_cache_missed_blocks_total")),
            full_reused_blocks=int(get("trtllm_kv_cache_iter_full_reused_blocks_total")),
            partial_reused_blocks=int(get("trtllm_kv_cache_iter_partial_reused_blocks_total")),
            used_blocks=int(get("trtllm_kv_cache_used_blocks")),
            free_blocks=int(get("trtllm_kv_cache_free_blocks")),
            max_blocks=int(get("trtllm_kv_cache_max_blocks")),
            hit_rate_gauge=get("trtllm_kv_cache_hit_rate"),
            alloc_new_blocks=int(get("trtllm_kv_cache_iter_missed_blocks_total")),
            alloc_gen_blocks=int(get("trtllm_kv_cache_gen_alloc_blocks_total")),
        )

    def delta(self, before: "PromMetrics") -> "PromMetrics":
        """Compute delta from *before* snapshot to *self* (after)."""
        return PromMetrics(
            reused_blocks=self.reused_blocks - before.reused_blocks,
            missed_blocks=self.missed_blocks - before.missed_blocks,
            full_reused_blocks=self.full_reused_blocks - before.full_reused_blocks,
            partial_reused_blocks=self.partial_reused_blocks - before.partial_reused_blocks,
            used_blocks=self.used_blocks,  # gauge, use latest
            free_blocks=self.free_blocks,
            max_blocks=self.max_blocks,
            hit_rate_gauge=self.hit_rate_gauge,
            alloc_new_blocks=self.alloc_new_blocks - before.alloc_new_blocks,
            alloc_gen_blocks=self.alloc_gen_blocks - before.alloc_gen_blocks,
        )


@dataclass
class MetricsAccumulator:
    requests: list[RequestMetric] = field(default_factory=list)
    start_time: float = 0.0
    end_time: float = 0.0
    prom_before: PromMetrics | None = None
    prom_after: PromMetrics | None = None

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
        return self.total - self.succeeded

    @property
    def elapsed(self) -> float:
        return self.end_time - self.start_time

    @property
    def overall_cache_rate(self) -> float:
        total_prompt = sum(r.prompt_tokens for r in self.requests if r.status == "success")
        total_cached = sum(r.cached_tokens for r in self.requests if r.status == "success")
        return total_cached / total_prompt if total_prompt > 0 else 0.0

    @property
    def prom_delta(self) -> PromMetrics | None:
        if self.prom_before and self.prom_after:
            return self.prom_after.delta(self.prom_before)
        return None

    def percentiles(self, values: list[float]) -> dict[str, float]:
        if not values:
            return {"p50": 0, "p90": 0, "p99": 0, "mean": 0}
        arr = np.array(values)
        return {
            "p50": float(np.percentile(arr, 50)),
            "p90": float(np.percentile(arr, 90)),
            "p99": float(np.percentile(arr, 99)),
            "mean": float(np.mean(arr)),
        }


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_trials(path: str, max_trials: int | None, max_turns: int | None) -> list[list[dict]]:
    with open(path) as f:
        raw = json.load(f)

    trials: list[list[dict]] = []
    for record in raw[:max_trials]:
        messages: list[dict] = []
        for turn in record["conversations"]:
            role = "user" if turn["from"] == "human" else "assistant"
            messages.append({"role": role, "content": turn["value"]})

        if max_turns is not None:
            user_count = 0
            cutoff = 0
            for i, m in enumerate(messages):
                if m["role"] == "user":
                    user_count += 1
                    if user_count > max_turns:
                        break
                cutoff = i + 1
            messages = messages[:cutoff]

        if messages:
            trials.append(messages)

    return trials


# ---------------------------------------------------------------------------
# Prometheus scraper
# ---------------------------------------------------------------------------

async def scrape_prometheus(session: aiohttp.ClientSession, prom_url: str) -> PromMetrics | None:
    """Scrape server-side Prometheus metrics. Returns None on failure."""
    try:
        async with session.get(prom_url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status == 200:
                text = await resp.text()
                return PromMetrics.from_text(text)
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Request sending
# ---------------------------------------------------------------------------

async def send_request(
    session: aiohttp.ClientSession,
    endpoint: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    timeout: int,
    save_content: bool,
    api_key: str | None,
    stream: bool = False,
) -> RequestMetric:
    """Send a chat completion request (streaming or non-streaming)."""
    url = f"{endpoint.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    t_start = time.monotonic()

    try:
        timeout_obj = aiohttp.ClientTimeout(total=timeout)

        if not stream:
            # --- Non-streaming (existing path) ---
            async with session.post(url, json=payload, headers=headers, timeout=timeout_obj) as resp:
                body = await resp.json()
                elapsed = (time.monotonic() - t_start) * 1000

                if resp.status != 200:
                    err = body.get("error", {}).get("message", str(body)[:200])
                    return RequestMetric(
                        trial_idx=-1, turn_idx=-1, status="error",
                        latency_ms=elapsed, ttft_ms=0,
                        prompt_tokens=0, completion_tokens=0, cached_tokens=0,
                        error_msg=f"HTTP {resp.status}: {err}",
                        input_messages=messages if save_content else None,
                    )

                usage = body.get("usage", {})
                output = body.get("choices", [{}])[0].get("message", {}).get("content", "")

                return RequestMetric(
                    trial_idx=-1, turn_idx=-1,
                    status="success",
                    latency_ms=elapsed,
                    ttft_ms=0,
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                    cached_tokens=usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
                    input_messages=messages if save_content else None,
                    output_content=output if save_content else "",
                )

        # --- Streaming path ---
        async with session.post(url, json=payload, headers=headers, timeout=timeout_obj) as resp:
            if resp.status != 200:
                body = await resp.json()
                elapsed = (time.monotonic() - t_start) * 1000
                err = body.get("error", {}).get("message", str(body)[:200])
                return RequestMetric(
                    trial_idx=-1, turn_idx=-1, status="error",
                    latency_ms=elapsed, ttft_ms=0,
                    prompt_tokens=0, completion_tokens=0, cached_tokens=0,
                    error_msg=f"HTTP {resp.status}: {err}",
                    input_messages=messages if save_content else None,
                )

            ttft_ms = 0.0
            output_content = ""
            prompt_tokens = 0
            completion_tokens = 0
            cached_tokens = 0
            line_buffer = ""

            while True:
                chunk = await resp.content.readany()
                if not chunk:
                    break
                if ttft_ms == 0.0:
                    ttft_ms = (time.monotonic() - t_start) * 1000

                line_buffer += chunk.decode("utf-8")
                while "\n" in line_buffer:
                    line, line_buffer = line_buffer.split("\n", 1)
                    line = line.strip()
                    if not line or line.startswith(":"):
                        continue
                    if line == "data: [DONE]":
                        break
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    choices = data.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            output_content += content

                    usage = data.get("usage")
                    if usage:
                        prompt_tokens = usage.get("prompt_tokens", 0)
                        completion_tokens = usage.get("completion_tokens", 0)
                        cached_tokens = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)

            elapsed = (time.monotonic() - t_start) * 1000

            # Fallback: estimate completion_tokens from content if server didn't report
            if completion_tokens == 0 and output_content:
                completion_tokens = len(output_content) // 4

            return RequestMetric(
                trial_idx=-1, turn_idx=-1,
                status="success",
                latency_ms=elapsed,
                ttft_ms=ttft_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
                input_messages=messages if save_content else None,
                output_content=output_content if save_content else "",
            )

    except asyncio.TimeoutError:
        elapsed = (time.monotonic() - t_start) * 1000
        return RequestMetric(
            trial_idx=-1, turn_idx=-1, status="error",
            latency_ms=elapsed, ttft_ms=0,
            prompt_tokens=0, completion_tokens=0, cached_tokens=0,
            error_msg="timeout",
            input_messages=messages if save_content else None,
        )
    except aiohttp.ClientError as e:
        elapsed = (time.monotonic() - t_start) * 1000
        return RequestMetric(
            trial_idx=-1, turn_idx=-1, status="error",
            latency_ms=elapsed, ttft_ms=0,
            prompt_tokens=0, completion_tokens=0, cached_tokens=0,
            error_msg=f"connection: {e}"[:200],
        )
    except Exception as e:
        elapsed = (time.monotonic() - t_start) * 1000
        return RequestMetric(
            trial_idx=-1, turn_idx=-1, status="error",
            latency_ms=elapsed, ttft_ms=0,
            prompt_tokens=0, completion_tokens=0, cached_tokens=0,
            error_msg=f"{type(e).__name__}: {e}"[:200],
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
    save_content: bool,
    api_key: str | None,
    live_context: bool,
    stream: bool,
    metrics: MetricsAccumulator,
    pbar: tqdm | None,
    verbose: bool,
) -> None:
    """Replay one trial: acquire trial-level concurrency slot, then run all turns
    sequentially. Preserves intra-trial KV cache locality.

    In live-context mode, each API response content replaces the trace's
    assistant placeholder for subsequent turns. This matches real agent
    behavior: the model's actual output becomes part of the next prompt prefix,
    enabling realistic KV cache reuse.

    In default (trace) mode, the original trace assistant content is used as-is,
    giving deterministic, reproducible prompts but underestimating cache hits
    (the placeholder text doesn't match what the server cached from the previous
    turn's actual output).
    """
    async with sem:
        history: list[dict] = []
        turn_idx = 0
        skip_assistant = False  # set True after we inject API response

        for msg in messages:
            if msg["role"] == "assistant":
                if live_context and skip_assistant:
                    skip_assistant = False
                    continue  # skip trace placeholder, API response already in history
                history.append(msg)
                continue

            # user turn
            history.append(msg)

            metric = await send_request(
                session, endpoint, model, list(history),
                max_tokens, timeout, save_content, api_key, stream,
            )

            metric.trial_idx = trial_idx
            metric.turn_idx = turn_idx
            metrics.add(metric)
            turn_idx += 1

            # In live mode, inject API response as the assistant reply for the
            # next turn's prefix. This is what real agents do: the model output
            # becomes part of subsequent conversation context.
            if live_context and metric.status == "success" and metric.output_content:
                history.append({"role": "assistant", "content": metric.output_content})
                skip_assistant = True

            if verbose:
                tag = "live" if live_context else "trace"
                print(f"[trial={trial_idx} turn={turn_idx}] [{tag}] "
                      f"cache={metric.cache_hit_rate*100:.1f}% "
                      f"prompt={metric.prompt_tokens} cached={metric.cached_tokens} "
                      f"lat={metric.latency_ms/1000:.1f}s",
                      file=sys.stderr, flush=True)

            if pbar:
                pbar.update(1)
                cache_pct = metric.cache_hit_rate * 100
                pbar.set_postfix_str(
                    f"cache={cache_pct:.0f}% lat={metric.latency_ms/1000:.1f}s"
                )


# ---------------------------------------------------------------------------
# Orchestrator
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
    save_content: bool,
    api_key: str | None,
    live_context: bool,
    stream: bool,
    prom_url: str | None,
    verbose: bool,
) -> MetricsAccumulator:
    trials = load_trials(dataset, max_trials, max_turns)
    total_requests = sum(sum(1 for m in t if m["role"] == "user") for t in trials)

    print(f"Dataset:   {dataset}")
    print(f"Trials:    {len(trials)}  Requests: ~{total_requests}")
    print(f"Endpoint:  {endpoint}")
    print(f"Model:     {model}")
    print(f"Concurrency: {concurrency} (trial-level)  "
          f"Max tokens/req: {max_tokens}  Timeout: {timeout}s")
    print(f"Streaming:  {'on' if stream else 'off'}")
    if save_content:
        print(f"Content:   saving input messages + output text")
    if live_context:
        print(f"Mode:      live-context (API output replaces trace placeholders)")
    print()

    sem = asyncio.Semaphore(concurrency)
    metrics = MetricsAccumulator()

    connector = aiohttp.TCPConnector(limit=concurrency + 10, limit_per_host=concurrency + 10)
    async with aiohttp.ClientSession(connector=connector) as session:
        # Snapshot server metrics before
        if prom_url:
            print("Scraping server metrics (before)...")
            metrics.prom_before = await scrape_prometheus(session, prom_url)
            if metrics.prom_before:
                print(f"  blocks: {metrics.prom_before.used_blocks}/{metrics.prom_before.max_blocks} "
                      f"used, hit_rate(gauge)={metrics.prom_before.hit_rate_gauge*100:.1f}%")
            else:
                print("  [WARN] Could not scrape Prometheus metrics")
            print()

        metrics.start_time = time.monotonic()
        pbar = tqdm(total=total_requests, unit="req", desc="Sending")

        tasks = [
            run_trial(session, i, msgs, sem, endpoint, model,
                      max_tokens, timeout, save_content, api_key,
                      live_context, stream, metrics, pbar, verbose)
            for i, msgs in enumerate(trials)
        ]
        await asyncio.gather(*tasks, return_exceptions=True)

        pbar.close()
        metrics.end_time = time.monotonic()

        # Snapshot server metrics after
        if prom_url:
            metrics.prom_after = await scrape_prometheus(session, prom_url)

    return metrics


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_report(metrics: MetricsAccumulator):
    success = [r for r in metrics.requests if r.status == "success"]
    errors = [r for r in metrics.requests if r.status != "success"]

    if not success and not errors:
        print("No requests completed.")
        return

    elapsed = metrics.elapsed
    req_per_sec = metrics.total / elapsed if elapsed > 0 else 0

    print()
    print("=" * 72)
    print("  LOAD TEST RESULTS")
    print("=" * 72)
    print(f"  Duration:      {elapsed:,.1f}s")
    print(f"  Requests:      {metrics.total} ({metrics.succeeded} OK, {metrics.failed} ERR)")
    print(f"  Throughput:    {req_per_sec:,.1f} req/s")

    if not success:
        print("=" * 72)
    else:
        latencies = [r.latency_ms for r in success]
        cache_rates = [r.cache_hit_rate for r in success]

        lat_p = metrics.percentiles(latencies)

        total_prompt = sum(r.prompt_tokens for r in success)
        total_cached = sum(r.cached_tokens for r in success)
        total_completion = sum(r.completion_tokens for r in success)
        tok_per_sec = total_completion / elapsed if elapsed > 0 else 0

        print()
        print(f"  --- Client-Side Cache (Token-Level) ---")
        print(f"  Prompt tokens:      {total_prompt:,.0f}")
        print(f"  Cached tokens:      {total_cached:,.0f}")
        print(f"  Cache hit rate:     {metrics.overall_cache_rate*100:.1f}%  (token-level)")
        print(f"  Per-request cache:  P50={np.percentile(cache_rates, 50)*100:.1f}%  "
              f"P90={np.percentile(cache_rates, 90)*100:.1f}%  "
              f"P99={np.percentile(cache_rates, 99)*100:.1f}%")

        # Server-side (Prometheus delta)
        delta = metrics.prom_delta
        if delta:
            print()
            print(f"  --- Server-Side KV Cache (Block-Level) ---")
            print(f"  Reused blocks:      {delta.reused_blocks:,}  "
                  f"(full={delta.full_reused_blocks:,} partial={delta.partial_reused_blocks:,})")
            print(f"  Missed blocks:      {delta.missed_blocks:,}")
            print(f"  New alloc (ctx):    {delta.alloc_new_blocks:,}")
            print(f"  New alloc (gen):    {delta.alloc_gen_blocks:,}")
            print(f"  Block hit rate:     {delta.block_hit_rate*100:.1f}%  (block-level)")
            print(f"  Cache used/free:    {delta.used_blocks}/{delta.free_blocks} "
                  f"(max={delta.max_blocks}, util={delta.utilization*100:.1f}%)")
            print(f"  Server gauge:       {delta.hit_rate_gauge*100:.1f}%  "
                  f"(EMA over lifetime)")

            # Cross-validation
            token_rate = metrics.overall_cache_rate * 100
            block_rate = delta.block_hit_rate * 100
            gap = token_rate - block_rate
            print()
            print(f"  --- Cross-Validation ---")
            print(f"  Token hit rate:     {token_rate:.1f}%")
            print(f"  Block hit rate:     {block_rate:.1f}%")
            print(f"  Gap (token-block):  {gap:.1f}pp  "
                  f"({'(fragmentation: partial-block mismatches)' if gap > 1 else '(aligned)'})")

        print()
        print(f"  --- Latency (ms) ---")
        print(f"  E2E:  mean={lat_p['mean']:,.0f}  P50={lat_p['p50']:,.0f}  "
              f"P90={lat_p['p90']:,.0f}  P99={lat_p['p99']:,.0f}")

        # TTFT (only meaningful in streaming mode)
        if any(r.ttft_ms > 0 for r in success):
            ttft_values = [r.ttft_ms for r in success]
            ttft_p = metrics.percentiles(ttft_values)
            print()
            print(f"  --- TTFT (ms) ---")
            print(f"  TTFT: mean={ttft_p['mean']:,.0f}  P50={ttft_p['p50']:,.0f}  "
                  f"P90={ttft_p['p90']:,.0f}  P99={ttft_p['p99']:,.0f}")

        # TPOT (time per output token): computed from all successful requests
        tpot_values: list[float] = []
        for r in success:
            if r.completion_tokens > 0:
                if r.ttft_ms > 0:
                    # Streaming: exclude TTFT from generation time
                    gen_ms = r.latency_ms - r.ttft_ms
                    n_tokens = max(r.completion_tokens - 1, 1)
                else:
                    # Non-streaming: total latency / completion tokens
                    gen_ms = r.latency_ms
                    n_tokens = r.completion_tokens
                tpot_values.append(gen_ms / n_tokens)
        if tpot_values:
            tpot_p = metrics.percentiles(tpot_values)
            print()
            print(f"  --- TPOT (ms/tok) ---")
            print(f"  TPOT: mean={tpot_p['mean']:,.1f}  P50={tpot_p['p50']:,.1f}  "
                  f"P90={tpot_p['p90']:,.1f}  P99={tpot_p['p99']:,.1f}")

        print(f"  Completion tokens:  {total_completion:,.0f} ({tok_per_sec:,.0f} tok/s)")
        print("=" * 72)

        # Per-turn cache breakdown
        turn_cache: dict[int, list[float]] = {}
        for r in success:
            turn_cache.setdefault(r.turn_idx, []).append(r.cache_hit_rate)

        if len(turn_cache) > 1:
            print()
            print(f"  --- Client Cache Rate by Turn ---")
            print(f"  {'Turn':<6} {'N':<8} {'Avg':<10} {'Median':<10}")
            for turn_idx in sorted(turn_cache.keys())[:30]:
                rates = turn_cache[turn_idx]
                avg = np.mean(rates) * 100
                med = np.median(rates) * 100
                print(f"  {turn_idx+1:<6} {len(rates):<8} {avg:<10.1f} {med:<10.1f}")

    # Error summary
    if errors:
        from collections import Counter
        print(f"\n  Errors ({len(errors)}):")
        err_counts = Counter(r.error_msg[:100] for r in errors)
        for msg, count in err_counts.most_common(8):
            print(f"    [{count}x] {msg}")


def save_results(metrics: MetricsAccumulator, path: str, save_content: bool):
    records = []
    for r in metrics.requests:
        rec = {
            "trial_idx": r.trial_idx,
            "turn_idx": r.turn_idx,
            "status": r.status,
            "latency_ms": r.latency_ms,
            "ttft_ms": r.ttft_ms,
            "prompt_tokens": r.prompt_tokens,
            "completion_tokens": r.completion_tokens,
            "cached_tokens": r.cached_tokens,
            "cache_hit_rate": r.cache_hit_rate,
            "error_msg": r.error_msg,
        }
        # TPOT computed per-request
        if r.completion_tokens > 0:
            if r.ttft_ms > 0:
                gen_ms = r.latency_ms - r.ttft_ms
                n_tokens = max(r.completion_tokens - 1, 1)
            else:
                gen_ms = r.latency_ms
                n_tokens = r.completion_tokens
            rec["tpot_ms"] = gen_ms / n_tokens
        if save_content and r.input_messages:
            rec["input_messages"] = r.input_messages
            rec["output_content"] = r.output_content
        records.append(rec)

    # Add server metrics delta if available
    out: dict = {"requests": records}
    delta = metrics.prom_delta
    if delta:
        out["server_metrics_delta"] = {
            "reused_blocks": delta.reused_blocks,
            "missed_blocks": delta.missed_blocks,
            "full_reused_blocks": delta.full_reused_blocks,
            "partial_reused_blocks": delta.partial_reused_blocks,
            "block_hit_rate": delta.block_hit_rate,
            "alloc_new_blocks": delta.alloc_new_blocks,
            "used_blocks": delta.used_blocks,
            "free_blocks": delta.free_blocks,
            "max_blocks": delta.max_blocks,
        }
        out["client_summary"] = {
            "token_hit_rate": metrics.overall_cache_rate,
            "total_prompt_tokens": sum(r.prompt_tokens for r in metrics.requests if r.status == "success"),
            "total_cached_tokens": sum(r.cached_tokens for r in metrics.requests if r.status == "success"),
        }

    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nPer-request results saved to {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Load test: replay SWE-bench agentic traces against an LLM endpoint",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  # Quick smoke test
  python scripts/load_test.py --dataset data/codex_swebenchpro_traces/codex_swebenchpro.json \\
      --max-trials 2 --max-turns 3 --concurrency 1

  # Compare cache hit rate at different concurrency levels (with content saved)
  python scripts/load_test.py --concurrency 1  --max-trials 20 --save-content
  python scripts/load_test.py --concurrency 8  --max-trials 20 --save-content

  # Full run with Prometheus cross-validation
  python scripts/load_test.py --concurrency 8 --max-trials 100 \\
      --prometheus http://106.75.235.215:8088/prometheus/metrics \\
      --output results.json --save-content
""",
    )
    parser.add_argument(
        "--dataset", required=True,
        help="Path to JSON trace file",
    )
    parser.add_argument(
        "--endpoint", default="http://106.75.235.215:8088/v1",
        help="OpenAI-compatible API base URL",
    )
    parser.add_argument(
        "--model", default="GLM-5.1-FP8",
        help="Model name",
    )
    parser.add_argument(
        "--concurrency", type=int, default=4,
        help="Max concurrent trials (trial-level)",
    )
    parser.add_argument(
        "--max-trials", type=int, default=None,
        help="Limit number of trials",
    )
    parser.add_argument(
        "--max-turns", type=int, default=None,
        help="Limit turns per trial",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=256,
        help="Max output tokens per request",
    )
    parser.add_argument(
        "--timeout", type=int, default=300,
        help="Per-request timeout in seconds",
    )
    parser.add_argument(
        "--output", default=None,
        help="Save results to JSON file",
    )
    parser.add_argument(
        "--save-content", action="store_true",
        help="Save full input messages and output content in the results file",
    )
    parser.add_argument(
        "--prometheus", default=None,
        help="Prometheus metrics URL for server-side KV cache cross-validation "
             "(e.g. http://106.75.235.215:8088/prometheus/metrics)",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print per-request metrics to stderr in real-time",
    )
    parser.add_argument(
        "--api-key", default=None,
        help="API key for Authorization header. "
             "Defaults to DEEPSEEK_API_KEY or OPENAI_API_KEY env var.",
    )
    parser.add_argument(
        "--live-context", action="store_true",
        help="Use API response content as the next turn's assistant message, "
             "instead of the trace's placeholder. This matches real agent "
             "behavior and gives realistic KV cache reuse within a trial.",
    )
    parser.add_argument(
        "--stream", action="store_true",
        help="Use streaming requests (SSE) to measure TTFT and TPOT. "
             "Non-streaming by default.",
    )

    args = parser.parse_args()

    if not Path(args.dataset).exists():
        print(f"Dataset not found: {args.dataset}", file=sys.stderr)
        sys.exit(1)

    # Resolve API key: explicit arg > env vars
    api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")

    metrics = asyncio.run(run(
        dataset=args.dataset,
        endpoint=args.endpoint,
        model=args.model,
        concurrency=args.concurrency,
        max_trials=args.max_trials,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        save_content=args.save_content,
        api_key=api_key,
        live_context=args.live_context,
        stream=args.stream,
        prom_url=args.prometheus,
        verbose=args.verbose,
    ))

    print_report(metrics)

    if args.output:
        save_results(metrics, args.output, args.save_content)


if __name__ == "__main__":
    main()
