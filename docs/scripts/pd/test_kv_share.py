#!/usr/bin/env python3
"""Test KV sharing between two vLLM instances via Mooncake Store.

Sends identical prompts to two instances and compares TTFT.
If KV sharing works, the second instance should load precomputed KV
from the Mooncake Store instead of computing from scratch.

Usage:
    # Start two instances (prefill on :8000, decode on :8001), then:
    python test_kv_share.py --url-a http://localhost:8000 --url-b http://localhost:8001

    # Or test two "both" instances:
    python test_kv_share.py --url-a http://localhost:8000 --url-b http://localhost:8001
"""

import argparse
import asyncio
import json
import statistics
import sys
import time

import aiohttp


async def wait_for_ready(url: str, timeout: int = 300):
    """Wait for a vLLM instance to become healthy."""
    start = time.time()
    async with aiohttp.ClientSession() as session:
        while time.time() - start < timeout:
            try:
                async with session.get(f"{url}/health", timeout=aiohttp.ClientTimeout(total=5)) as resp:
                    if resp.status == 200:
                        return True
            except Exception:
                pass
            await asyncio.sleep(2)
    return False


async def send_completion(url: str, prompt: str, max_tokens: int = 1,
                          request_id: str = "") -> dict:
    """Send a completion request and measure latency."""
    payload = {
        "model": "/mnt/afs/models/Qwen/Qwen3-8B",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    headers = {"Content-Type": "application/json"}
    if request_id:
        headers["X-Request-Id"] = request_id

    start = time.perf_counter()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
        async with session.post(f"{url}/v1/completions", json=payload, headers=headers) as resp:
            result = await resp.json()
            elapsed = time.perf_counter() - start
    return {"ttft": elapsed, "total_time": elapsed, "status": resp.status, "result": result}


def make_prompt(length: int) -> str:
    """Generate a repeatable prompt of approximately the given character length."""
    base = "The quick brown fox jumps over the lazy dog. "
    return (base * (length // len(base) + 1))[:length]


async def main():
    parser = argparse.ArgumentParser(description="Test KV sharing between two vLLM instances")
    parser.add_argument("--url-a", default="http://localhost:8000",
                        help="First instance URL (default: http://localhost:8000)")
    parser.add_argument("--url-b", default="http://localhost:8001",
                        help="Second instance URL (default: http://localhost:8001)")
    parser.add_argument("--prompt-lengths", default="256,512,1024,2048,4096",
                        help="Comma-separated prompt lengths in chars (default: 256,512,1024,2048,4096)")
    parser.add_argument("--num-trials", type=int, default=2,
                        help="Number of trials per length (default: 2)")
    parser.add_argument("--max-tokens", type=int, default=1,
                        help="Max tokens to generate (default: 1)")
    parser.add_argument("--delay", type=float, default=1.0,
                        help="Delay between prefill and decode requests in seconds (default: 1.0)")
    args = parser.parse_args()

    prompt_lengths = [int(x) for x in args.prompt_lengths.split(",")]

    print("=== KV Sharing Test ===")
    print(f"  Instance A: {args.url_a}")
    print(f"  Instance B: {args.url_b}")
    print(f"  Prompt lengths: {prompt_lengths}")
    print(f"  Trials per length: {args.num_trials}")
    print()

    # Wait for both instances
    for name, url in [("A", args.url_a), ("B", args.url_b)]:
        print(f"Waiting for instance {name} ({url})...", end=" ", flush=True)
        if not await wait_for_ready(url):
            print(f"FAILED (not ready after 300s)")
            sys.exit(1)
        print("OK")
    print()

    # Header
    print(f"{'Length':>8s} | {'TTFT-A (ms)':>12s} | {'TTFT-B (ms)':>12s} | {'Speedup':>8s} | {'KV Hit?':>8s}")
    print("-" * 70)

    all_speedups = []

    for length in prompt_lengths:
        prompt = make_prompt(length)
        ttft_a_list = []
        ttft_b_list = []

        for trial in range(args.num_trials):
            req_id = f"kvtest-len{length}-t{trial}"

            # Phase 1: Send to A (populates KV store)
            result_a = await send_completion(args.url_a, prompt, max_tokens=args.max_tokens, request_id=req_id)
            ttft_a_list.append(result_a["ttft"])

            if result_a["status"] != 200:
                print(f"  WARNING: Instance A returned {result_a['status']} for length {length}")

            # Delay for async store write to complete
            await asyncio.sleep(args.delay)

            # Phase 2: Send SAME prompt to B (should load KV from store)
            result_b = await send_completion(args.url_b, prompt, max_tokens=args.max_tokens, request_id=req_id)
            ttft_b_list.append(result_b["ttft"])

            if result_b["status"] != 200:
                print(f"  WARNING: Instance B returned {result_b['status']} for length {length}")

            # Inter-trial delay
            await asyncio.sleep(1)

        avg_a = statistics.mean(ttft_a_list) * 1000
        avg_b = statistics.mean(ttft_b_list) * 1000
        speedup = avg_a / avg_b if avg_b > 0 else float("inf")
        all_speedups.append(speedup)
        kv_hit = "YES" if speedup > 1.5 else ("MAYBE" if speedup > 1.1 else "NO")

        print(f"{length:>8d} | {avg_a:>11.1f} | {avg_b:>11.1f} | {speedup:>7.2f}x | {kv_hit:>8s}")

    print()
    if all_speedups:
        avg_speedup = statistics.mean(all_speedups)
        print(f"Average speedup: {avg_speedup:.2f}x")
        if avg_speedup > 1.5:
            print("KV sharing is WORKING — instance B loads precomputed KV from Mooncake Store.")
        elif avg_speedup > 1.1:
            print("KV sharing MAY be working — speedup is modest. Check vLLM logs for store stats.")
        else:
            print("KV sharing does NOT appear to be working. Check Mooncake Store master and config.")
    print()
    print("Tip: Watch vLLM logs for 'save_put' (instance A) and 'load_get' (instance B) operations.")


if __name__ == "__main__":
    asyncio.run(main())
