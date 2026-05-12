#!/usr/bin/env python3
"""Test multi-instance KV sharing via Mooncake Store.

All instances use kv_role=kv_both and share the same Mooncake Store.
When instance A processes a prompt, its KV blocks are stored.
When instance B gets the same prompt, it loads KV from the store.

Usage:
    # Start instances:
    GPU_ID=0 PORT=8000 INSTANCE_ID=0 bash start_both.sh &
    GPU_ID=1 PORT=8001 INSTANCE_ID=1 bash start_both.sh &
    # Run test:
    python test_multi_instance.py --urls http://localhost:8000,http://localhost:8001
"""

import argparse
import asyncio
import json
import statistics
import sys
import time

import aiohttp

MODEL = "/mnt/afs/models/Qwen/Qwen3-8B"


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


async def send_and_measure(url: str, prompt: str, max_tokens: int = 1) -> dict:
    """Send a completion request and measure TTFT."""
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    start = time.perf_counter()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
        async with session.post(f"{url}/v1/completions", json=payload) as resp:
            result = await resp.json()
            elapsed = time.perf_counter() - start
    return {"ttft": elapsed, "status": resp.status, "result": result}


def make_prompt(length: int) -> str:
    """Generate a repeatable prompt of approximately the given character length."""
    base = "The quick brown fox jumps over the lazy dog. "
    return (base * (length // len(base) + 1))[:length]


async def main():
    parser = argparse.ArgumentParser(description="Test multi-instance KV sharing")
    parser.add_argument("--urls", default="http://localhost:8000,http://localhost:8001",
                        help="Comma-separated instance URLs")
    parser.add_argument("--prompt-lengths", default="256,512,1024,2048,4096",
                        help="Comma-separated prompt lengths in chars")
    parser.add_argument("--num-trials", type=int, default=2,
                        help="Trials per length (default: 2)")
    args = parser.parse_args()

    urls = [u.strip() for u in args.urls.split(",")]
    prompt_lengths = [int(x) for x in args.prompt_lengths.split(",")]

    print("=== Multi-Instance KV Sharing Test ===")
    print(f"  Instances: {len(urls)}")
    for i, url in enumerate(urls):
        print(f"    [{i}] {url}")
    print(f"  Prompt lengths: {prompt_lengths}")
    print()

    # Wait for all instances
    for i, url in enumerate(urls):
        print(f"Waiting for instance {i} ({url})...", end=" ", flush=True)
        if not await wait_for_ready(url):
            print(f"FAILED (not ready after 300s)")
            sys.exit(1)
        print("OK")
    print()

    for length in prompt_lengths:
        prompt = make_prompt(length)
        print(f"--- Prompt length: {length} chars ---")

        # Phase 1: Send to instance 0 (cold, populates store)
        ttft_cold = []
        for trial in range(args.num_trials):
            r = await send_and_measure(urls[0], prompt)
            ttft_cold.append(r["ttft"])
            await asyncio.sleep(1)
        avg_cold = statistics.mean(ttft_cold) * 1000
        print(f"  Instance 0 (cold): TTFT={avg_cold:.1f}ms")

        # Wait for async store writes
        await asyncio.sleep(1)

        # Phase 2: Send SAME prompt to other instances (should find KV in store)
        for i, url in enumerate(urls[1:], 1):
            ttft_warm = []
            for trial in range(args.num_trials):
                r = await send_and_measure(url, prompt)
                ttft_warm.append(r["ttft"])
                await asyncio.sleep(0.5)
            avg_warm = statistics.mean(ttft_warm) * 1000
            speedup = avg_cold / avg_warm if avg_warm > 0 else float("inf")
            hit = "YES" if speedup > 1.5 else ("MAYBE" if speedup > 1.1 else "NO")
            print(f"  Instance {i} (warm): TTFT={avg_warm:.1f}ms  speedup={speedup:.2f}x  KV hit={hit}")

        # Phase 3: Send again to instance 0 (should also be warm now)
        ttft_warm0 = []
        for trial in range(args.num_trials):
            r = await send_and_measure(urls[0], prompt)
            ttft_warm0.append(r["ttft"])
            await asyncio.sleep(0.5)
        avg_warm0 = statistics.mean(ttft_warm0) * 1000
        speedup0 = avg_cold / avg_warm0 if avg_warm0 > 0 else float("inf")
        hit0 = "YES" if speedup0 > 1.5 else ("MAYBE" if speedup0 > 1.1 else "NO")
        print(f"  Instance 0 (warm): TTFT={avg_warm0:.1f}ms  speedup={speedup0:.2f}x  KV hit={hit0}")
        print()

    print("If KV sharing works, warm TTFTs should be significantly lower than cold TTFTs.")
    print("The first request to instance 0 populates the store; subsequent requests to any")
    print("instance (including instance 0 again) should load KV from the shared pool.")


if __name__ == "__main__":
    asyncio.run(main())
