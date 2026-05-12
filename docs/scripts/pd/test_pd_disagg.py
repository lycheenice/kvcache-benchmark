#!/usr/bin/env python3
"""Test PD disaggregation through the proxy.

Sends requests through the simple_proxy.py which routes them through
prefill → decode automatically.

Usage:
    # First start the proxy:
    python simple_proxy.py --port 9000 &
    # Then run this test:
    python test_pd_disagg.py --proxy-url http://localhost:9000
"""

import argparse
import asyncio
import json
import sys
import time

import aiohttp

MODEL = "/mnt/afs/models/Qwen/Qwen3-8B"


async def wait_for_ready(url: str, timeout: int = 120):
    """Wait for the proxy to become healthy."""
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


async def test_non_streaming(url: str, prompt: str, max_tokens: int = 16) -> dict:
    """Test non-streaming completion through proxy."""
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    start = time.perf_counter()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
        async with session.post(f"{url}/v1/completions", json=payload) as resp:
            result = await resp.json()
            elapsed = time.perf_counter() - start
    return {"result": result, "elapsed": elapsed, "status": resp.status}


async def test_streaming(url: str, prompt: str, max_tokens: int = 32) -> dict:
    """Test streaming completion through proxy."""
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }
    start = time.perf_counter()
    first_token = None
    tokens = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
        async with session.post(f"{url}/v1/completions", json=payload) as resp:
            if resp.status != 200:
                body = await resp.text()
                return {"status": resp.status, "error": body}
            async for line in resp.content:
                line = line.decode().strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if "choices" in chunk and chunk["choices"]:
                    text = chunk["choices"][0].get("text", "")
                    if text and first_token is None:
                        first_token = time.perf_counter() - start
                    if text:
                        tokens.append(text)

    return {
        "ttft": first_token,
        "total_time": time.perf_counter() - start,
        "num_tokens": len(tokens),
        "text": "".join(tokens),
        "status": 200,
    }


async def main():
    parser = argparse.ArgumentParser(description="Test PD disaggregation through proxy")
    parser.add_argument("--proxy-url", default="http://localhost:9000",
                        help="Proxy URL (default: http://localhost:9000)")
    args = parser.parse_args()

    print("=== PD Disaggregation E2E Test ===")
    print(f"  Proxy: {args.proxy_url}")
    print()

    # Health check
    print("Waiting for proxy...", end=" ", flush=True)
    if not await wait_for_ready(args.proxy_url):
        print("FAILED (not ready after 120s)")
        print("Make sure the proxy is running: python simple_proxy.py --port 9000")
        sys.exit(1)
    print("OK")
    print()

    # Test 1: Non-streaming
    print("Test 1: Non-streaming completion...")
    prompt = "The capital of France is"
    result = await test_non_streaming(args.proxy_url, prompt, max_tokens=16)
    if result["status"] != 200:
        print(f"  FAILED: status={result['status']}, error={result.get('result', result.get('error'))}")
        sys.exit(1)
    text = result["result"]["choices"][0]["text"]
    print(f"  Prompt:  '{prompt}'")
    print(f"  Output:  '{text}'")
    print(f"  Time:    {result['elapsed']:.2f}s")
    print("  PASSED")
    print()

    # Test 2: Streaming
    print("Test 2: Streaming completion...")
    result = await test_streaming(args.proxy_url, prompt, max_tokens=32)
    if result["status"] != 200:
        print(f"  FAILED: {result.get('error', result)}")
        sys.exit(1)
    ttft_str = f"{result['ttft']:.2f}s" if result["ttft"] else "N/A"
    print(f"  TTFT:    {ttft_str}")
    print(f"  Total:   {result['total_time']:.2f}s")
    print(f"  Tokens:  {result['num_tokens']}")
    print(f"  Text:    '{result['text'][:80]}...'")
    assert result["num_tokens"] > 0, "No tokens generated"
    print("  PASSED")
    print()

    # Test 3: Longer prompt
    print("Test 3: Longer prompt (~300 tokens)...")
    long_prompt = "Write a short poem about the sea. " * 50
    result = await test_streaming(args.proxy_url, long_prompt, max_tokens=64)
    if result["status"] != 200:
        print(f"  FAILED: {result.get('error', result)}")
        sys.exit(1)
    ttft_str = f"{result['ttft']:.2f}s" if result["ttft"] else "N/A"
    print(f"  TTFT:    {ttft_str}")
    print(f"  Total:   {result['total_time']:.2f}s")
    print(f"  Tokens:  {result['num_tokens']}")
    assert result["num_tokens"] > 0, "No tokens generated"
    print("  PASSED")
    print()

    print("All PD disaggregation tests passed!")


if __name__ == "__main__":
    asyncio.run(main())
