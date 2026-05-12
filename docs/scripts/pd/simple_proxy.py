#!/usr/bin/env python3
"""Simple PD disaggregation proxy for MooncakeStoreConnector.

Routes requests through prefill (populates KV in store) then decode
(loads KV from store and generates tokens).

Flow:
  1. Receive /v1/completions or /v1/chat/completions request
  2. Send to prefill with max_tokens=1 (populate KV in Mooncake Store)
  3. Send same request to decode instance (loads KV, generates tokens)
  4. Stream decode response back to client

Usage:
    python simple_proxy.py --prefill-url http://localhost:8000 \\
                           --decode-url http://localhost:8001 \\
                           --port 9000
"""

import argparse
import asyncio
import json
import logging
import time
import uuid

import aiohttp
from quart import Quart, Response, make_response, request

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Timeout for upstream requests (10 minutes to handle long prompts)
UPSTREAM_TIMEOUT = aiohttp.ClientTimeout(total=600)


def create_app(prefill_url: str, decode_url: str) -> Quart:
    app = Quart(__name__)
    PREFILL_URL = prefill_url.rstrip("/")
    DECODE_URL = decode_url.rstrip("/")

    @app.route("/v1/completions", methods=["POST"])
    @app.route("/v1/chat/completions", methods=["POST"])
    async def handle_request():
        try:
            data = await request.get_json()
            req_id = data.get("request_id", str(uuid.uuid4()))
            is_stream = data.get("stream", False)

            # Phase 1: Prefill — send with max_tokens=1 to populate KV in store
            prefill_data = data.copy()
            prefill_data["max_tokens"] = 1
            if "max_completion_tokens" in prefill_data:
                prefill_data["max_completion_tokens"] = 1
            prefill_data["stream"] = False

            prefill_start = time.perf_counter()
            async with aiohttp.ClientSession(timeout=UPSTREAM_TIMEOUT) as session:
                async with session.post(
                    f"{PREFILL_URL}{request.path}",
                    json=prefill_data,
                    headers={
                        "Content-Type": "application/json",
                        "X-Request-Id": req_id,
                    },
                ) as resp:
                    if resp.status != 200:
                        error_text = await resp.text()
                        logger.error("Prefill failed (%d): %s", resp.status, error_text[:200])
                        return Response(
                            response=json.dumps({"error": f"Prefill failed: {error_text[:500]}"}),
                            status=resp.status,
                            content_type="application/json",
                        )
            prefill_time = time.perf_counter() - prefill_start
            logger.info("[%s] Prefill done in %.2fs", req_id[:8], prefill_time)

            # Phase 2: Decode — send original request; decode loads KV from store
            decode_data = data.copy()

            async def generate_decode():
                async with aiohttp.ClientSession(timeout=UPSTREAM_TIMEOUT) as session:
                    async with session.post(
                        f"{DECODE_URL}{request.path}",
                        json=decode_data,
                        headers={
                            "Content-Type": "application/json",
                            "X-Request-Id": req_id,
                        },
                    ) as resp:
                        if resp.status != 200:
                            error_text = await resp.text()
                            yield json.dumps({"error": f"Decode failed: {error_text[:500]}"}).encode()
                            return
                        if is_stream:
                            async for chunk in resp.content.iter_chunked(1024):
                                yield chunk
                        else:
                            body = await resp.read()
                            yield body

            if is_stream:
                response = await make_response(generate_decode())
                response.timeout = None
                response.content_type = "text/event-stream"
                return response
            else:
                result = b""
                async for chunk in generate_decode():
                    result += chunk
                return Response(response=result, content_type="application/json")

        except Exception:
            logger.exception("Error processing request")
            return Response(
                response=json.dumps({"error": "Internal proxy error"}),
                status=500,
                content_type="application/json",
            )

    @app.route("/health", methods=["GET"])
    async def health():
        return Response(response=json.dumps({"status": "ok"}), content_type="application/json")

    @app.route("/v1/models", methods=["GET"])
    async def list_models():
        # Forward to prefill instance
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
            async with session.get(f"{PREFILL_URL}/v1/models") as resp:
                body = await resp.read()
                return Response(response=body, content_type="application/json")

    return app


def main():
    parser = argparse.ArgumentParser(description="PD disaggregation proxy for Mooncake Store")
    parser.add_argument("--prefill-url", default="http://localhost:8000",
                        help="Prefill instance URL (default: http://localhost:8000)")
    parser.add_argument("--decode-url", default="http://localhost:8001",
                        help="Decode instance URL (default: http://localhost:8001)")
    parser.add_argument("--port", type=int, default=9000,
                        help="Proxy listen port (default: 9000)")
    parser.add_argument("--host", default="0.0.0.0",
                        help="Proxy listen host (default: 0.0.0.0)")
    args = parser.parse_args()

    logger.info("PD Proxy starting:")
    logger.info("  Prefill: %s", args.prefill_url)
    logger.info("  Decode:  %s", args.decode_url)
    logger.info("  Listen:  %s:%d", args.host, args.port)

    app = create_app(args.prefill_url, args.decode_url)
    app.run(port=args.port, host=args.host)


if __name__ == "__main__":
    main()
