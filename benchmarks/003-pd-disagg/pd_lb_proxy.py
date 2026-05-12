#!/usr/bin/env python3
"""Load-balanced PD disaggregation proxy for MooncakeStoreConnector.

Supports multiple prefill and decode backends with round-robin selection.
Each request goes through: prefill (max_tokens=1) -> decode (full generation).

Usage:
    python pd_lb_proxy.py \
        --prefill-urls http://localhost:8192,http://localhost:8193 \
        --decode-urls http://localhost:8194,http://localhost:8195 \
        --port 8190
"""

import argparse
import asyncio
import itertools
import json
import logging
import time
import uuid

import aiohttp
from quart import Quart, Response, make_response, request

logging.basicConfig(level=logging.INFO, format="%(asctime)s [PD-PROXY] %(message)s")
logger = logging.getLogger(__name__)

UPSTREAM_TIMEOUT = aiohttp.ClientTimeout(total=600)


def create_app(prefill_urls: list[str], decode_urls: list[str]) -> Quart:
    app = Quart(__name__)

    PREFILL_URLS = [u.rstrip("/") for u in prefill_urls]
    DECODE_URLS = [u.rstrip("/") for u in decode_urls]

    prefill_counter = itertools.count()
    decode_counter = itertools.count()

    @app.route("/v1/completions", methods=["POST"])
    @app.route("/v1/chat/completions", methods=["POST"])
    async def handle_request():
        try:
            data = await request.get_json()
            req_path = request.path  # capture before leaving request context
            req_id = data.get("request_id", str(uuid.uuid4()))
            is_stream = data.get("stream", False)

            # Phase 1: Prefill — populate KV in store
            prefill_data = data.copy()
            prefill_data["max_tokens"] = 1
            if "max_completion_tokens" in prefill_data:
                prefill_data["max_completion_tokens"] = 1
            prefill_data["stream"] = False
            # Remove fields incompatible with max_tokens=1
            prefill_data.pop("stream_options", None)
            prefill_data.pop("min_tokens", None)
            prefill_data.pop("min_completion_tokens", None)

            p_idx = next(prefill_counter) % len(PREFILL_URLS)
            prefill_url = PREFILL_URLS[p_idx]

            prefill_start = time.perf_counter()
            async with aiohttp.ClientSession(timeout=UPSTREAM_TIMEOUT) as session:
                async with session.post(
                    f"{prefill_url}{req_path}",
                    json=prefill_data,
                    headers={
                        "Content-Type": "application/json",
                        "X-Request-Id": req_id,
                    },
                ) as resp:
                    if resp.status != 200:
                        error_text = await resp.text()
                        logger.error(
                            "Prefill failed (%d): %s", resp.status, error_text[:200]
                        )
                        return Response(
                            response=json.dumps(
                                {"error": f"Prefill failed: {error_text[:500]}"}
                            ),
                            status=resp.status,
                            content_type="application/json",
                        )
            prefill_time = time.perf_counter() - prefill_start
            logger.info(
                "[%s] Prefill done in %.2fs (backend %d)",
                req_id[:8],
                prefill_time,
                p_idx,
            )

            # Phase 2: Decode — load KV, generate tokens
            decode_data = data.copy()
            d_idx = next(decode_counter) % len(DECODE_URLS)
            decode_url = DECODE_URLS[d_idx]

            async def generate_decode():
                async with aiohttp.ClientSession(timeout=UPSTREAM_TIMEOUT) as session:
                    async with session.post(
                        f"{decode_url}{req_path}",
                        json=decode_data,
                        headers={
                            "Content-Type": "application/json",
                            "X-Request-Id": req_id,
                        },
                    ) as resp:
                        if resp.status != 200:
                            error_text = await resp.text()
                            yield json.dumps(
                                {"error": f"Decode failed: {error_text[:500]}"}
                            ).encode()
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
                return Response(
                    response=result, content_type="application/json"
                )

        except Exception:
            logger.exception("Error processing request")
            return Response(
                response=json.dumps({"error": "Internal proxy error"}),
                status=500,
                content_type="application/json",
            )

    @app.route("/health", methods=["GET"])
    async def health():
        return Response(
            response=json.dumps({"status": "ok"}), content_type="application/json"
        )

    @app.route("/v1/models", methods=["GET"])
    async def list_models():
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=10)
        ) as session:
            async with session.get(f"{PREFILL_URLS[0]}/v1/models") as resp:
                body = await resp.read()
                return Response(response=body, content_type="application/json")

    @app.route("/proxy_stats", methods=["GET"])
    async def stats():
        return Response(
            response=json.dumps(
                {
                    "prefill_backends": PREFILL_URLS,
                    "decode_backends": DECODE_URLS,
                },
                indent=2,
            ),
            content_type="application/json",
        )

    return app


def main():
    parser = argparse.ArgumentParser(
        description="Load-balanced PD disaggregation proxy"
    )
    parser.add_argument(
        "--prefill-urls",
        default="http://localhost:8192",
        help="Comma-separated prefill instance URLs",
    )
    parser.add_argument(
        "--decode-urls",
        default="http://localhost:8193",
        help="Comma-separated decode instance URLs",
    )
    parser.add_argument("--port", type=int, default=8190)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    prefill_urls = [u.strip() for u in args.prefill_urls.split(",")]
    decode_urls = [u.strip() for u in args.decode_urls.split(",")]

    logger.info("PD Load-Balanced Proxy starting:")
    logger.info("  Prefill backends: %s", prefill_urls)
    logger.info("  Decode backends:  %s", decode_urls)
    logger.info("  Listen: %s:%d", args.host, args.port)

    app = create_app(prefill_urls, decode_urls)
    app.run(port=args.port, host=args.host)


if __name__ == "__main__":
    main()
