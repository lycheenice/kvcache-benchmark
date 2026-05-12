#!/usr/bin/env python3
"""Lightweight HTTP reverse proxy that round-robins requests between two vLLM backends.

Simulates a load balancer where consecutive requests from the same conversation
land on different instances — the key scenario where Mooncake Store provides benefit.

Usage:
    python round_robin_proxy.py --port 8190 --backends 8192,8193
"""
import argparse
import asyncio
import itertools
import json
import logging
import time
from aiohttp import web, ClientSession

logging.basicConfig(level=logging.INFO, format="%(asctime)s [PROXY] %(message)s")
logger = logging.getLogger(__name__)


class RoundRobinProxy:
    def __init__(self, backends: list[str]):
        self.backends = backends
        self.counter = itertools.count()
        self.session: ClientSession | None = None
        self.request_log: list[dict] = []

    async def get_session(self) -> ClientSession:
        if self.session is None or self.session.closed:
            self.session = ClientSession()
        return self.session

    async def handle(self, request: web.Request) -> web.Response:
        idx = next(self.counter) % len(self.backends)
        backend = self.backends[idx]
        path = request.path
        url = f"http://{backend}{path}"

        session = await self.get_session()
        body = await request.read()

        headers = dict(request.headers)
        # Remove host header to avoid confusion
        headers.pop("Host", None)
        # Remove proxy-related headers
        headers.pop("http_proxy", None)
        headers.pop("https_proxy", None)

        start = time.time()
        try:
            async with session.request(
                method=request.method,
                url=url,
                headers=headers,
                data=body,
                proxy=None,
                ssl=False,
            ) as resp:
                body_out = await resp.read()
                elapsed = time.time() - start
                self.request_log.append({
                    "backend": backend,
                    "path": path,
                    "idx": idx,
                    "elapsed_s": round(elapsed, 3),
                    "status": resp.status,
                })
                return web.Response(
                    status=resp.status,
                    body=body_out,
                    content_type=resp.content_type,
                )
        except Exception as e:
            elapsed = time.time() - start
            logger.error(f"Backend {backend} error: {e}")
            self.request_log.append({
                "backend": backend,
                "path": path,
                "idx": idx,
                "elapsed_s": round(elapsed, 3),
                "status": 502,
                "error": str(e),
            })
            return web.Response(
                status=502,
                body=json.dumps({"error": str(e)}).encode(),
                content_type="application/json",
            )

    async def handle_stats(self, request: web.Request) -> web.Response:
        return web.Response(
            text=json.dumps({
                "total_requests": len(self.request_log),
                "backends": self.backends,
                "last_10": self.request_log[-10:],
            }, indent=2),
            content_type="application/json",
        )

    async def cleanup(self, app: web.Application):
        if self.session and not self.session.closed:
            await self.session.close()


def main():
    parser = argparse.ArgumentParser(description="Round-robin HTTP proxy for vLLM")
    parser.add_argument("--port", type=int, default=8190)
    parser.add_argument("--backends", type=str, default="127.0.0.1:8192,127.0.0.1:8193",
                        help="Comma-separated backend host:port pairs")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    args = parser.parse_args()

    backends = [b.strip() for b in args.backends.split(",")]
    proxy = RoundRobinProxy(backends)

    app = web.Application()
    app.on_cleanup.append(proxy.cleanup)

    # Stats endpoint
    app.router.add_get("/proxy_stats", proxy.handle_stats)

    # Forward everything else
    app.router.add_route("*", "/{path:.*}", proxy.handle)

    logger.info(f"Round-robin proxy on {args.host}:{args.port} -> {backends}")
    web.run_app(app, host=args.host, port=args.port, print=logger.info)


if __name__ == "__main__":
    main()
