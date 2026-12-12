"""HTTP hardening middleware for the Duffel MCP server.

The middleware here is deliberately dependency-free (pure ASGI) so it can wrap
the Starlette app FastMCP builds without adding another runtime dependency.
"""

from __future__ import annotations

import ipaddress
import logging
import time
from collections import OrderedDict
from collections.abc import Iterable

logger = logging.getLogger("duffel_mcp.http")

# Headers applied to every HTTP response. The MCP endpoint is a JSON API, so a
# deny-all CSP is safe and prevents any accidental HTML rendering from becoming
# an execution primitive.
SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (
        b"permissions-policy",
        b"accelerometer=(), camera=(), geolocation=(), microphone=(), payment=()",
    ),
    (
        b"content-security-policy",
        b"default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    ),
)


class TrustedProxyResolver:
    """Resolve the client IP without blindly trusting ``X-Forwarded-For``.

    ``X-Forwarded-For`` is only consulted when the immediate peer is inside a
    configured trusted-proxy network. The header is then walked right-to-left
    and trusted hops are skipped, which is the only spoof-resistant reading of
    the chain.
    """

    def __init__(self, trusted_cidrs: Iterable[str] = ()) -> None:
        self._trusted: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
        for cidr in trusted_cidrs:
            cidr = cidr.strip()
            if not cidr:
                continue
            try:
                self._trusted.append(ipaddress.ip_network(cidr, strict=False))
            except ValueError:
                logger.warning("Ignoring invalid TRUSTED_PROXIES entry: %s", cidr)

    @property
    def enabled(self) -> bool:
        return bool(self._trusted)

    def is_trusted(self, value: str) -> bool:
        try:
            address = ipaddress.ip_address(value)
        except ValueError:
            return False
        return any(address in network for network in self._trusted)

    def client_ip(self, scope: dict) -> str:
        peer = (scope.get("client") or (None, None))[0]
        if not self._trusted or not peer or not self.is_trusted(peer):
            return peer or "unknown"

        raw_headers = scope.get("headers") or []
        forwarded = b""
        for key, value in raw_headers:
            if key.lower() == b"x-forwarded-for":
                forwarded = value
                break
        if not forwarded:
            return peer

        chain = [part.strip() for part in forwarded.decode("latin-1").split(",") if part.strip()]
        for candidate in reversed(chain):
            if not self.is_trusted(candidate):
                return candidate
        # Every hop was a trusted proxy; fall back to the left-most entry.
        return chain[0] if chain else peer


class SecurityHeadersMiddleware:
    """Add security headers to every HTTP response."""

    def __init__(self, app, headers: tuple[tuple[bytes, bytes], ...] = SECURITY_HEADERS) -> None:
        self.app = app
        self.headers = headers

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                existing = {key.lower() for key, _ in message.get("headers", [])}
                merged = list(message.get("headers", []))
                for key, value in self.headers:
                    if key not in existing:
                        merged.append((key, value))
                message = {**message, "headers": merged}
            await send(message)

        await self.app(scope, receive, send_with_headers)


class RateLimitMiddleware:
    """A small bounded fixed-window rate limiter.

    State is bounded to ``max_clients`` entries so unique/spoofed client
    addresses cannot grow memory without limit.
    """

    def __init__(
        self,
        app,
        *,
        max_requests: int = 120,
        window_seconds: float = 60.0,
        max_clients: int = 10_000,
        resolver: TrustedProxyResolver | None = None,
        exempt_paths: tuple[str, ...] = ("/healthz",),
    ) -> None:
        self.app = app
        self.max_requests = max(1, max_requests)
        self.window_seconds = max(1.0, window_seconds)
        self.max_clients = max(1, max_clients)
        self.resolver = resolver or TrustedProxyResolver()
        self.exempt_paths = exempt_paths
        self._clients: OrderedDict[str, tuple[float, int]] = OrderedDict()

    def _check(self, client: str, now: float) -> tuple[bool, int]:
        entry = self._clients.get(client)
        if entry is None or now - entry[0] >= self.window_seconds:
            self._clients[client] = (now, 1)
            self._clients.move_to_end(client)
            while len(self._clients) > self.max_clients:
                self._clients.popitem(last=False)
            return True, self.max_requests - 1

        started, count = entry
        if count >= self.max_requests:
            retry_after = max(1, int(self.window_seconds - (now - started)) + 1)
            return False, retry_after

        self._clients[client] = (started, count + 1)
        self._clients.move_to_end(client)
        return True, self.max_requests - count - 1

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") in self.exempt_paths:
            await self.app(scope, receive, send)
            return

        client = self.resolver.client_ip(scope)
        allowed, remaining = self._check(client, time.monotonic())
        if not allowed:
            logger.warning("Rate limit exceeded for %s", client)
            body = b'{"error":"rate_limited","message":"Too many requests"}'
            await send(
                {
                    "type": "http.response.start",
                    "status": 429,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"retry-after", str(remaining).encode("ascii")),
                        (b"content-length", str(len(body)).encode("ascii")),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return

        async def send_with_limit(message):
            if message["type"] == "http.response.start":
                merged = list(message.get("headers", []))
                merged.append((b"x-ratelimit-remaining", str(remaining).encode("ascii")))
                message = {**message, "headers": merged}
            await send(message)

        await self.app(scope, receive, send_with_limit)
