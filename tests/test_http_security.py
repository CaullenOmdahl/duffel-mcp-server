"""HTTP hardening middleware tests."""

from __future__ import annotations

import json

from duffel_mcp.http_security import (
    RateLimitMiddleware,
    SecurityHeadersMiddleware,
    TrustedProxyResolver,
)


def _scope(path: str = "/mcp", client: str = "203.0.113.9", headers=None) -> dict:
    raw = []
    for key, value in (headers or {}).items():
        raw.append((key.lower().encode(), value.encode()))
    return {
        "type": "http",
        "path": path,
        "client": (client, 12345),
        "headers": raw,
    }


def test_xff_ignored_without_trusted_proxies():
    resolver = TrustedProxyResolver()
    scope = _scope(headers={"x-forwarded-for": "1.2.3.4"})
    assert resolver.client_ip(scope) == "203.0.113.9"


def test_xff_ignored_when_peer_untrusted():
    resolver = TrustedProxyResolver(["10.0.0.0/8"])
    scope = _scope(client="198.51.100.7", headers={"x-forwarded-for": "1.2.3.4"})
    assert resolver.client_ip(scope) == "198.51.100.7"


def test_xff_walks_past_trusted_hops():
    resolver = TrustedProxyResolver(["10.0.0.0/8"])
    scope = _scope(
        client="10.0.0.2",
        headers={"x-forwarded-for": "1.2.3.4, 10.0.0.5"},
    )
    assert resolver.client_ip(scope) == "1.2.3.4"


def test_xff_rightmost_untrusted_wins_against_spoofed_left():
    resolver = TrustedProxyResolver(["10.0.0.0/8"])
    scope = _scope(
        client="10.0.0.2",
        headers={"x-forwarded-for": "9.9.9.9, 1.2.3.4, 10.0.0.5"},
    )
    assert resolver.client_ip(scope) == "1.2.3.4"


async def test_security_headers_are_added():
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body", "body": b"ok"})

    messages = []

    async def send(message):
        messages.append(message)

    middleware = SecurityHeadersMiddleware(app)
    await middleware(_scope(), None, send)
    headers = {key.decode().lower(): value.decode() for key, value in messages[0]["headers"]}
    assert headers["x-content-type-options"] == "nosniff"
    assert "default-src 'none'" in headers["content-security-policy"]
    assert headers["x-frame-options"] == "DENY"


async def test_rate_limit_state_is_bounded():
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def sink(message):
        return None

    middleware = RateLimitMiddleware(app, max_requests=2, window_seconds=60, max_clients=3)
    for i in range(50):
        await middleware(_scope(client=f"198.51.100.{i}"), None, sink)
    assert len(middleware._clients) <= 3


async def test_rate_limit_returns_429():
    calls = 0

    async def app(scope, receive, send):
        nonlocal calls
        calls += 1
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def send(message):
        messages.append(message)

    middleware = RateLimitMiddleware(app, max_requests=1, window_seconds=60)
    messages = []
    await middleware(_scope(), None, send)
    assert messages[0]["status"] == 200

    messages = []
    await middleware(_scope(), None, send)
    assert messages[0]["status"] == 429
    assert json.loads(messages[1]["body"])["error"] == "rate_limited"
    assert calls == 1
