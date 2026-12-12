"""Shared fixtures for the Duffel MCP test suite."""

from __future__ import annotations

import pytest

import duffel_mcp.server as server

TEST_KEY = "duffel_test_key"


class FakeContext:
    """Minimal stand-in for ``fastmcp.Context``."""

    def __init__(self) -> None:
        self.progress: list[tuple[float, float | None, str | None]] = []

    async def report_progress(self, progress, total=None, message=None):
        self.progress.append((progress, total, message))

    async def info(self, message, **kwargs):
        return None

    async def debug(self, message, **kwargs):
        return None

    async def warning(self, message, **kwargs):
        return None

    async def error(self, message, **kwargs):
        return None


@pytest.fixture(autouse=True)
async def _reset_http_client():
    """Ensure each test owns a fresh shared HTTP client."""
    await server._close_client()
    yield
    await server._close_client()


@pytest.fixture
def api_key(monkeypatch):
    monkeypatch.setenv("DUFFEL_API_KEY_LIVE", TEST_KEY)
    return TEST_KEY


@pytest.fixture
def ctx() -> FakeContext:
    return FakeContext()
