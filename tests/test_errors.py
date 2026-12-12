"""Error mapping and truncation tests."""

from __future__ import annotations

import json

import httpx
import pytest
from fastmcp.exceptions import ToolError

import duffel_mcp.server as server
from duffel_mcp.server import (
    CHARACTER_LIMIT,
    _handle_api_error,
    _json_response,
)
from duffel_mcp.server import ToolError as DuffelToolError


def _response(status: int, payload: dict) -> httpx.Response:
    return httpx.Response(
        status,
        json=payload,
        request=httpx.Request("GET", "https://api.duffel.com/air/offers"),
    )


def test_error_includes_duffel_code_and_docs():
    response = _response(
        422,
        {
            "errors": [
                {
                    "title": "Invalid offer",
                    "message": "The offer has expired",
                    "code": "offer_expired",
                    "documentation_url": "https://duffel.com/docs/api/errors",
                }
            ]
        },
    )
    error = httpx.HTTPStatusError("bad request", request=response.request, response=response)
    message = _handle_api_error(error)
    assert "422" in message
    assert "The offer has expired" in message
    assert "offer_expired" in message
    assert "duffel.com/docs/api/errors" in message


def test_error_falls_back_to_status_guidance():
    response = _response(401, {"errors": []})
    error = httpx.HTTPStatusError("unauthorized", request=response.request, response=response)
    assert "Authentication failed" in _handle_api_error(error)


def test_timeout_is_mapped():
    assert "timed out" in _handle_api_error(httpx.ReadTimeout("slow"))


async def test_missing_api_key_raises_tool_error(monkeypatch, ctx):
    monkeypatch.delenv("DUFFEL_API_KEY_LIVE", raising=False)
    monkeypatch.delenv("DUFFEL_API_KEY", raising=False)
    with pytest.raises(DuffelToolError):
        await server.duffel_list_airlines(limit=5, ctx=ctx)


def test_json_truncation_stays_valid_json():
    payload = {"data": [{"id": f"off_{i}", "blob": "x" * 500} for i in range(200)]}
    text = _json_response(payload, "offers")
    parsed = json.loads(text)
    assert parsed["truncated"] is True
    assert parsed["total"] == 200
    assert parsed["returned"] < 200
    assert len(text) <= CHARACTER_LIMIT + 200


def test_json_small_payload_is_plain():
    payload = {"data": [{"id": "off_1"}]}
    assert json.loads(_json_response(payload)) == payload


def test_tool_errors_are_fastmcp_errors():
    assert issubclass(DuffelToolError, ToolError)
