"""End-to-end MCP client tests (in-memory transport)."""

from __future__ import annotations

from fastmcp import Client

import duffel_mcp.server as server


async def test_tool_args_are_flat(monkeypatch):
    monkeypatch.delenv("DUFFEL_API_KEY_LIVE", raising=False)
    monkeypatch.delenv("DUFFEL_API_KEY", raising=False)
    async with Client(server.mcp) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
        tool = tools["duffel_list_airlines"]
        assert set(tool.input_schema["properties"]) == {
            "limit",
            "after",
            "before",
            "response_format",
        }
        result = await client.call_tool(
            "duffel_list_airlines",
            {"limit": 5},
            raise_on_error=False,
        )
        assert result.is_error is True
        assert "environment variable is not set" in result.content[0].text


async def test_list_resources_and_prompts(monkeypatch):
    async with Client(server.mcp) as client:
        resources = await client.list_resources()
        assert {str(resource.uri) for resource in resources} >= {
            "duffel://airlines",
            "duffel://instructions",
        }
        prompts = await client.list_prompts()
        assert {prompt.name for prompt in prompts} == {
            "book_round_trip",
            "find_cheapest",
            "compare_options",
        }
