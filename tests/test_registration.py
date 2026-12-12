"""Component registration and manifest consistency tests."""

from __future__ import annotations

import json
from pathlib import Path

import duffel_mcp.server as server

EXPECTED_TOOLS = {
    "duffel_search_flights",
    "duffel_analyze_offers",
    "duffel_get_offer",
    "duffel_list_offers",
    "duffel_create_order",
    "duffel_get_seat_map",
    "duffel_list_airlines",
    "duffel_flexible_search",
    "duffel_search_partial",
    "duffel_get_booking_link",
}


async def test_tools_are_registered():
    tools = await server.mcp.list_tools()
    assert {tool.name for tool in tools} == EXPECTED_TOOLS


async def test_create_order_is_destructive():
    tool = await server.mcp.get_tool("duffel_create_order")
    assert tool.annotations.destructive_hint is True
    assert tool.annotations.read_only_hint is False


async def test_resource_templates_are_registered():
    templates = await server.mcp.list_resource_templates()
    assert {"duffel://airlines/{iata_code}", "duffel://places/{query}"} == {
        template.uri_template for template in templates
    }


async def test_prompts_are_registered():
    prompts = await server.mcp.list_prompts()
    assert {"book_round_trip", "find_cheapest", "compare_options"} == {
        prompt.name for prompt in prompts
    }


def test_manifest_matches_registered_tools():
    manifest_path = Path(server.__file__).parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["manifest_version"] == "0.3"
    assert manifest["version"] == server.__version__
    assert manifest["server"]["mcp_config"]["command"]
    assert manifest["repository"]["url"] == "https://github.com/CaullenOmdahl/duffel-mcp-server"
    assert {tool["name"] for tool in manifest["tools"]} == EXPECTED_TOOLS
