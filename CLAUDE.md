# CLAUDE.md

Repository guide for coding agents working on the Duffel MCP server.

## Project Overview

A Model Context Protocol server for the Duffel flight booking API. It exposes
flight search, offer analysis, seat maps, airline reference data, flexible-date
comparison, and instant order creation.

- Protocol: MCP `2026-07-28` (the SDK negotiates older revisions too)
- SDK: `fastmcp>=4.2` on top of `mcp>=2.3`
- Python: 3.11+
- Transports: `stdio` (default) and Streamable HTTP; HTTP+SSE is deprecated

## Commands

```bash
# Install (runtime + dev) from the lockfile
uv sync --frozen --extra dev

# Run (stdio)
uv run duffel-mcp
# or: uv run python -m duffel_mcp

# Run (Streamable HTTP); health at /healthz
uv run duffel-mcp --transport http --host 0.0.0.0 --port 8080

# Deprecated SSE (existing integrations only)
uv run duffel-mcp --transport sse --host 0.0.0.0 --port 8080

# Tests / lint / build / CVE scan
uv run pytest
uv run ruff check .
uv run python -m build
osv-scanner --lockfile uv.lock

# Docker
docker build -t duffel-mcp .
docker run -p 8080:8080 -e DUFFEL_API_KEY_LIVE=xxx duffel-mcp
```

Quick registration check:

```bash
uv run python -c "import asyncio, duffel_mcp.server as s; print(len(asyncio.run(s.mcp.list_tools())))"
```

## Architecture

```
duffel_mcp/
  __init__.py        # __version__
  __main__.py        # python -m duffel_mcp
  server.py          # models, tools, resources, prompts, HTTP entry point
  http_security.py   # security headers, rate limiting, trusted-proxy IP resolution
  manifest.json      # MCPB manifest (schema v0.3)
tests/               # pytest suite (no live Duffel key required)
```

`server.py` contains:

- Pydantic input models and the `flatten_model` decorator, which exposes a
  single model parameter as flat MCP tool arguments (FastMCP 4 otherwise nests
  it under `params`).
- `_make_api_request()` / `_request_with_retry()`: one shared `httpx.AsyncClient`
  owned by the FastMCP lifespan, with bounded retries for 429/5xx.
- Optimization/scoring: `calculate_flight_score()`, `_optimize_offers()`.
- 10 tools, 2 concrete resources + 2 templates, 3 prompts.
- Streamable HTTP entry point with `SecurityHeadersMiddleware` and
  `RateLimitMiddleware`.

### Tool inventory

`duffel_search_flights`, `duffel_analyze_offers`, `duffel_get_offer`,
`duffel_list_offers`, `duffel_create_order`, `duffel_get_seat_map`,
`duffel_list_airlines`, `duffel_flexible_search`, `duffel_search_partial`,
`duffel_get_booking_link`.

### Resources

- `duffel://airlines`
- `duffel://airlines/{iata_code}`
- `duffel://places/{query}`
- `duffel://instructions` — the agent playbook; keep it in sync with tool behavior

### Prompts

- `book_round_trip`
- `find_cheapest`
- `compare_options`

## Protocol Rules

- **Errors:** raise `ToolError` (subclass of `fastmcp.exceptions.ToolError`).
  Never return an error string from a tool; MCP clients rely on `isError`.
- **Progress:** `await ctx.report_progress(progress, total, message)` — the
  message is the *third* argument. `total` must be numeric.
- **Arguments:** keep tool schemas flat. Use `@flatten_model(Model)` for new
  model-backed tools.
- **Transport:** Streamable HTTP (`--transport http`, `/mcp`). Do not add new
  SSE-only behavior.
- **Output:** markdown by default, JSON via `response_format="json"`. Use
  `_json_response()` so truncation stays parseable.

## Duffel API Notes

- `Duffel-Version: v2`.
- Offer requests accept `max_connections` and per-slice `departure_time` /
  `arrival_time` windows.
- Orders are created with `type: "instant"` and exactly one `selected_offers`
  entry. Payments may be `balance`, `arc_bsp_cash`, or `card` (a Duffel
  `card_id` from a PCI-compliant component; never raw card data).
- `GET /air/airlines` and `GET /air/offers` are cursor-paginated (`after` /
  `before`). Expose the cursors; don't silently truncate.
- `duffel_search_partial` uses partial offer requests. Each partial offer has
  one slice and is **search-only**: the endpoint that combined partial offers
  into a bookable fare is deprecated.
- `duffel_get_booking_link` uses legacy Duffel Links. It only works for
  organisations that already have access; do not describe it as the recommended
  path.
- The self-hosted `/checkout/*` flow and `payment_intents` calls were removed in
  2.0 because Duffel's current API does not expose those endpoints.

## Configuration

Required: `DUFFEL_API_KEY_LIVE` (alias `DUFFEL_API_KEY`).

Key permissions: `air.offer_requests.create`, `air.offers.read`,
`air.orders.create`, `air.airlines.read`.

Useful optional variables: `DUFFEL_API_BASE_URL`, `DUFFEL_CHARACTER_LIMIT`,
`DUFFEL_TIMEOUT_SECONDS`, `DUFFEL_MAX_RETRIES`, `HOST`, `PORT`, `MCP_PATH`,
`ALLOWED_HOSTS`, `ALLOWED_ORIGINS`, `TRUSTED_PROXIES`,
`RATE_LIMIT_REQUESTS`, `RATE_LIMIT_WINDOW_SECONDS`, `DUFFEL_LINKS_*`.

All logging goes to stderr; stdout is reserved for the MCP protocol.

## Deployment

- **Railway:** Dockerfile builder; set `DUFFEL_API_KEY_LIVE`.
- **Fly.io:** `fly.toml` uses port 8080 and `/healthz`.
- **Render:** `render.yaml` uses the Docker runtime and `/healthz`.
- **Docker:** non-root UID 10001, installs from `uv.lock`, exposes 8080.

## Testing

Tests use `respx` to mock Duffel; no live key is needed. Keep the suite green
and add a regression test for every bug fix. `tests/test_registration.py`
asserts the tool/resource/prompt inventory and manifest consistency.

## Change Discipline

- Do not reintroduce removed payment-intent code.
- Do not weaken the trusted-proxy or rate-limit middleware without tests.
- Update `README.md`, `manifest.json`, and `docs/COMPLIANCE.md` when the tool
  inventory or protocol behavior changes.
- Keep dependency floors at or above the versions in `uv.lock`; CI fails on
  High/Critical CVEs.
