# Duffel MCP Server

A [Model Context Protocol](https://modelcontextprotocol.io) server for the
[Duffel](https://duffel.com) flight booking API. It lets an LLM search flights,
compare offers, inspect seat maps, and create instant bookings.

- **Protocol:** MCP `2026-07-28` (with backward-compatible negotiation for
  earlier revisions) via `mcp>=2.3` / `fastmcp>=4.2`
- **Transports:** `stdio` (default) and Streamable HTTP (`/mcp`).
  HTTP+SSE remains available only as a deprecated `--transport sse` path.
- **Python:** 3.11+

## Tools

| Tool | What it does |
|------|--------------|
| `duffel_search_flights` | Search one-way, round-trip, or multi-city itineraries |
| `duffel_analyze_offers` | Rank an existing search with cheapest/fastest/best scoring |
| `duffel_get_offer` | Fetch current pricing and itinerary for one offer |
| `duffel_list_offers` | List, filter, sort, and paginate offers from an offer request |
| `duffel_create_order` | Create an instant booking (balance, ARC/BSP cash, or a Duffel `card_id`) |
| `duffel_get_seat_map` | Seat maps with window/aisle inference and adjacent-seat pairs |
| `duffel_list_airlines` | Paginated airline reference data |
| `duffel_flexible_search` | Compare cheapest fares across +/- N departure dates |
| `duffel_search_partial` | Per-leg price comparison across airlines (search-only) |
| `duffel_get_booking_link` | **Legacy** Duffel Links page for existing integrations only |

`duffel_search_partial` is deliberately **search-only**. Duffel's endpoint for
combining partial offers into a bookable fare is deprecated, and
`duffel_create_order` books exactly one full offer.

## Resources

- `duffel://airlines` — all airlines
- `duffel://airlines/{iata_code}` — one airline
- `duffel://places/{query}` — airport/city search
- `duffel://instructions` — agent guidelines for tool selection and booking

## Prompts

- `book_round_trip`
- `find_cheapest`
- `compare_options`

## Install

```bash
git clone https://github.com/CaullenOmdahl/duffel-mcp-server.git
cd duffel-mcp-server
uv sync --frozen          # runtime + dev dependencies from uv.lock
```

Or install the package into an existing environment:

```bash
pip install .
```

## Configure

| Variable | Required | Purpose |
|----------|----------|---------|
| `DUFFEL_API_KEY_LIVE` | yes | Duffel API key (`DUFFEL_API_KEY` is accepted as an alias) |
| `DUFFEL_API_BASE_URL` | no | Override the API base (default `https://api.duffel.com`) |
| `DUFFEL_API_VERSION` | no | `Duffel-Version` header (default `v2`) |
| `DUFFEL_CHARACTER_LIMIT` | no | Max characters per tool response (default `25000`) |
| `DUFFEL_TIMEOUT_SECONDS` | no | Request timeout (default `30`) |
| `DUFFEL_MAX_RETRIES` | no | Retries for 429/5xx (default `2`) |
| `HOST` / `PORT` | no | HTTP bind address (default `127.0.0.1:8000`) |
| `MCP_PATH` | no | Streamable HTTP path (default `/mcp`) |
| `ALLOWED_HOSTS` / `ALLOWED_ORIGINS` | no | Comma-separated allowlists for Host/Origin checks |
| `TRUSTED_PROXIES` | no | Comma-separated CIDRs whose `X-Forwarded-For` is trusted |
| `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_SECONDS` | no | HTTP rate limit (default 120 / 60s) |
| `DUFFEL_LINKS_*` | no | Legacy Duffel Links branding/redirects |

The key needs `air.offer_requests.create`, `air.offers.read`,
`air.orders.create`, and `air.airlines.read`.

## Run

```bash
# stdio, for an MCP client such as Claude Desktop
duffel-mcp

# Streamable HTTP
duffel-mcp --transport http --host 0.0.0.0 --port 8080
# -> http://localhost:8080/mcp, health at /healthz

# Deprecated HTTP+SSE, existing integrations only
duffel-mcp --transport sse --host 0.0.0.0 --port 8080
```

Example MCP client configuration:

```json
{
  "mcpServers": {
    "duffel": {
      "command": "uv",
      "args": ["--directory", "/path/to/duffel-mcp-server", "run", "duffel-mcp"],
      "env": { "DUFFEL_API_KEY_LIVE": "your_key" }
    }
  }
}
```

## Booking and card data

This server never accepts raw card numbers, CVVs, or expiry dates. For card
payments, collect the card with a PCI-compliant Duffel component on your own
site, then pass the resulting `card_id` (and `three_d_secure_session_id` when
required) to `duffel_create_order`. Balance and ARC/BSP cash payments work
directly.

`duffel_get_booking_link` uses legacy Duffel Links. Duffel no longer offers
Links to new customers; the tool only works for organisations that already have
access.

## Security

- All tool failures raise `ToolError`, so MCP clients receive `isError: true`.
- The HTTP transport adds a deny-all CSP, `nosniff`, `DENY` framing, and a
  bounded per-client rate limit.
- `X-Forwarded-For` is only honoured when the immediate peer is in
  `TRUSTED_PROXIES`; the header is walked right-to-left past trusted hops.
- The container runs as a non-root user from the committed `uv.lock`.
- `osv-scanner` runs in CI on every push and fails on known vulnerabilities.

## Deployment

| Platform | Notes |
|----------|-------|
| Docker | `docker build -t duffel-mcp . && docker run -p 8080:8080 -e DUFFEL_API_KEY_LIVE=xxx duffel-mcp` |
| Fly.io | `fly launch && fly secrets set DUFFEL_API_KEY_LIVE=xxx` (see `fly.toml`) |
| Render | Blueprint in `render.yaml`; set the key in the dashboard |
| Railway | Dockerfile builder; set the key in project variables |

The image listens on `8080`, exposes `/healthz`, and runs as UID 10001.

## Development

```bash
uv sync --frozen --extra dev
uv run pytest
uv run ruff check .
uv run python -m build
osv-scanner --lockfile uv.lock
```

## Migrating from 1.x

The 2.0 release removes the self-hosted checkout flow. It depended on
`/payments/payment_intents`, which is not part of the current Duffel API, and
shipped an outdated `duffel-payments.js` component. Use `duffel_create_order`
with a `card_id` from a current Duffel component, or one of the balance/ARC
payment methods.

Other breaking changes:

- `duffel_create_checkout` and the `/checkout/*` routes are gone.
- Tool arguments are flat objects (the same shape as 1.x); the `params` wrapper
  is not used.
- The networked transport is Streamable HTTP; `--transport sse` is deprecated.
- `duffel_search_partial` is explicitly search-only.
- Dependency floors require Python 3.11+.

See [CHANGELOG.md](CHANGELOG.md) for the full list.

## License

MIT

## Documentation

- [docs/COMPLIANCE.md](docs/COMPLIANCE.md) — MCP/Duffel conformance notes
- [CLAUDE.md](CLAUDE.md) — repository guide for coding agents
