# Conformance and audit notes

This document records what the server claims to conform to, the evidence used,
and the deliberate limitations. It is updated whenever the tool inventory or
protocol behavior changes.

## MCP

| Area | Status | Notes |
|------|--------|-------|
| Protocol revision | `2026-07-28` | `mcp==2.3.0` advertises `LATEST_PROTOCOL_VERSION = 2026-07-28`; FastMCP 4 negotiates older revisions for legacy clients. |
| `server/discover` | Supported | Provided by the SDK for the sessionless revision. |
| `resultType` | Supported | SDK emits `complete` / `input_required`; this server never returns interim results. |
| Stateless requests | Supported | No server-side session state is required by any tool. |
| Tool errors | Supported | Tools raise `fastmcp.exceptions.ToolError`; clients receive `isError: true`. |
| Progress | Supported | `ctx.report_progress(progress, total, message)` with numeric `total`. |
| Tool input schemas | Supported | Flat JSON objects (`flatten_model`) with Pydantic validation, descriptions, and constraints. |
| Tool annotations | Supported | Read-only/destructive/idempotent/open-world hints match side effects; `duffel_create_order` is marked destructive. |
| Structured output | Not adopted | Tools return human-readable text or a JSON string. MCP permits text-only results; adopting `structuredContent` is tracked as an enhancement, not a conformance failure. |
| Resources | Supported | 2 concrete resources and 2 RFC 6570 templates. |
| Prompts | Supported | 3 prompts. |
| stdio transport | Supported | Default. |
| Streamable HTTP | Supported | `/mcp`, plus `/healthz`. |
| HTTP+SSE | Deprecated | Opt-in `--transport sse` only. The MCP `2026-07-28` deprecated-features registry lists HTTP+SSE as deprecated, with Streamable HTTP as the migration path. |
| Host/Origin protection | Supported | `allowed_hosts` / `allowed_origins` from `ALLOWED_HOSTS` / `ALLOWED_ORIGINS`; FastMCP also protects localhost-bound servers. |

Evidence:

- <https://modelcontextprotocol.io/specification/2026-07-28/changelog>
- <https://modelcontextprotocol.io/specification/2026-07-28/deprecated>
- <https://modelcontextprotocol.io/specification/2026-07-28/server/tools>

## Duffel API v2

| Call | Used by | Notes |
|------|---------|-------|
| `POST /air/offer_requests` | `duffel_search_flights`, `duffel_flexible_search` | `return_offers`, `max_connections`, per-slice time windows. |
| `GET /air/offers` | `duffel_analyze_offers`, `duffel_list_offers` | Cursor pagination and `sort`/`max_connections` filters. |
| `GET /air/offers/{id}` | `duffel_get_offer` | `return_available_services`. |
| `POST /air/orders` | `duffel_create_order` | `type: "instant"`, one selected offer, `balance` / `arc_bsp_cash` / `card` payments. |
| `GET /air/seat_maps` | `duffel_get_seat_map` | `offer_id` query. |
| `GET /air/airlines` | `duffel_list_airlines`, resources | Cursor pagination. |
| `GET /air/places` | `duffel://places/{query}` | Airport/city search. |
| `POST /air/partial_offer_requests` | `duffel_search_partial` | Search-only; see limitation below. |
| `POST /links/sessions` | `duffel_get_booking_link` | Legacy Duffel Links; existing integrations only. |

Removed: `/payments/payment_intents` and `.../actions/confirm`. These are not in
the current Duffel API reference. The 2.0 release removes the checkout flow that
used them rather than shipping a broken payment path.

Evidence:

- <https://duffel.com/docs/api/v2/offer-requests/create-offer-request>
- <https://duffel.com/docs/api/v2/offers/get-offer-by-id>
- <https://duffel.com/docs/api/v2/orders/create-order>
- <https://duffel.com/docs/api/v2/seat-maps/get-seat-maps>
- <https://duffel.com/docs/api/v2/airlines/get-airlines>
- <https://duffel.com/docs/api/v2/partial-offer-requests/create-partial-offer-request>
- <https://duffel.com/docs/guides/duffel-links> (legacy notice)
- <https://duffel.com/docs/guides/paying-with-customer-cards>

## Security and dependencies

- `uv.lock` pins the full graph; `osv-scanner --lockfile uv.lock` reports zero
  known vulnerabilities for the resolved set.
- Dependency floors are at or above the first fixed versions for the advisories
  that affected the old floors (`mcp>=1.28.1`, `pydantic>=2.4`, `starlette>=1.3.1`),
  and the project now uses `mcp>=2.3` / `fastmcp>=4.2` / `starlette>=1.3.1`.
- Docker installs from the lock, runs as UID 10001, and exposes `/healthz`.
- HTTP middleware adds a deny-all CSP, `nosniff`, `DENY` framing,
  `Referrer-Policy: no-referrer`, a permissions policy, and a bounded rate limit.
- `X-Forwarded-For` is only trusted behind configured proxy CIDRs.
- No card data is accepted or rendered; the legacy checkout HTML surface was
  removed.

## Deliberate limitations

1. **Structured tool output.** All tools return text (markdown or a JSON
   string). MCP allows this; a future release can return Pydantic models and
   `structuredContent`.
2. **Partial-offer booking.** Duffel's `/partial_offer_requests/{id}/fares`
   endpoint is deprecated. The tool compares per-leg prices but does not claim a
   combination can be booked.
3. **Legacy Duffel Links.** `duffel_get_booking_link` remains for existing
   organisations, but Duffel no longer offers Links to new customers.
4. **No card capture.** The server accepts a Duffel `card_id` produced by a
   PCI-compliant client component. It never collects raw card data.
