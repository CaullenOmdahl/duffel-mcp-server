# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [2.0.0] - 2026-12-12

Audit and remediation against MCP `2026-07-28`, the Duffel API v2 reference,
and current CVE data. Issues: #1–#20.

### Removed

- **Self-hosted checkout flow** (`duffel_create_checkout`, `/checkout/*`,
  `/checkout/{id}/passengers|confirm|success`, the HTML templates, Redis session
  store, and the `duffel-payments.js` component). It called
  `/payments/payment_intents`, which is not part of the current Duffel API, and
  shipped an outdated payment component. Use `duffel_create_order` with a
  `card_id` from a current PCI-compliant Duffel component. (#1, #5, #12)
- `redis`, `python-multipart`, and the `CHECKOUT_*` / `REDIS_URL` configuration.

### Added

- Streamable HTTP transport (`--transport http`, `/mcp`) and a `/healthz` route.
  HTTP+SSE is now an explicitly deprecated `--transport sse` path. (#8)
- Security headers (CSP, `nosniff`, `DENY`, referrer/permissions policy) and a
  bounded per-client rate limiter. (#4)
- Trusted-proxy-aware `X-Forwarded-For` handling via `TRUSTED_PROXIES`. (#4)
- Shared, bounded `httpx.AsyncClient` owned by the MCP lifespan, with retry and
  `Retry-After` support for 429/5xx. (#16)
- Cursor pagination (`after` / `before`) for airlines and offers. (#15)
- `card_id` and `three_d_secure_session_id` support on order payments, plus an
  explicit `type: "instant"` order. (#12)
- `flatten_model` decorator so model-backed tools keep flat MCP argument
  schemas under FastMCP 4. (#9)
- Tests (41), ruff configuration, `uv.lock`, `LICENSE`, `CHANGELOG.md`,
  `docs/COMPLIANCE.md`, and a CI workflow with lint, tests, build, and
  `osv-scanner`. (#20)
- MCPB manifest rewritten for schema v0.3 with the real repository, author,
  entry point, tool list, prompts, and a sensitive API-key config. (#11)

### Changed

- Dependencies: `mcp>=2.3,<3`, `fastmcp>=4.2.9,<5`, `pydantic>=2.12,<3`,
  `starlette>=1.3.1,<2`, `httpx>=0.28.1,<0.30`, `email-validator>=2.2,<3`.
  Python floor is now 3.11. The old floors resolved to 13 known advisories
  (8 High, 5 Medium). (#2)
- Packaging moved to the repository root; `duffel-mcp = "duffel_mcp.server:main"`
  is now a working console script, and `python -m duffel_mcp` works. (#10)
- Tool failures now raise `ToolError`, so MCP clients see `isError: true`
  instead of a successful text result. (#6)
- Progress calls use `report_progress(progress, total, message)`; the message is
  no longer passed as `total`. (#7)
- `duffel_create_order` is annotated `destructiveHint: true`. (#9)
- `duffel_search_partial` groups partial offers by slice identity, counts each
  leg's price once, and states that partial offers are search-only. (#13)
- `duffel_get_booking_link` is documented and errored as legacy Duffel Links. (#14)
- `_json_response()` trims list payloads and always returns valid JSON; markdown
  truncation no longer corrupts JSON output. (#17)
- `TimeRange` uses one `ConfigDict`; `PassengerInput` requires exactly one of
  `type`/`age`; `OptimizationWeights` must sum to 1.0; emails use `EmailStr`;
  nullable `cabin_class` is guarded. (#18)
- Dockerfile uses Python 3.12, installs from `uv.lock`, runs as UID 10001, and
  aligns on port 8080 with `fly.toml` / `render.yaml`; health checks use
  `/healthz`. (#3)
- README, CLAUDE.md, and `llms.txt` now match the implementation; stale
  SSE/checkout/persistence claims were removed. (#19)

### Fixed

- Bare `except` blocks, unused locals, and enum style issues surfaced by ruff.
- Removed the deprecated `datetime.utcnow()` call.
- Tool annotation and manifest drift (10 tools, not 6 or 11).

## [1.1.0] - 2026-02-15

- Smarter search: city codes, mix-and-match legs, layover scoring.
- One-way guard for partial search and a fallback chain.
- Scanner protection and rate-limit guidance.
- FastMCP SSE transport fix and Railway deployment notes.

## [1.0.0] - 2025-11-29

- Initial release: flight search, offer analysis, booking, airline resources,
  prompts, and optimization strategies.
