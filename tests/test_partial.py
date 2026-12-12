"""Partial-offer grouping and pagination tests."""

from __future__ import annotations

import httpx
import respx

import duffel_mcp.server as server


def _leg(offer_id: str, origin: str, destination: str, date: str, amount: str) -> dict:
    return {
        "id": offer_id,
        "total_amount": amount,
        "total_currency": "USD",
        "owner": {"name": "Test Air"},
        "slices": [
            {
                "origin": {"iata_code": origin},
                "destination": {"iata_code": destination},
                "departure_date": date,
                "duration": "PT2H0M",
                "segments": [
                    {
                        "origin": {"iata_code": origin},
                        "destination": {"iata_code": destination},
                        "departing_at": f"{date}T08:00:00Z",
                        "arriving_at": f"{date}T10:00:00Z",
                    }
                ],
            }
        ],
    }


@respx.mock
async def test_partial_offers_group_by_slice(api_key, ctx):
    respx.post("https://api.duffel.com/air/partial_offer_requests").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": {
                    "offers": [
                        _leg("off_out_1", "JFK", "LAX", "2026-03-01", "100.00"),
                        _leg("off_out_2", "JFK", "LAX", "2026-03-01", "120.00"),
                        _leg("off_ret_1", "LAX", "JFK", "2026-03-10", "150.00"),
                    ]
                }
            },
        )
    )

    result = await server.duffel_search_partial(
        slices=[
            {"origin": "JFK", "destination": "LAX", "departure_date": "2026-03-01"},
            {"origin": "LAX", "destination": "JFK", "departure_date": "2026-03-10"},
        ],
        ctx=ctx,
    )

    assert "Leg 1" in result
    assert "Leg 2" in result
    # Cheapest is 100 + 150, counted once each, not 100 + 100 + 150 + 150.
    assert "USD 250.00" in result
    assert "Leg 1: Test Air at USD 100.00" in result
    assert "Leg 2: Test Air at USD 150.00" in result
    assert "search-only" in result


@respx.mock
async def test_partial_unmatched_offers_are_reported(api_key, ctx):
    respx.post("https://api.duffel.com/air/partial_offer_requests").mock(
        return_value=httpx.Response(
            200,
            json={"data": {"offers": [_leg("off_xxx", "SFO", "SEA", "2026-03-01", "90.00")]}},
        )
    )
    result = await server.duffel_search_partial(
        slices=[
            {"origin": "JFK", "destination": "LAX", "departure_date": "2026-03-01"},
            {"origin": "LAX", "destination": "JFK", "departure_date": "2026-03-10"},
        ],
        ctx=ctx,
    )
    assert "did not match a requested slice" in result


@respx.mock
async def test_airlines_pagination_cursor_is_sent(api_key, ctx):
    route = respx.get("https://api.duffel.com/air/airlines").mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"name": "Test Air", "iata_code": "TA"}], "meta": {"after": "next-cursor"}},
        )
    )
    result = await server.duffel_list_airlines(limit=1, after="cursor-1", ctx=ctx)
    assert route.calls[0].request.url.params["after"] == "cursor-1"
    assert "next-cursor" in result


@respx.mock
async def test_offers_pagination_cursor_is_sent(api_key, ctx):
    route = respx.get("https://api.duffel.com/air/offers").mock(
        return_value=httpx.Response(
            200,
            json={"data": [], "meta": {"before": "prev-cursor"}},
        )
    )
    result = await server.duffel_list_offers(
        offer_request_id="orq_0000000000", before="cursor-0", ctx=ctx
    )
    assert route.calls[0].request.url.params["before"] == "cursor-0"
    assert "prev-cursor" in result


async def test_progress_total_is_numeric(api_key, ctx, monkeypatch):
    # The progress helper must never receive a string as `total`.
    seen: list[tuple] = []

    class Recorder:
        async def report_progress(self, progress, total=None, message=None):
            seen.append((progress, total, message))

    import duffel_mcp.server as s

    async def fake_request(*args, **kwargs):
        return {"data": {"id": "orq_1", "offers": [], "slices": [], "passengers": []}}

    monkeypatch.setattr(s, "_make_api_request", fake_request)
    await s.duffel_search_flights(
        slices=[{"origin": "JFK", "destination": "LAX", "departure_date": "2026-03-01"}],
        passengers=[{"type": "adult"}],
        ctx=Recorder(),
    )
    assert seen
    assert all(isinstance(total, float) for _, total, _ in seen)
