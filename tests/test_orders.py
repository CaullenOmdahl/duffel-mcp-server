"""Order creation payload tests."""

from __future__ import annotations

import json

import httpx
import respx

import duffel_mcp.server as server

PASSENGER = {
    "id": "pas_00009hj8USM7Ncg31cBCLL",
    "given_name": "Amelia",
    "family_name": "Earhart",
    "born_on": "1987-07-24",
    "email": "amelia@example.com",
    "phone_number": "+14155552671",
    "title": "ms",
    "gender": "f",
}


@respx.mock
async def test_create_order_sends_instant_card_payment(api_key, ctx):
    route = respx.post("https://api.duffel.com/air/orders").mock(
        return_value=httpx.Response(
            201,
            json={
                "data": {
                    "id": "ord_00009hthhsUZ8W4LxQgkjo",
                    "booking_reference": "RZPNX8",
                    "total_amount": "100.00",
                    "total_currency": "USD",
                    "booking_status": {"status": "confirmed"},
                    "passengers": [],
                    "slices": [],
                }
            },
        )
    )

    result = await server.duffel_create_order(
        selected_offers=["off_00009htYpSCXrwaB9DnUm0"],
        passengers=[PASSENGER],
        payments=[
            {
                "type": "card",
                "amount": "100.00",
                "currency": "USD",
                "card_id": "tcd_0000A3t2sL46m5eDF45kWW",
            }
        ],
        ctx=ctx,
    )

    payload = json.loads(route.calls[0].request.content)
    assert payload["data"]["type"] == "instant"
    assert payload["data"]["payments"][0]["type"] == "card"
    assert payload["data"]["payments"][0]["card_id"] == "tcd_0000A3t2sL46m5eDF45kWW"
    assert "RZPNX8" in result
