"""Input-model validation tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from duffel_mcp.server import (
    FlightSlice,
    OptimizationWeights,
    PassengerInput,
    PassengerType,
    Payment,
    PaymentType,
    SearchFlightsInput,
    TimeRange,
)


def test_time_range_aliases_and_stripping():
    window = TimeRange(**{"from": " 09:00 ", "to": "17:00"})
    assert window.from_time == "09:00"
    assert window.to_time == "17:00"
    # populate_by_name still works.
    assert TimeRange(from_time="09:00", to_time="17:00").from_time == "09:00"


def test_time_range_rejects_invalid_time():
    with pytest.raises(ValidationError):
        TimeRange(**{"from": "25:00", "to": "17:00"})


def test_passenger_requires_type_or_age():
    with pytest.raises(ValidationError):
        PassengerInput()
    with pytest.raises(ValidationError):
        PassengerInput(type=PassengerType.ADULT, age=30)
    assert PassengerInput(type=PassengerType.ADULT).type is PassengerType.ADULT
    assert PassengerInput(age=5).age == 5


def test_weights_must_sum_to_one():
    with pytest.raises(ValidationError):
        OptimizationWeights(price=0.9, duration=0.9, stops=0.9, departure_time=0.9)
    assert OptimizationWeights().price == 0.4


def test_slice_requires_three_letter_iata():
    with pytest.raises(ValidationError):
        FlightSlice(origin="JFKX", destination="LAX", departure_date="2026-01-01")


def test_search_allows_null_cabin_class():
    request = SearchFlightsInput(
        slices=[{"origin": "JFK", "destination": "LAX", "departure_date": "2026-01-01"}],
        passengers=[{"type": "adult"}],
        cabin_class=None,
    )
    assert request.cabin_class is None


def test_card_payment_requires_card_id():
    with pytest.raises(ValidationError):
        Payment(type=PaymentType.CARD, amount="10.00", currency="USD")
    payment = Payment(
        type=PaymentType.CARD,
        amount="10.00",
        currency="USD",
        card_id="tcd_0000A3t2sL46m5eDF45kWW",
    )
    assert payment.card_id.startswith("tcd_")
