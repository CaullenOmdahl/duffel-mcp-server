"""Flight scoring and optimization tests."""

from __future__ import annotations

from duffel_mcp.server import (
    OptimizationStrategy,
    OptimizationWeights,
    _count_stops,
    _optimize_offers,
    _parse_duration_minutes,
    calculate_flight_score,
)


def _segment(departing_at: str, arriving_at: str) -> dict:
    return {"departing_at": departing_at, "arriving_at": arriving_at}


def _offer(offer_id: str, amount: str, duration: str, segments: list[dict]) -> dict:
    return {
        "id": offer_id,
        "total_amount": amount,
        "total_currency": "USD",
        "slices": [{"duration": duration, "segments": segments}],
    }


def _offers() -> list[dict]:
    return [
        _offer("off_cheap_slow", "100.00", "PT12H0M", [_segment("2026-03-01T08:00:00Z", "2026-03-01T20:00:00Z")]),
        _offer("off_fast_pricey", "300.00", "PT5H0M", [_segment("2026-03-01T09:00:00Z", "2026-03-01T14:00:00Z")]),
        _offer(
            "off_two_stops",
            "150.00",
            "PT9H0M",
            [
                _segment("2026-03-01T06:00:00Z", "2026-03-01T08:00:00Z"),
                _segment("2026-03-01T09:00:00Z", "2026-03-01T12:00:00Z"),
                _segment("2026-03-01T13:00:00Z", "2026-03-01T15:00:00Z"),
            ],
        ),
    ]


def test_parse_duration():
    assert _parse_duration_minutes({"slices": [{"duration": "PT2H30M"}]}) == 150
    assert _parse_duration_minutes({"slices": [{"duration": "PT45M"}]}) == 45


def test_count_stops():
    assert _count_stops(_offers()[0]) == 0
    assert _count_stops(_offers()[2]) == 2


def test_cheapest_ordering():
    result = _optimize_offers(_offers(), OptimizationStrategy.CHEAPEST)
    assert [o["id"] for o in result] == ["off_cheap_slow", "off_two_stops", "off_fast_pricey"]


def test_fastest_ordering():
    result = _optimize_offers(_offers(), OptimizationStrategy.FASTEST)
    assert result[0]["id"] == "off_fast_pricey"


def test_least_stops_ordering():
    result = _optimize_offers(_offers(), OptimizationStrategy.LEAST_STOPS)
    assert result[0]["id"] == "off_cheap_slow"


def test_best_scores_are_bounded():
    offers = _offers()
    weights = OptimizationWeights()
    for offer in offers:
        score = calculate_flight_score(offer, offers, weights)
        assert 0 <= score <= 100


def test_top_n_is_applied():
    result = _optimize_offers(_offers(), OptimizationStrategy.CHEAPEST, top_n=1)
    assert len(result) == 1
    assert result[0]["id"] == "off_cheap_slow"
