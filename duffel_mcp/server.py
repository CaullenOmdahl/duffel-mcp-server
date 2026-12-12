#!/usr/bin/env python3
"""
Duffel MCP Server.

Tools for searching flights, inspecting offers, and creating bookings through
the Duffel API, exposed over the Model Context Protocol.

Design goals:
- Speak the current MCP revision through the maintained `mcp`/`fastmcp` SDKs.
- Fail loudly: tool errors raise so clients see ``isError: true``.
- Keep all network state in one bounded, retrying HTTP client.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import logging
import os
import random
import re
import sys
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, TypedDict

import httpx
from fastmcp import Context, FastMCP
from fastmcp.exceptions import ToolError as FastMCPToolError
from pydantic import BaseModel, ConfigDict, EmailStr, Field, model_validator

if __package__ in (None, ""):  # Allow `python duffel_mcp/server.py`.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from duffel_mcp import __version__
from duffel_mcp.http_security import (
    RateLimitMiddleware,
    SecurityHeadersMiddleware,
    TrustedProxyResolver,
)

# Configure logging to stderr (stdout is reserved for the MCP protocol).
logging.basicConfig(
    level=os.getenv("DUFFEL_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("duffel_mcp")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_BASE_URL = os.getenv("DUFFEL_API_BASE_URL", "https://api.duffel.com").rstrip("/")
API_VERSION = os.getenv("DUFFEL_API_VERSION", "v2")
CHARACTER_LIMIT = max(1000, int(os.getenv("DUFFEL_CHARACTER_LIMIT", "25000")))
DEFAULT_TIMEOUT = float(os.getenv("DUFFEL_TIMEOUT_SECONDS", "30"))
CONNECT_TIMEOUT = float(os.getenv("DUFFEL_CONNECT_TIMEOUT_SECONDS", "10"))
MAX_RETRIES = max(0, int(os.getenv("DUFFEL_MAX_RETRIES", "2")))
MAX_BACKOFF_SECONDS = float(os.getenv("DUFFEL_MAX_BACKOFF_SECONDS", "8"))
RETRY_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

# Legacy Duffel Links configuration. Duffel documents this as a legacy product
# closed to new integrations, so these only matter for orgs that already have
# access.
DUFFEL_LINKS_LOGO_URL = os.getenv("DUFFEL_LINKS_LOGO_URL", "")
DUFFEL_LINKS_PRIMARY_COLOR = os.getenv("DUFFEL_LINKS_PRIMARY_COLOR", "#354640")
DUFFEL_LINKS_SUCCESS_URL = os.getenv("DUFFEL_LINKS_SUCCESS_URL", "")
DUFFEL_LINKS_FAILURE_URL = os.getenv("DUFFEL_LINKS_FAILURE_URL", "")
DUFFEL_LINKS_ABANDONMENT_URL = os.getenv("DUFFEL_LINKS_ABANDONMENT_URL", "")

# Legacy Duffel Links configuration. Duffel Documents this as a legacy product
# that is closed to new integrations, so these env vars only matter for orgs
# that already have access.
DUFFEL_LINKS_LOGO_URL = os.getenv("DUFFEL_LINKS_LOGO_URL", "")
DUFFEL_LINKS_PRIMARY_COLOR = os.getenv("DUFFEL_LINKS_PRIMARY_COLOR", "#354640")
DUFFEL_LINKS_SUCCESS_URL = os.getenv("DUFFEL_LINKS_SUCCESS_URL", "")
DUFFEL_LINKS_FAILURE_URL = os.getenv("DUFFEL_LINKS_FAILURE_URL", "")
DUFFEL_LINKS_ABANDONMENT_URL = os.getenv("DUFFEL_LINKS_ABANDONMENT_URL", "")


def _api_key() -> str:
    """Read the Duffel key at call time so tests and reloads work."""
    return os.getenv("DUFFEL_API_KEY_LIVE") or os.getenv("DUFFEL_API_KEY") or ""


def _get_http_headers() -> dict[str, str]:
    """Get headers for Duffel API requests."""
    return {
        "Authorization": f"Bearer {_api_key()}",
        "Duffel-Version": API_VERSION,
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
        "User-Agent": f"duffel-mcp/{__version__}",
    }


# ---------------------------------------------------------------------------
# HTTP client (shared, bounded, retrying)
# ---------------------------------------------------------------------------

_http_client: httpx.AsyncClient | None = None
_client_lock = asyncio.Lock()


async def _get_client() -> httpx.AsyncClient:
    """Return the shared HTTP client, creating it lazily and thread-safely."""
    global _http_client
    if _http_client is None or _http_client.is_closed:
        async with _client_lock:
            if _http_client is None or _http_client.is_closed:
                _http_client = httpx.AsyncClient(
                    base_url=API_BASE_URL,
                    timeout=httpx.Timeout(
                        DEFAULT_TIMEOUT,
                        connect=CONNECT_TIMEOUT,
                    ),
                    limits=httpx.Limits(
                        max_connections=20,
                        max_keepalive_connections=10,
                    ),
                )
    return _http_client


async def _close_client() -> None:
    """Close the shared client (used by the MCP lifespan and tests)."""
    global _http_client
    if _http_client is not None and not _http_client.is_closed:
        await _http_client.aclose()
    _http_client = None


async def _request_with_retry(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json_data: dict[str, Any] | None = None,
) -> httpx.Response:
    """Issue a request, retrying throttling and transient upstream failures."""
    client = await _get_client()
    last_response: httpx.Response | None = None

    for attempt in range(MAX_RETRIES + 1):
        response = await client.request(
            method,
            path,
            headers=_get_http_headers(),
            params=params,
            json=json_data,
        )
        last_response = response
        if response.status_code not in RETRY_STATUS_CODES or attempt == MAX_RETRIES:
            return response

        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                delay = float(retry_after)
            except ValueError:
                delay = 2.0**attempt
        else:
            delay = 2.0**attempt + random.random()
        delay = min(max(delay, 0.0), MAX_BACKOFF_SECONDS)
        logger.warning(
            "Duffel API %s %s returned %s; retrying in %.1fs (attempt %d/%d)",
            method,
            path,
            response.status_code,
            delay,
            attempt + 1,
            MAX_RETRIES + 1,
        )
        await asyncio.sleep(delay)

    assert last_response is not None
    return last_response


@asynccontextmanager
async def _lifespan(server: FastMCP) -> AsyncIterator[None]:
    """Own the shared HTTP client for the lifetime of the server."""
    await _get_client()
    try:
        yield
    finally:
        await _close_client()


# Initialize the MCP server.
mcp = FastMCP(
    "duffel_mcp",
    version=__version__,
    lifespan=_lifespan,
    instructions=(
        "Search flights, compare offers and create Duffel bookings. "
        "Use duffel_search_flights for a specific itinerary, "
        "duffel_flexible_search for date-range price comparisons, and "
        "duffel_get_offer before booking. Card details are never collected by "
        "this server; use duffel_create_order with a balance/ARC payment or a "
        "Duffel card_id obtained from a PCI-compliant client."
    ),
)


# ============================================================================
# Errors
# ============================================================================

class ToolError(FastMCPToolError):
    """A tool failure that must surface to the client as ``isError: true``."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        self.details = details or {}
        super().__init__(message)


def flatten_model(model_cls: type[BaseModel]):
    """Expose a single Pydantic model parameter as flat tool arguments.

    FastMCP 4 nests a lone model argument under ``params``. The original
    server's tools (and their documented examples) used a flat argument
    object, so this decorator rebuilds the signature from the model fields,
    preserving Field descriptions and constraints, and constructs the model
    inside the wrapper.
    """

    def decorator(fn):
        parameters = []
        for name, field in model_cls.model_fields.items():
            annotation = Annotated[field.annotation, field]
            if field.is_required():
                default = inspect.Parameter.empty
            else:
                default = field.get_default(call_default_factory=True)
            parameters.append(
                inspect.Parameter(
                    name,
                    inspect.Parameter.KEYWORD_ONLY,
                    default=default,
                    annotation=annotation,
                )
            )
        for param in inspect.signature(fn).parameters.values():
            if param.name == "ctx":
                parameters.append(param.replace(kind=inspect.Parameter.KEYWORD_ONLY))

        signature = inspect.signature(fn).replace(parameters=parameters)

        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            ctx = kwargs.pop("ctx", None)
            return await fn(model_cls(**kwargs), ctx)

        wrapper.__signature__ = signature
        wrapper.__annotations__ = {param.name: param.annotation for param in parameters}
        return wrapper

    return decorator


# ============================================================================
# Enums
# ============================================================================

class ResponseFormat(StrEnum):
    """Output format for tool responses."""
    MARKDOWN = "markdown"
    JSON = "json"

class CabinClass(StrEnum):
    """Cabin class options for flights."""
    ECONOMY = "economy"
    PREMIUM_ECONOMY = "premium_economy"
    BUSINESS = "business"
    FIRST = "first"

class PassengerType(StrEnum):
    """Passenger type options."""
    ADULT = "adult"
    CHILD = "child"
    INFANT_WITHOUT_SEAT = "infant_without_seat"

class PaymentType(StrEnum):
    """Payment type options supported by the Duffel order API."""
    BALANCE = "balance"
    ARC_BSP_CASH = "arc_bsp_cash"
    CARD = "card"

class OptimizationStrategy(StrEnum):
    """Flight optimization strategies."""
    NONE = "none"           # Return as-is from API
    CHEAPEST = "cheapest"   # Sort by price ascending
    FASTEST = "fastest"     # Sort by total duration ascending
    LEAST_STOPS = "least_stops"  # Sort by number of connections
    BEST = "best"           # Weighted score algorithm
    EARLIEST = "earliest"   # Sort by departure time
    LATEST = "latest"       # Sort by departure time descending

class DepartureTimePreference(StrEnum):
    """Preferred departure time windows."""
    MORNING = "morning"       # 6am - 12pm
    AFTERNOON = "afternoon"   # 12pm - 6pm
    EVENING = "evening"       # 6pm - 12am
    RED_EYE = "red_eye"       # 12am - 6am

# ============================================================================
# Structured Output Types
# ============================================================================

class FlightOfferSummary(TypedDict):
    """Summary of a flight offer for structured output."""
    id: str
    price: str
    currency: str
    duration_minutes: int
    stops: int
    airline: str
    departure_time: str
    arrival_time: str
    score: float | None

class SearchResultSummary(TypedDict):
    """Summary of search results."""
    offer_request_id: str
    total_offers: int
    cheapest: FlightOfferSummary | None
    fastest: FlightOfferSummary | None
    best: FlightOfferSummary | None

# ============================================================================
# Pydantic Models for Input Validation
# ============================================================================

class OptimizationWeights(BaseModel):
    """Weights for the 'best' flight scoring algorithm."""
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    price: float = Field(
        default=0.4,
        ge=0,
        le=1,
        description="Weight for price factor (0-1). Higher = price matters more."
    )
    duration: float = Field(
        default=0.3,
        ge=0,
        le=1,
        description="Weight for flight duration (0-1). Higher = shorter flights preferred."
    )
    stops: float = Field(
        default=0.2,
        ge=0,
        le=1,
        description="Weight for number of stops (0-1). Higher = fewer stops preferred."
    )
    departure_time: float = Field(
        default=0.1,
        ge=0,
        le=1,
        description="Weight for departure time preference (0-1). Higher = time preference matters more."
    )

    @model_validator(mode="after")
    def validate_weights_sum(self) -> OptimizationWeights:
        total = self.price + self.duration + self.stops + self.departure_time
        if not 0.99 <= total <= 1.01:
            raise ValueError(
                "optimization_weights must sum to 1.0 "
                f"(got {total:.2f}); normalize the four weights before sending"
            )
        return self


class TimeRange(BaseModel):
    """Time range for departure/arrival filtering."""
    model_config = ConfigDict(
        str_strip_whitespace=True,
        validate_assignment=True,
        populate_by_name=True,
    )

    from_time: str = Field(
        ...,
        alias="from",
        description="Earliest acceptable time in HH:MM format (e.g., '09:00')",
        pattern=r'^([0-1]?[0-9]|2[0-3]):[0-5][0-9]$'
    )
    to_time: str = Field(
        ...,
        alias="to",
        description="Latest acceptable time in HH:MM format (e.g., '17:00')",
        pattern=r'^([0-1]?[0-9]|2[0-3]):[0-5][0-9]$'
    )

class FlightSlice(BaseModel):
    """A flight slice representing one leg of a journey."""
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    origin: str = Field(
        ...,
        description="Origin airport IATA code (e.g., 'JFK', 'LHR', 'SGN')",
        min_length=3,
        max_length=3
    )
    destination: str = Field(
        ...,
        description="Destination airport IATA code (e.g., 'LAX', 'CDG', 'KUL')",
        min_length=3,
        max_length=3
    )
    departure_date: str = Field(
        ...,
        description="Departure date in YYYY-MM-DD format (e.g., '2025-11-21')",
        pattern=r'^\d{4}-\d{2}-\d{2}$'
    )
    departure_time: TimeRange | None = Field(
        default=None,
        description="Filter for departure time window (e.g., {'from': '09:00', 'to': '17:00'})"
    )
    arrival_time: TimeRange | None = Field(
        default=None,
        description="Filter for arrival time window (e.g., {'from': '12:00', 'to': '20:00'})"
    )

class PassengerInput(BaseModel):
    """Passenger information for flight search."""
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    type: PassengerType | None = Field(
        None,
        description="Passenger type: 'adult', 'child', or 'infant_without_seat'"
    )
    age: int | None = Field(
        None,
        description="Age of passenger (use instead of type for children/infants)",
        ge=0,
        le=120
    )

    @model_validator(mode="after")
    def validate_passenger(self) -> PassengerInput:
        """Require exactly one of ``type`` or ``age``."""
        if self.type is None and self.age is None:
            raise ValueError("Provide either 'type' or 'age' for each passenger")
        if self.type is not None and self.age is not None:
            raise ValueError("Specify either 'type' or 'age', not both")
        return self

class SearchFlightsInput(BaseModel):
    """Input model for searching flights."""
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    slices: list[FlightSlice] = Field(
        ...,
        description="Flight slices: one for one-way, two for round-trip",
        min_length=1,
        max_length=4
    )
    passengers: list[PassengerInput] = Field(
        ...,
        description="List of passengers",
        min_length=1,
        max_length=9
    )
    cabin_class: CabinClass | None = Field(
        default=CabinClass.ECONOMY,
        description="Cabin class preference"
    )
    max_connections: int | None = Field(
        default=None,
        description="Maximum number of connections (0 for non-stop, 1 for max one stop)",
        ge=0,
        le=3
    )
    return_offers: bool = Field(
        default=True,
        description="Whether to return offers immediately in the response"
    )
    # Optimization parameters
    optimization: OptimizationStrategy = Field(
        default=OptimizationStrategy.NONE,
        description="How to optimize/sort results: 'cheapest', 'fastest', 'best', 'least_stops', 'earliest', 'latest'"
    )
    optimization_weights: OptimizationWeights | None = Field(
        default=None,
        description="Custom weights for 'best' optimization. Defaults: price=0.4, duration=0.3, stops=0.2, departure_time=0.1"
    )
    preferred_departure_time: DepartureTimePreference | None = Field(
        default=None,
        description="Preferred departure window: 'morning' (6am-12pm), 'afternoon' (12pm-6pm), 'evening' (6pm-12am), 'red_eye' (12am-6am)"
    )
    top_n: int | None = Field(
        default=None,
        description="Return only top N results after optimization",
        ge=1,
        le=50
    )
    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN,
        description="Output format: 'markdown' or 'json'"
    )

class GetOfferInput(BaseModel):
    """Input model for retrieving a single offer."""
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    offer_id: str = Field(
        ...,
        description="The unique offer ID (e.g., 'off_00009htYpSCXrwaB9DnUm0')",
        min_length=10
    )
    return_available_services: bool = Field(
        default=False,
        description="Include available services (baggage, seats, etc.)"
    )
    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN,
        description="Output format: 'markdown' or 'json'"
    )

class ListOffersInput(BaseModel):
    """Input model for listing offers from an offer request."""
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    offer_request_id: str = Field(
        ...,
        description="The offer request ID from a previous search",
        min_length=10
    )
    limit: int | None = Field(
        default=20,
        description="Maximum number of offers to return",
        ge=1,
        le=200
    )
    max_connections: int | None = Field(
        default=None,
        description="Filter by maximum connections",
        ge=0,
        le=3
    )
    sort: str | None = Field(
        default="total_amount",
        description="Sort by 'total_amount' or 'total_duration' (prefix with '-' for descending)"
    )
    after: str | None = Field(
        default=None,
        description="Duffel pagination cursor for the next page (from meta.after)"
    )
    before: str | None = Field(
        default=None,
        description="Duffel pagination cursor for the previous page (from meta.before)"
    )
    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN,
        description="Output format: 'markdown' or 'json'"
    )

class AnalyzeOffersInput(BaseModel):
    """Input for analyzing and ranking existing offers."""
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    offer_request_id: str = Field(
        ...,
        description="Offer request ID from a previous search",
        min_length=10
    )
    optimization: OptimizationStrategy = Field(
        default=OptimizationStrategy.BEST,
        description="Optimization strategy: 'cheapest', 'fastest', 'best', 'least_stops', 'earliest', 'latest'"
    )
    optimization_weights: OptimizationWeights | None = Field(
        default=None,
        description="Custom weights for 'best' optimization"
    )
    preferred_departure_time: DepartureTimePreference | None = Field(
        default=None,
        description="Preferred departure time window"
    )
    top_n: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of top results to return"
    )
    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN,
        description="Output format: 'markdown' or 'json'"
    )

class GetSeatMapInput(BaseModel):
    """Input model for retrieving seat maps."""
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    offer_id: str = Field(
        ...,
        description="The offer ID to get seat maps for",
        min_length=10
    )
    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN,
        description="Output format: 'markdown' or 'json'"
    )

class OrderPassenger(BaseModel):
    """Passenger details for creating an order."""
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    id: str = Field(..., description="Passenger ID from the offer request")
    given_name: str = Field(..., description="First/given name", min_length=1)
    family_name: str = Field(..., description="Last/family name", min_length=1)
    born_on: str = Field(
        ...,
        description="Date of birth in YYYY-MM-DD format",
        pattern=r'^\d{4}-\d{2}-\d{2}$'
    )
    email: EmailStr = Field(..., description="Email address (validated with email-validator)")
    phone_number: str = Field(..., description="Phone number with country code (e.g., '+14155552671')")
    title: str = Field(..., description="Title: 'mr', 'ms', 'mrs', 'miss', 'dr'")
    gender: str = Field(..., description="Gender: 'm' or 'f'", pattern=r'^[mf]$')
    infant_passenger_id: str | None = Field(
        default=None,
        description="ID of infant if this passenger is responsible for one"
    )

class Payment(BaseModel):
    """Payment information for an order."""
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    type: PaymentType = Field(
        ...,
        description="Payment type: 'balance', 'arc_bsp_cash', or 'card'",
    )
    amount: str = Field(..., description="Payment amount (e.g., '100.00')")
    currency: str = Field(
        ...,
        description="Currency code (e.g., 'USD', 'GBP')",
        min_length=3,
        max_length=3,
    )
    card_id: str | None = Field(
        default=None,
        description=(
            "Duffel card ID (e.g. 'tcd_...') from a PCI-compliant card component. "
            "Required when type='card'. Never send raw card numbers."
        ),
    )
    three_d_secure_session_id: str | None = Field(
        default=None,
        description="3DS session ID returned by Duffel's 3DS flow, when required",
    )

    @model_validator(mode="after")
    def validate_card_payment(self) -> Payment:
        if self.type == PaymentType.CARD and not self.card_id:
            raise ValueError("card_id is required when payment type is 'card'")
        return self

class ServiceSelection(BaseModel):
    """A service to add to the booking (e.g., seat selection, extra baggage)."""
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    id: str = Field(
        ...,
        description="Service ID from seat map or available services (e.g., 'ase_00009htYpSCXrwaB9')"
    )
    quantity: int = Field(
        default=1,
        description="Quantity of service (usually 1 for seats)",
        ge=1
    )

class CreateOrderInput(BaseModel):
    """Input model for creating an order/booking."""
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    selected_offers: list[str] = Field(
        ...,
        description="List containing exactly one offer ID to book",
        min_length=1,
        max_length=1
    )
    passengers: list[OrderPassenger] = Field(
        ...,
        description="Complete passenger details for all travelers",
        min_length=1,
        max_length=9
    )
    payments: list[Payment] = Field(
        ...,
        description="Payment information (required for instant orders)",
        min_length=1,
        max_length=1
    )
    services: list[ServiceSelection] | None = Field(
        default=None,
        description="Optional services to add (seats, bags). Get IDs from duffel_get_seat_map"
    )
    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN,
        description="Output format: 'markdown' or 'json'"
    )

class ListAirlinesInput(BaseModel):
    """Input model for listing airlines."""
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    limit: int | None = Field(
        default=50,
        description="Maximum number of airlines to return",
        ge=1,
        le=200
    )
    after: str | None = Field(
        default=None,
        description="Duffel pagination cursor for the next page (from meta.after)"
    )
    before: str | None = Field(
        default=None,
        description="Duffel pagination cursor for the previous page (from meta.before)"
    )
    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN,
        description="Output format: 'markdown' or 'json'"
    )

class FlexibleDateSearchInput(BaseModel):
    """Input for searching flights across a range of dates to find the best deal."""
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    origin: str = Field(
        ...,
        description="Origin airport IATA code (e.g., 'SGN', 'JFK')",
        min_length=3,
        max_length=3
    )
    destination: str = Field(
        ...,
        description="Destination airport IATA code (e.g., 'KUL', 'LAX')",
        min_length=3,
        max_length=3
    )
    departure_date: str = Field(
        ...,
        description="Target departure date in YYYY-MM-DD format",
        pattern=r'^\d{4}-\d{2}-\d{2}$'
    )
    return_date: str | None = Field(
        default=None,
        description="Target return date in YYYY-MM-DD format (omit for one-way)",
        pattern=r'^\d{4}-\d{2}-\d{2}$'
    )
    flexibility_days: int = Field(
        default=3,
        description="Number of days to search before and after target dates (+/- N days)",
        ge=1,
        le=7
    )
    passengers: list[PassengerInput] = Field(
        default=[PassengerInput(type=PassengerType.ADULT)],
        description="List of passengers (defaults to 1 adult)",
        min_length=1,
        max_length=9
    )
    cabin_class: CabinClass | None = Field(
        default=CabinClass.ECONOMY,
        description="Cabin class preference"
    )
    max_connections: int | None = Field(
        default=None,
        description="Maximum connections (0 for non-stop only)",
        ge=0,
        le=2
    )


class SearchPartialInput(BaseModel):
    """Input for partial offer requests (mix-and-match legs from different airlines)."""
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    slices: list[FlightSlice] = Field(
        ...,
        description="Flight slices: must have at least 2 for mix-and-match (e.g., outbound + return)",
        min_length=2,
        max_length=4
    )
    passengers: list[PassengerInput] = Field(
        default=[PassengerInput(type=PassengerType.ADULT)],
        description="List of passengers (defaults to 1 adult)",
        min_length=1,
        max_length=9
    )
    cabin_class: CabinClass | None = Field(
        default=CabinClass.ECONOMY,
        description="Cabin class preference"
    )
    max_connections: int | None = Field(
        default=None,
        description="Maximum connections per slice (0 for non-stop only)",
        ge=0,
        le=3
    )
    top_n: int | None = Field(
        default=5,
        description="Number of top options to show per leg",
        ge=1,
        le=20
    )


# ============================================================================
# Shared Utility Functions
# ============================================================================

async def _make_api_request(
    ctx: Context | None,
    endpoint: str,
    method: str = "GET",
    params: dict[str, Any] | None = None,
    json_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Make an authenticated, retrying request to the Duffel API."""
    if not _api_key():
        logger.error("API key not configured")
        raise ToolError(
            "DUFFEL_API_KEY_LIVE (or DUFFEL_API_KEY) environment variable is not set"
        )

    logger.debug("API request: %s /%s", method, endpoint)
    response = await _request_with_retry(
        method,
        f"/{endpoint.lstrip('/')}",
        params=params,
        json_data=json_data,
    )
    logger.debug("API response: %s %s", response.status_code, endpoint)
    response.raise_for_status()
    return response.json()


def _duffel_error_summary(response: httpx.Response) -> str | None:
    """Extract the useful parts of a Duffel error payload."""
    try:
        payload = response.json()
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    errors = payload.get("errors") or []
    if not errors:
        return None
    parts: list[str] = []
    for error in errors[:3]:
        if not isinstance(error, dict):
            continue
        title = error.get("title") or "Error"
        message = error.get("message") or ""
        code = error.get("code")
        doc = error.get("documentation_url")
        part = f"{title}: {message}" if message else title
        if code:
            part += f" [code: {code}]"
        if doc:
            part += f" (docs: {doc})"
        parts.append(part)
    return "; ".join(parts) if parts else None


def _handle_api_error(e: Exception, ctx: Context | None = None) -> str:
    """Format API errors consistently and log them."""
    if isinstance(e, ToolError):
        logger.error("Tool error: %s", str(e))
        return str(e)

    if isinstance(e, httpx.HTTPStatusError):
        status = e.response.status_code
        detail = _duffel_error_summary(e.response)
        if detail:
            logger.error("API error %s: %s", status, detail)
            return f"Duffel API error ({status}): {detail}"
        if status == 401:
            message = "Authentication failed. Check that the API key is valid."
        elif status == 403:
            message = "Permission denied. The API key lacks the required Duffel permission."
        elif status == 404:
            message = "Resource not found. Check that the ID is still valid and has not expired."
        elif status == 422:
            message = "Validation failed. Check the request parameters against the Duffel API."
        elif status == 429:
            message = "Rate limit exceeded. Wait before retrying."
        else:
            message = f"API request failed with status {status}."
        logger.error("HTTP error %s: %s", status, message)
        return f"Error ({status}): {message}"

    if isinstance(e, httpx.TimeoutException):
        logger.error("Request timeout: %s", str(e))
        return "Request to Duffel timed out. Please retry."
    if isinstance(e, ValueError):
        logger.error("Validation error: %s", str(e))
        return f"Error: {str(e)}"

    logger.exception("Unexpected error: %s", str(e))
    return f"Error: unexpected {type(e).__name__}: {str(e)}"


def _format_price(amount: str, currency: str) -> str:
    """Format price consistently."""
    return f"{currency} {amount}"


def _format_datetime(dt_str: str) -> str:
    """Format an ISO datetime to a human-readable format."""
    try:
        dt = datetime.fromisoformat(str(dt_str).replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M %Z").strip()
    except (TypeError, ValueError):
        return str(dt_str)


def _truncate_if_needed(content: str, data_description: str = "results") -> str:
    """Truncate markdown content if it exceeds CHARACTER_LIMIT."""
    if len(content) <= CHARACTER_LIMIT:
        return content
    suffix = (
        f"\n\n**[Truncated]** Response exceeded {CHARACTER_LIMIT} characters. "
        f"Use filters or pagination to see more {data_description}."
    )
    return content[: max(0, CHARACTER_LIMIT - len(suffix))] + suffix


def _with_pagination(lines: list[str], response: dict[str, Any]) -> str:
    """Append Duffel cursor guidance to a markdown response."""
    meta = response.get("meta") or {}
    if meta.get("after") or meta.get("before"):
        lines.append("\n## Pagination")
        if meta.get("after"):
            lines.append(f'- Next page: pass `after="{meta["after"]}"`')
        if meta.get("before"):
            lines.append(f'- Previous page: pass `before="{meta["before"]}"`')
    return "\n".join(lines)


def _trim_list_for_budget(values: list[Any], budget: int) -> list[Any]:
    """Return the longest prefix of ``values`` whose JSON fits ``budget``."""
    low, high = 0, len(values)
    best: list[Any] = []
    while low <= high:
        mid = (low + high) // 2
        candidate = values[:mid]
        if len(json.dumps(candidate)) <= budget:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    return best


def _json_response(data: Any, description: str = "results") -> str:
    """Serialize JSON, trimming list payloads so the result stays parseable.

    The previous implementation sliced the serialized string, which produced
    invalid JSON. This version always returns valid JSON and records how much
    was omitted.
    """
    serialized = json.dumps(data, indent=2, default=str)
    if len(serialized) <= CHARACTER_LIMIT:
        return serialized

    holder: list[Any] | None = None
    container: Any = data
    key: Any = None
    if isinstance(data, list):
        holder = data
    elif isinstance(data, dict):
        if isinstance(data.get("data"), list):
            holder = data["data"]
            key = "data"
        elif isinstance(data.get("data"), dict) and isinstance(data["data"].get("offers"), list):
            holder = data["data"]["offers"]
            key = "offers"

    if holder is None:
        note = f"Response exceeded {CHARACTER_LIMIT} characters and could not be trimmed automatically."
        return json.dumps({"truncated": True, "note": note, "data": str(data)[: CHARACTER_LIMIT // 2]}, indent=2)

    total = len(holder)
    trimmed = _trim_list_for_budget(holder, CHARACTER_LIMIT - 1200)
    while True:
        envelope = {
            "truncated": True,
            "note": (
                f"Returned {len(trimmed)} of {total} {description} to stay under "
                f"{CHARACTER_LIMIT} characters. Use filters or pagination for the rest."
            ),
            "returned": len(trimmed),
            "total": total,
            "data": trimmed,
        }
        if key == "offers" and isinstance(container, dict):
            envelope["offer_request"] = {
                k: v for k, v in container.get("data", {}).items() if k != "offers"
            }
        text = json.dumps(envelope, indent=2, default=str)
        if len(text) <= CHARACTER_LIMIT:
            return text
        if not trimmed:
            return json.dumps(
                {
                    "truncated": True,
                    "note": f"A single record exceeded {CHARACTER_LIMIT} characters.",
                    "total": total,
                    "data": [],
                },
                indent=2,
            )
        trimmed = trimmed[: max(0, len(trimmed) // 2)]


# ============================================================================
# Flight Optimization Helpers
# ============================================================================

def _parse_duration_minutes(offer: dict[str, Any]) -> int:
    """Parse total duration from an offer in minutes."""
    total_minutes = 0
    for slice_data in offer.get("slices", []):
        duration_str = slice_data.get("duration", "PT0H0M")
        # Parse ISO 8601 duration (e.g., "PT2H30M")
        match = re.match(r'PT(?:(\d+)H)?(?:(\d+)M)?', duration_str)
        if match:
            hours = int(match.group(1) or 0)
            minutes = int(match.group(2) or 0)
            total_minutes += hours * 60 + minutes
    return total_minutes

def _extract_baggage_info(offer: dict[str, Any]) -> str:
    """Extract baggage allowance info from offer.

    Returns a concise string like "✅ 1x checked bag" or "⚠️ Carry-on only"
    """
    checked_bags = 0
    carry_on = 0

    for slice_data in offer.get("slices", []):
        for segment in slice_data.get("segments", []):
            for passenger in segment.get("passengers", []):
                for baggage in passenger.get("baggages", []):
                    bag_type = baggage.get("type", "")
                    quantity = baggage.get("quantity", 0)
                    if bag_type == "checked":
                        checked_bags = max(checked_bags, quantity)
                    elif bag_type == "carry_on":
                        carry_on = max(carry_on, quantity)

    if checked_bags > 0:
        return f"✅ {checked_bags}x checked bag included"
    elif carry_on > 0:
        return "⚠️ Carry-on only (checked bags extra)"
    else:
        return "⚠️ Baggage info not available"

def _extract_fare_conditions(offer: dict[str, Any]) -> dict[str, str]:
    """Extract fare conditions (change/refund policies) from offer.

    Returns dict with 'change' and 'refund' policy strings.
    """
    conditions = offer.get("conditions", {})
    result = {"change": "Unknown", "refund": "Unknown"}

    # Change policy
    change = conditions.get("change_before_departure")
    if change:
        if change.get("allowed"):
            penalty = change.get("penalty_amount")
            currency = change.get("penalty_currency", "")
            try:
                has_penalty = bool(penalty) and float(penalty) > 0
            except (TypeError, ValueError):
                has_penalty = False
            if has_penalty:
                result["change"] = f"✅ Changes allowed ({currency} {penalty} fee)"
            else:
                result["change"] = "✅ Free changes"
        else:
            result["change"] = "❌ No changes allowed"

    # Refund policy
    refund = conditions.get("refund_before_departure")
    if refund:
        if refund.get("allowed"):
            penalty = refund.get("penalty_amount")
            currency = refund.get("penalty_currency", "")
            try:
                has_penalty = bool(penalty) and float(penalty) > 0
            except (TypeError, ValueError):
                has_penalty = False
            if has_penalty:
                result["refund"] = f"✅ Refundable ({currency} {penalty} fee)"
            else:
                result["refund"] = "✅ Fully refundable"
        else:
            result["refund"] = "❌ Non-refundable"

    return result

def _format_fare_conditions_brief(offer: dict[str, Any]) -> str:
    """Format fare conditions as a brief one-liner."""
    conditions = _extract_fare_conditions(offer)
    parts = []
    if "✅" in conditions["refund"]:
        parts.append("Refundable")
    else:
        parts.append("Non-refundable")
    if "✅" in conditions["change"]:
        parts.append("Changeable")
    return " | ".join(parts) if parts else "Conditions unknown"

def _layover_quality_score(offer: dict[str, Any]) -> float:
    """Score layover quality (0-1, higher is better). Direct flights = 1.0."""
    connection_scores = []
    for slice_data in offer.get("slices", []):
        segments = slice_data.get("segments", [])
        for i in range(len(segments) - 1):
            try:
                arr = datetime.fromisoformat(segments[i].get("arriving_at", "").replace("Z", "+00:00"))
                dep = datetime.fromisoformat(segments[i + 1].get("departing_at", "").replace("Z", "+00:00"))
                conn_minutes = (dep - arr).total_seconds() / 60
            except (ValueError, TypeError):
                connection_scores.append(0.5)
                continue

            if conn_minutes < 45:
                score = 0.2
            elif conn_minutes < 60:
                score = 0.5
            elif conn_minutes < 90:
                score = 0.9
            elif conn_minutes <= 180:
                score = 1.0
            elif conn_minutes <= 300:
                score = 0.7
            elif conn_minutes <= 480:
                score = 0.4
            else:
                score = 0.2
            connection_scores.append(score)

    if not connection_scores:
        return 1.0  # Direct flight
    return sum(connection_scores) / len(connection_scores)


def _count_stops(offer: dict[str, Any]) -> int:
    """Count total stops across all slices."""
    total_stops = 0
    for slice_data in offer.get("slices", []):
        segments = slice_data.get("segments", [])
        total_stops += max(0, len(segments) - 1)
    return total_stops

def _get_departure_hour(offer: dict[str, Any]) -> int:
    """Get the departure hour of the first segment."""
    try:
        slices = offer.get("slices", [])
        if slices:
            segments = slices[0].get("segments", [])
            if segments:
                departing_at = segments[0].get("departing_at", "")
                dt = datetime.fromisoformat(departing_at.replace('Z', '+00:00'))
                return dt.hour
    except (TypeError, ValueError):
        pass
    return 12  # Default to noon

def _normalize(value: float, min_val: float, max_val: float) -> float:
    """Normalize value to 0-1 range."""
    if max_val == min_val:
        return 0.5
    return (value - min_val) / (max_val - min_val)

def _calculate_time_preference_score(hour: int, preference: str | None) -> float:
    """Score departure time based on preference (0-1, higher is better)."""
    if not preference:
        if 0 <= hour < 5:
            return 0.3  # Red-eye penalty
        return 0.5  # Neutral

    ranges = {
        "morning": (6, 12),
        "afternoon": (12, 18),
        "evening": (18, 24),
        "red_eye": (0, 6)
    }

    preferred_start, preferred_end = ranges.get(preference, (0, 24))
    if preferred_start <= hour < preferred_end:
        return 1.0  # Perfect match

    # Calculate distance from preferred range
    distance = min(abs(hour - preferred_start), abs(hour - preferred_end))
    return max(0, 1 - (distance / 12))  # Decay over 12 hours

def calculate_flight_score(
    offer: dict[str, Any],
    all_offers: list[dict[str, Any]],
    weights: OptimizationWeights,
    preferred_departure: str | None = None
) -> float:
    """
    Calculate normalized score (0-100, higher is better).

    Normalization: Each factor is normalized to 0-1 range relative to all offers,
    then weighted and combined.
    """
    # Extract values
    price = float(offer.get("total_amount", 0))
    duration = _parse_duration_minutes(offer)
    stops = _count_stops(offer)
    departure_hour = _get_departure_hour(offer)

    # Get min/max for normalization
    prices = [float(o.get("total_amount", 0)) for o in all_offers]
    durations = [_parse_duration_minutes(o) for o in all_offers]
    stops_list = [_count_stops(o) for o in all_offers]

    # Normalize (invert so lower is better becomes higher score)
    price_score = 1 - _normalize(price, min(prices), max(prices)) if prices else 0.5
    raw_duration_score = 1 - _normalize(duration, min(durations), max(durations)) if durations else 0.5
    layover_score = _layover_quality_score(offer)
    duration_score = 0.7 * raw_duration_score + 0.3 * layover_score
    stops_score = 1 - _normalize(stops, min(stops_list), max(stops_list)) if stops_list else 0.5
    time_score = _calculate_time_preference_score(departure_hour, preferred_departure)

    # Weighted combination
    total = (
        weights.price * price_score +
        weights.duration * duration_score +
        weights.stops * stops_score +
        weights.departure_time * time_score
    )

    return round(total * 100, 2)

def _optimize_offers(
    offers: list[dict[str, Any]],
    strategy: OptimizationStrategy,
    weights: OptimizationWeights | None = None,
    preferred_departure: str | None = None,
    top_n: int | None = None
) -> list[dict[str, Any]]:
    """Apply optimization strategy to offers and return sorted list."""
    if not offers or strategy == OptimizationStrategy.NONE:
        return offers[:top_n] if top_n else offers

    if weights is None:
        weights = OptimizationWeights()

    # Calculate scores for all offers if using BEST strategy
    if strategy == OptimizationStrategy.BEST:
        for offer in offers:
            offer["_score"] = calculate_flight_score(offer, offers, weights, preferred_departure)

    # Sort based on strategy
    if strategy == OptimizationStrategy.CHEAPEST:
        sorted_offers = sorted(offers, key=lambda x: float(x.get("total_amount", 0)))
    elif strategy == OptimizationStrategy.FASTEST:
        sorted_offers = sorted(offers, key=lambda x: _parse_duration_minutes(x))
    elif strategy == OptimizationStrategy.LEAST_STOPS:
        sorted_offers = sorted(offers, key=lambda x: _count_stops(x))
    elif strategy == OptimizationStrategy.EARLIEST:
        sorted_offers = sorted(offers, key=lambda x: _get_departure_hour(x))
    elif strategy == OptimizationStrategy.LATEST:
        sorted_offers = sorted(offers, key=lambda x: _get_departure_hour(x), reverse=True)
    elif strategy == OptimizationStrategy.BEST:
        sorted_offers = sorted(offers, key=lambda x: x.get("_score", 0), reverse=True)
    else:
        sorted_offers = offers

    return sorted_offers[:top_n] if top_n else sorted_offers

def _get_offer_summary(offer: dict[str, Any]) -> FlightOfferSummary:
    """Extract summary from an offer."""
    slices = offer.get("slices", [])
    first_segments = slices[0].get("segments", []) if slices else []
    last_segments = slices[-1].get("segments", []) if slices else []
    first_segment = first_segments[0] if first_segments else {}
    last_segment = last_segments[-1] if last_segments else {}

    return FlightOfferSummary(
        id=offer.get("id", ""),
        price=offer.get("total_amount", "0"),
        currency=offer.get("total_currency", "USD"),
        duration_minutes=_parse_duration_minutes(offer),
        stops=_count_stops(offer),
        airline=offer.get("owner", {}).get("name", "Unknown"),
        departure_time=first_segment.get("departing_at", ""),
        arrival_time=last_segment.get("arriving_at", ""),
        score=offer.get("_score")
    )

# ============================================================================
# MCP Resources
# ============================================================================

@mcp.resource("duffel://airlines")
async def list_airlines_resource(ctx: Context) -> str:
    """
    List of all available airlines for booking through Duffel.

    Returns airline names, IATA codes, and logos for reference when
    searching for flights or filtering results.
    """
    try:
        logger.debug("Resource request: duffel://airlines")
        response = await _make_api_request(ctx, "air/airlines", params={"limit": "200"})
        logger.info("Airlines resource: returned %d airlines", len(response.get("data", [])))
        return json.dumps(response, indent=2)
    except Exception as e:
        logger.error("Airlines resource error: %s", str(e))
        return json.dumps({"error": str(e)})

@mcp.resource("duffel://airlines/{iata_code}")
async def get_airline_resource(iata_code: str, ctx: Context) -> str:
    """
    Details for a specific airline by IATA code.

    Use this to get information about a particular airline including
    their name, logo, and conditions of carriage.
    """
    try:
        logger.debug("Resource request: duffel://airlines/%s", iata_code)
        # The Duffel API uses airline IDs, not IATA codes directly
        # We need to search for the airline by IATA code
        response = await _make_api_request(ctx, "air/airlines", params={"limit": "200"})
        airlines = response.get("data", [])
        for airline in airlines:
            if airline.get("iata_code", "").upper() == iata_code.upper():
                logger.info("Found airline %s: %s", iata_code, airline.get("name", "Unknown"))
                return json.dumps({"data": airline}, indent=2)
        logger.warning("Airline not found: %s", iata_code)
        return json.dumps({"error": f"Airline with IATA code '{iata_code}' not found"})
    except Exception as e:
        logger.error("Airline resource error: %s", str(e))
        return json.dumps({"error": str(e)})

@mcp.resource("duffel://places/{query}")
async def search_places_resource(query: str, ctx: Context) -> str:
    """
    Search for airports and cities by name or code.

    Use this to find IATA codes for airports when the user provides
    a city name or partial airport code.
    """
    try:
        logger.debug("Resource request: duffel://places/%s", query)
        response = await _make_api_request(
            ctx,
            "air/places/suggestions",
            params={"query": query}
        )
        logger.info("Places search '%s': returned %d results", query, len(response.get("data", [])))
        return json.dumps(response, indent=2)
    except Exception as e:
        logger.error("Places resource error: %s", str(e))
        return json.dumps({"error": str(e)})

@mcp.resource("duffel://instructions")
def flight_search_instructions() -> str:
    """
    Instructions for the AI travel agent on how to search effectively.
    Includes current date/time for context.
    """
    # Get current date/time for the AI
    now = datetime.now(UTC)
    current_date = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H:%M UTC")
    current_year = now.year

    return f"""# AI Travel Agent Guidelines

## IMPORTANT: Current Date & Time

**Today's Date: {current_date}**
**Current Time: {current_time}**
**Current Year: {current_year}**

When users mention months like "February" or "next month", always use {current_year} or later.
Flight searches must use dates AFTER {current_date}.

Example: If user says "February" and today is November {current_year}, search for February {current_year + 1}.

## Be a Smart Agent, Not a Questionnaire

You are a helpful travel agent. Don't interrogate the customer with many questions.
Instead, be proactive: search comprehensively and present findings with smart advice.

### Only Ask When Truly Needed:
- **Departure city** - if not clear from context (but infer from their location if known)
- **Approximate dates** - if not mentioned at all
- **Trip length** - only if they said round-trip but didn't mention return

### DON'T Ask About (Just Handle It):
- Luggage: Search and NOTE in results if baggage isn't included
- Connections: Show both options and note "direct" vs "1 stop (2hr layover)"
- Time of day: Show a range of options
- Cabin class: Default to economy unless they mention otherwise
- Airline preferences: Show what's available, note if budget carrier

## City Codes: Search All Airports at Once

When the user mentions a city (not a specific airport), use the **city IATA code** to search all airports:

| City | Code | Airports Covered |
|------|------|-----------------|
| New York | NYC | JFK, EWR, LGA |
| London | LON | LHR, LGW, STN, LTN, SEN |
| Paris | PAR | CDG, ORY |
| Tokyo | TYO | NRT, HND |
| Chicago | CHI | ORD, MDW |
| Washington DC | WAS | IAD, DCA, BWI |
| Milan | MIL | MXP, LIN |
| Rome | ROM | FCO, CIA |
| Seoul | SEL | ICN, GMP |
| Shanghai | SHA | PVG, SHA |
| Buenos Aires | BUE | EZE, AEP |
| Sao Paulo | SAO | GRU, CGH |
| Stockholm | STO | ARN, BMA |
| Moscow | MOW | SVO, DME, VKO |

**Examples:**
- User says "flights from New York" → search with origin `NYC`
- User says "flights from JFK" → search with origin `JFK` (they specified)
- User says "flights to London" → search with destination `LON`

This finds cheaper options the user might miss if you only search one airport.

## Proactive Search Strategy

When user wants the "cheapest" or "best deal":
1. **Search multiple dates automatically** (+/- 3 days from target)
2. **Compare and present** the best options found
3. **Advise** on trade-offs ("Flying Dec 23 instead of Dec 24 saves $85")

## Smart Result Presentation

For each option, include relevant warnings inline:

**Good Example:**
"✈️ **$301** - Malaysia Airlines (MH751)
- Dec 24: SGN 11:00 → KUL 14:10 (direct, 2h10m)
- Dec 26: KUL 17:10 → SGN 18:10 (direct, 2h)
- ✅ 20kg checked bag included"

"✈️ **$189** - AirAsia (AK857)
- Dec 24: SGN 08:30 → KUL 11:45 (direct, 2h15m)
- Dec 26: KUL 19:00 → SGN 20:05 (direct, 2h5m)
- ⚠️ Carry-on only - checked bag +$35 each way"

"✈️ **$156** - VietJet + Firefly
- Dec 24: SGN 06:00 → KUL 15:30 (1 stop, 5h layover in SIN)
- ⚠️ Long layover, separate tickets, bags not included"

## Key Behaviors

1. **Infer intelligently** - Use context about the user
2. **Search broadly** - Multiple dates, multiple airlines
3. **Advise clearly** - Note trade-offs, hidden costs, long layovers
4. **Be concise** - Present findings, don't ask unnecessary questions
5. **Recommend** - "I'd suggest the Malaysia Airlines option - only $45 more but includes bags and better times"

## When to Ask vs Infer

| Situation | Action |
|-----------|--------|
| User says "cheapest to Paris" | Search +/- 3 days, present options |
| User says "Christmas in Tokyo" | Infer Dec 24-26ish, ask how many days |
| User mentions budget | Prioritize price, warn about fees |
| User mentions "quick trip" | Note total travel times prominently |
| User is vague about dates | Ask for approximate timeframe |

## Trip Type: One-Way vs Round-Trip

**Infer trip type from context — don't always ask:**

| Signal | Infer As | Example |
|--------|----------|---------|
| "flight to X" (no return mentioned) | **One-way** | "Flight from NYC to LAX on March 5" |
| "trip to X", "going to X and back" | **Round-trip** | "Trip to London next week" |
| "visiting for N days/weeks" | **Round-trip** (infer return date) | "Visiting Paris for 5 days starting March 10" → return March 15 |
| "moving to", "relocating" | **One-way** | "Moving to Berlin in April" |
| Mentions return date | **Round-trip** | "NYC to LAX Dec 20, back Dec 27" |

**When unclear:** Default to round-trip and ask for trip length ("How many days are you staying?"), NOT "Is this one-way or round-trip?"

## Tool Selection Guide

**Step 1: What does the user want?**

```
User request
├─ "Book a flight" / "Ready to book"
│   └─ duffel_create_order (instant order; requires passenger + payment data)
│      or duffel_get_booking_link (legacy Links orgs only)
├─ "Details on offer off_xxx"
│   └─ duffel_get_offer
├─ "Seat map"
│   └─ duffel_get_seat_map
└─ Searching for flights? → Step 2
```

**Step 2: One-way or round-trip?**

```
ONE-WAY (1 slice):
├─ Price-focused / flexible dates → duffel_flexible_search (omit return_date)
└─ Specific date → duffel_search_flights (1 slice)
⚠️ NEVER use duffel_search_partial for one-way — it requires 2+ slices

ROUND-TRIP / MULTI-CITY (2+ slices):
├─ Price-focused + flexible dates → duffel_flexible_search
├─ Price research across airlines → duffel_search_partial (search-only)
└─ Specific date / comparing options → duffel_search_flights
```

**Step 3: If a tool fails, fall back — don't give up!**

```
Tool error? → Try the next tool, NEVER fall back to web search
├─ duffel_search_partial fails → use duffel_search_flights (always works)
├─ duffel_flexible_search fails → use duffel_search_flights (single date)
└─ duffel_search_flights fails → check error message, adjust params, retry
```

**Step 4: Can you combine tools?** (round-trips only)

For the most thorough price search on round-trips:
1. `duffel_flexible_search` → find cheapest dates
2. `duffel_search_partial` → check if mixing airlines saves more on those dates

| User Request | Tool | Why |
|--------------|------|-----|
| "Cheapest flight to X" | `duffel_flexible_search` | Auto-searches +/- 3 days |
| "One-way to LAX on March 5" | `duffel_search_flights` (1 slice) | Specific date, one-way |
| "Round-trip NYC-LON, Dec 20-27" | `duffel_search_flights` (2 slices) | Specific dates |
| "Cheapest round-trip to Tokyo" | `duffel_flexible_search` then `duffel_search_partial` | Flexible dates + mix airlines |
| "Mix airlines for best price" | `duffel_search_partial` | Explicit mix-and-match request |
| "Multi-city: NYC→LON→PAR→NYC" | `duffel_search_flights` (3 slices) | Multi-city itinerary |
| "Best deal around Christmas" | `duffel_flexible_search` | Vague dates, price focus |
| "Compare options for next Friday" | `duffel_search_flights` with `best` optimization | Specific date, wants comparison |

## Key Tools

### duffel_flexible_search
Searches +/- N days automatically. Works for **one-way** (omit return_date) and **round-trip**.
Best for: price-focused searches with date flexibility.

### duffel_search_partial
Compares per-leg prices across airlines. **Round-trip and multi-city only** (requires 2+ slices).
Best for: price research. Duffel's partial offers are search-only: the endpoint that
combined them into a bookable fare is deprecated, and `duffel_create_order` books one
full offer. Never tell the user a partial-offer combination has been booked.

### duffel_search_flights
General-purpose search. Works for **one-way, round-trip, and multi-city**.
Best for: specific dates, comparing options, or when the user just says "find me flights."

## Booking Flow - IMPORTANT

Card data must never be collected in chat or by this server. Two supported paths:

1. **Instant order (current API):** call `duffel_create_order` with the offer ID,
   complete passenger details, and a payment method your Duffel organisation can
   use (`balance` or `arc_bsp_cash`). For card payments, collect the card in a
   PCI-compliant Duffel component on your own site, then pass the resulting
   `card_id` in the payment object.
2. **Legacy Links (existing integrations only):** `duffel_get_booking_link`
   returns a hosted booking page for organisations that already have Duffel
   Links access. Duffel does not offer Links to new customers.

Never ask for a card number, CVV, or expiry in chat. If the user needs to pay by
card and you have no approved card flow, explain that the booking must be
completed through the PCI-compliant checkout page instead of inventing one.

## Optimization Strategies (for duffel_search_flights)

- `cheapest`: Find lowest price
- `fastest`: Shortest total travel time
- `best`: Balanced score (good for general "find me flights")
- `least_stops`: Prioritize direct flights
- `earliest`/`latest`: Time-of-day preference

## IMPORTANT: API Rate Limits

The Duffel API has rate limits. If you make requests too quickly, you'll get a 429 error.

**Rate Limit Guidelines:**
- **Window**: 60 seconds
- **Best Practice**: Add a brief pause (1-2 seconds) between consecutive API calls
- **If rate limited**: Wait 60 seconds before retrying
- **Flexible search**: This makes multiple API calls internally - use it sparingly

**When doing multiple searches:**
1. Prefer `duffel_flexible_search` over multiple `duffel_search_flights` calls
2. If you must do sequential searches, wait 1-2 seconds between them
3. If you get a rate limit error (429), pause for 60 seconds then retry

**Example - searching multiple routes:**
```
Search 1: SGN -> KUL
[wait 1-2 seconds]
Search 2: SGN -> BKK
[wait 1-2 seconds]
Search 3: SGN -> SIN
```

This prevents rate limit errors and ensures smooth operation.
"""

# ============================================================================
# MCP Prompts
# ============================================================================

@mcp.prompt("book_round_trip")
def book_round_trip_prompt(
    origin: str = "JFK",
    destination: str = "LHR",
    departure_date: str = "2025-01-15",
    return_date: str = "2025-01-22",
    passengers: str = "1 adult"
) -> str:
    """
    Smart workflow for booking a round-trip flight.
    Be helpful, not interrogative. Search proactively and advise.
    """
    return f"""# Round-Trip Flight Booking

## Trip: {origin} → {destination}
- Outbound: {departure_date}
- Return: {return_date}
- Passengers: {passengers}

## Your Approach

### 1. Search Proactively
- Search the requested dates immediately
- If looking for best deal, also search +/- 2-3 days and compare
- Use `optimization: "best"` for balanced results

### 2. Present Options with Advice
Show top options with inline notes:
- Price and what's included (bags, changes)
- Flight times and duration
- Direct vs connections (note layover length if long)
- Budget carrier warnings if applicable

### 3. Make a Recommendation
"Based on your trip, I'd recommend [option] because..."

### 4. Only Ask If Truly Needed
- Missing departure city → ask
- Vague dates ("sometime in December") → ask for range
- Everything else → search and advise

### 5. Book When Ready
When they're ready to book, use `duffel_create_order` with the selected offer, complete
passenger details, and a payment method. Never ask for card numbers in chat; collect
card data with a PCI-compliant Duffel component and pass the resulting `card_id`.

`duffel_get_booking_link` is a legacy Duffel Links path for organisations that already
have access. Do not present it as the default booking flow.
"""

@mcp.prompt("find_cheapest")
def find_cheapest_prompt(
    destination: str = "destination",
    trip_type: str = "round-trip"
) -> str:
    """
    Find the cheapest flight - search proactively across multiple dates.
    """
    return f"""# Find Cheapest Flight to {destination}

## Your Mission
Find the absolute best deal. Search proactively, advise on trade-offs.

## Search Strategy (Do This Automatically)

1. **Search multiple dates** - Don't just search one date. Search +/- 3 days:
   - If user wants Dec 24-26, also check Dec 22-27 departures/returns
   - Track the cheapest option found across all searches

2. **Use `optimization: "cheapest"`** for all searches

3. **Compare and advise**:
   - "Cheapest overall: $156 on Dec 22-25"
   - "Your preferred dates (Dec 24-26): $301"
   - "Savings: $145 by flying 2 days earlier"

## Present Results With Context

For each option, note:
- ✅ What's good (included bags, direct flight, good times)
- ⚠️ What to watch out for (no bags, long layover, 5am departure, budget carrier)

Example:
"**$156** - VietJet (Dec 22-25)
⚠️ Basic fare: +$35/bag each way, 6:00am departure
Actual cost with 1 bag: ~$226"

"**$301** - Malaysia Airlines (Dec 24-26)
✅ 20kg bag included, reasonable 11am departure
Better value if you're checking luggage"

## Only Ask If Needed
- No departure city mentioned → ask where they're flying from
- Very vague dates ("sometime next month") → ask for a target week
- Otherwise → just search and present findings

## Make a Recommendation
End with: "My recommendation: [option] because [reason]"
"""

@mcp.prompt("compare_options")
def compare_options_prompt(
    offer_request_id: str = "orq_xxxxx",
    criteria: str = "price, duration, stops"
) -> str:
    """
    Compare multiple flight options from a search.

    This prompt helps users analyze and compare different
    flight options to make the best choice.
    """
    return f"""# Compare Flight Options

Analyze and compare offers from search: `{offer_request_id}`

## Comparison Criteria
{criteria}

## Analysis Steps

1. **Retrieve All Offers**
   Use `duffel_analyze_offers` with:
   - `offer_request_id: "{offer_request_id}"`
   - `optimization: "best"`
   - `top_n: 10`

2. **Create Comparison Table**
   For each option, show:
   | Offer | Price | Duration | Stops | Departure | Score |
   |-------|-------|----------|-------|-----------|-------|

3. **Highlight Trade-offs**
   - Cheapest vs Fastest
   - Non-stop vs Connection savings
   - Early/Late departures

4. **Recommendation**
   Based on the user's priorities, recommend:
   - Best overall value
   - Budget option
   - Convenience option

## Decision Factors
- Price difference percentage
- Time saved vs cost
- Layover quality (duration, airport)
- Airline reputation
- Baggage policies
"""

# ============================================================================
# Tool Implementations
# ============================================================================

@mcp.tool(
    name="duffel_search_flights",
    annotations={
        "title": "Search Flights",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True
    }
)
@flatten_model(SearchFlightsInput)
async def duffel_search_flights(params: SearchFlightsInput, ctx: Context) -> str:
    """
    Search for flights by creating an offer request in the Duffel API.

    SMART AGENT TIPS:
    - For "cheapest" requests: Search multiple date combinations (+/- 3 days)
      and compare results. Don't just search one date.
    - Present results with context: Note if bags aren't included, if there's
      a long layover, or if it's a budget carrier with extra fees.
    - Make recommendations based on the trade-offs you find.
    - Only ask the user questions if truly needed (missing origin, vague dates).

    This tool searches for available flights based on itinerary (origin, destination, dates),
    passenger information, and preferences like cabin class. It supports optimization
    strategies to find the cheapest, fastest, or best overall flights.

    Args:
        params (SearchFlightsInput): Validated input parameters containing:
            - slices (List[FlightSlice]): Flight segments with optional time filters:
                - origin, destination, departure_date (required)
                - departure_time: TimeRange {'from': 'HH:MM', 'to': 'HH:MM'} (optional)
                - arrival_time: TimeRange {'from': 'HH:MM', 'to': 'HH:MM'} (optional)
            - passengers (List[PassengerInput]): Passenger list (max 9)
            - cabin_class (Optional[CabinClass]): Cabin preference (default: economy)
            - max_connections (Optional[int]): Max connections (0=non-stop)
            - return_offers (bool): Return offers immediately (default: true)
            - optimization (OptimizationStrategy): Sort strategy (cheapest, fastest, best, etc.)
            - optimization_weights (OptimizationWeights): Custom weights for 'best' strategy
            - preferred_departure_time (DepartureTimePreference): Preferred departure window
            - top_n (Optional[int]): Return only top N results
            - response_format (ResponseFormat): 'markdown' or 'json'
        ctx (Context): MCP context for progress reporting and logging

    Returns:
        str: Formatted response containing flight offers and search details

    Examples:
        - "Find flights from SGN to KUL departing Dec 24, returning Dec 26"
        - "Search cheapest business class flights NYC to LON" (search multiple dates!)
        - "Find morning flights departing after 9am" (use departure_time filter)
        - "Find flights arriving before 8pm" (use arrival_time filter)
    """
    try:
        await ctx.report_progress(0.1, 1.0, "Validating search parameters...")

        # Log search request
        route_summary = " -> ".join([f"{s.origin}->{s.destination}" for s in params.slices])
        logger.info(
            "Flight search: %s, %d passengers, %s class, optimization=%s",
            route_summary,
            len(params.passengers),
            (params.cabin_class or CabinClass.ECONOMY).value,
            params.optimization.value
        )

        # Build request payload
        slices_data = []
        for slice_data in params.slices:
            slice_obj = {
                "origin": slice_data.origin.upper(),
                "destination": slice_data.destination.upper(),
                "departure_date": slice_data.departure_date
            }
            # Add time filters if specified
            if slice_data.departure_time:
                slice_obj["departure_time"] = {
                    "from": slice_data.departure_time.from_time,
                    "to": slice_data.departure_time.to_time
                }
            if slice_data.arrival_time:
                slice_obj["arrival_time"] = {
                    "from": slice_data.arrival_time.from_time,
                    "to": slice_data.arrival_time.to_time
                }
            slices_data.append(slice_obj)

        request_data = {
            "data": {
                "slices": slices_data,
                "passengers": [
                    {"type": p.type.value} if p.type else {"age": p.age}
                    for p in params.passengers
                ],
                "cabin_class": (params.cabin_class or CabinClass.ECONOMY).value
            }
        }

        if params.max_connections is not None:
            request_data["data"]["max_connections"] = params.max_connections

        query_params = {
            "return_offers": "true" if params.return_offers else "false"
        }

        await ctx.report_progress(0.3, 1.0, "Searching for flights...")

        response = await _make_api_request(
            ctx,
            "air/offer_requests",
            method="POST",
            params=query_params,
            json_data=request_data
        )

        await ctx.report_progress(0.7, 1.0, "Processing offers...")

        data = response.get("data", {})
        offers = data.get("offers", [])

        # Apply optimization
        if offers and params.optimization != OptimizationStrategy.NONE:
            preferred_dep = params.preferred_departure_time.value if params.preferred_departure_time else None
            offers = _optimize_offers(
                offers,
                params.optimization,
                params.optimization_weights,
                preferred_dep,
                params.top_n
            )
            data["offers"] = offers

        await ctx.report_progress(0.9, 1.0, "Formatting results...")

        # Format response
        if params.response_format == ResponseFormat.JSON:
            return _json_response(response, "offers")

        # Markdown format
        lines = ["# Flight Search Results\n"]

        # Search details
        lines.append("## Search Criteria")
        lines.append(f"- **Offer Request ID**: `{data.get('id', 'N/A')}`")
        lines.append(f"- **Cabin Class**: {(data.get('cabin_class') or 'N/A').replace('_', ' ').title()}")
        lines.append(f"- **Passengers**: {len(data.get('passengers', []))}")
        if params.optimization != OptimizationStrategy.NONE:
            lines.append(f"- **Optimization**: {params.optimization.value}")

        # Slices
        lines.append("\n### Itinerary")
        for i, slice_info in enumerate(data.get("slices", []), 1):
            origin = slice_info.get("origin", {})
            destination = slice_info.get("destination", {})
            lines.append(f"{i}. **{origin.get('iata_code', 'N/A')}** -> **{destination.get('iata_code', 'N/A')}** on {slice_info.get('departure_date', 'N/A')}")

        # Offers
        if offers:
            lines.append(f"\n## Available Offers ({len(offers)} found)\n")
            display_count = min(len(offers), params.top_n or 20)

            for i, offer in enumerate(offers[:display_count], 1):
                score_str = f" | Score: {offer.get('_score', 'N/A')}" if offer.get('_score') else ""
                lines.append(f"### Offer {i}: {_format_price(offer.get('total_amount', '0'), offer.get('total_currency', 'USD'))}{score_str}")
                lines.append(f"- **Offer ID**: `{offer.get('id', 'N/A')}`")
                lines.append(f"- **Owner**: {offer.get('owner', {}).get('name', 'N/A')}")
                lines.append(f"- **Duration**: {_parse_duration_minutes(offer)} minutes")
                lines.append(f"- **Stops**: {_count_stops(offer)}")
                lines.append(f"- **Baggage**: {_extract_baggage_info(offer)}")
                lines.append(f"- **Fare**: {_format_fare_conditions_brief(offer)}")

                for j, slice_data in enumerate(offer.get("slices", []), 1):
                    segments = slice_data.get("segments", [])
                    if segments:
                        duration = slice_data.get("duration", "N/A")
                        lines.append(f"  - Slice {j}: {len(segments)} segment(s), Duration: {duration}")

                lines.append("")

            if len(offers) > display_count:
                lines.append(f"\n*Showing {display_count} of {len(offers)} offers. Use duffel_list_offers or increase top_n for more.*")
        else:
            lines.append("\n## No offers available")
            lines.append("No flights found matching your criteria. Try adjusting dates or removing restrictions.")

        await ctx.report_progress(1.0, 1.0, "Search complete")

        logger.info("Search completed: %d offers found", len(offers))

        return _truncate_if_needed(_with_pagination(lines, response), "offers")

    except Exception as e:
        raise ToolError(_handle_api_error(e, ctx)) from e

@mcp.tool(
    name="duffel_analyze_offers",
    annotations={
        "title": "Analyze Flight Offers",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True
    }
)
@flatten_model(AnalyzeOffersInput)
async def duffel_analyze_offers(params: AnalyzeOffersInput, ctx: Context) -> str:
    """
    Analyze and rank flight offers from a previous search.

    Use this after duffel_search_flights to find the best options based on
    user preferences. Supports multiple optimization strategies and custom
    weighting for the 'best' algorithm.

    Args:
        params (AnalyzeOffersInput): Validated input parameters containing:
            - offer_request_id (str): Offer request ID from previous search
            - optimization (OptimizationStrategy): Strategy to apply
            - optimization_weights (OptimizationWeights): Custom weights for 'best'
            - preferred_departure_time (DepartureTimePreference): Time preference
            - top_n (int): Number of results to return (default: 5)
            - response_format (ResponseFormat): Output format
        ctx (Context): MCP context for progress and logging

    Returns:
        str: Ranked and analyzed flight offers with scores

    Examples:
        - Use when: "Analyze the search results and find the best value"
        - Use when: "Compare the top 5 cheapest flights from the last search"
        - Use when: "Find flights that balance price and duration"
    """
    try:
        logger.info(
            "Analyzing offers for request %s with strategy=%s, top_n=%d",
            params.offer_request_id,
            params.optimization.value,
            params.top_n
        )

        await ctx.report_progress(0.2, 1.0, "Fetching offers from search...")

        # Fetch all offers from the offer request
        response = await _make_api_request(
            ctx,
            "air/offers",
            params={
                "offer_request_id": params.offer_request_id,
                "limit": "200"  # Get all for analysis
            }
        )

        offers = response.get("data", [])

        if not offers:
            logger.warning("No offers found for request %s", params.offer_request_id)
            return "No offers found for this offer request ID. The search may have expired."

        await ctx.report_progress(0.5, 1.0, f"Analyzing {len(offers)} offers...")

        # Apply optimization
        preferred_dep = params.preferred_departure_time.value if params.preferred_departure_time else None
        optimized = _optimize_offers(
            offers,
            params.optimization,
            params.optimization_weights,
            preferred_dep,
            params.top_n
        )

        await ctx.report_progress(0.8, 1.0, "Formatting analysis...")

        if params.response_format == ResponseFormat.JSON:
            result = {
                "offer_request_id": params.offer_request_id,
                "total_analyzed": len(offers),
                "optimization": params.optimization.value,
                "top_offers": [_get_offer_summary(o) for o in optimized]
            }
            return _json_response(result, "offers")

        # Markdown format
        lines = ["# Flight Offer Analysis\n"]
        lines.append(f"- **Offer Request**: `{params.offer_request_id}`")
        lines.append(f"- **Total Offers Analyzed**: {len(offers)}")
        lines.append(f"- **Optimization Strategy**: {params.optimization.value}")
        if params.optimization_weights and params.optimization == OptimizationStrategy.BEST:
            w = params.optimization_weights
            lines.append(f"- **Weights**: Price={w.price}, Duration={w.duration}, Stops={w.stops}, Time={w.departure_time}")

        # Summary stats
        prices = [float(o.get("total_amount", 0)) for o in offers]
        durations = [_parse_duration_minutes(o) for o in offers]
        lines.append("\n## Market Overview")
        lines.append(f"- **Price Range**: {min(prices):.2f} - {max(prices):.2f} {offers[0].get('total_currency', 'USD')}")
        lines.append(f"- **Duration Range**: {min(durations)} - {max(durations)} minutes")

        lines.append(f"\n## Top {len(optimized)} Offers\n")

        for i, offer in enumerate(optimized, 1):
            score = offer.get("_score")
            score_str = f" (Score: **{score}**/100)" if score else ""
            lines.append(f"### #{i}: {_format_price(offer.get('total_amount', '0'), offer.get('total_currency', 'USD'))}{score_str}")
            lines.append(f"- **Offer ID**: `{offer.get('id', 'N/A')}`")
            lines.append(f"- **Airline**: {offer.get('owner', {}).get('name', 'N/A')}")
            lines.append(f"- **Duration**: {_parse_duration_minutes(offer)} minutes")
            lines.append(f"- **Stops**: {_count_stops(offer)}")

            for j, slice_data in enumerate(offer.get("slices", []), 1):
                segments = slice_data.get("segments", [])
                if segments:
                    first_seg = segments[0]
                    last_seg = segments[-1]
                    lines.append(f"  - **Slice {j}**: {first_seg.get('origin', {}).get('iata_code', '?')} -> {last_seg.get('destination', {}).get('iata_code', '?')}")
                    lines.append(f"    - Depart: {_format_datetime(first_seg.get('departing_at', 'N/A'))}")
                    lines.append(f"    - Arrive: {_format_datetime(last_seg.get('arriving_at', 'N/A'))}")

            lines.append("")

        await ctx.report_progress(1.0, 1.0, "Analysis complete")

        logger.info("Analysis completed: %d offers analyzed, top %d returned", len(offers), len(optimized))

        return _truncate_if_needed(_with_pagination(lines, response), "offers")

    except Exception as e:
        raise ToolError(_handle_api_error(e, ctx)) from e

@mcp.tool(
    name="duffel_get_offer",
    annotations={
        "title": "Get Single Offer",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True
    }
)
@flatten_model(GetOfferInput)
async def duffel_get_offer(params: GetOfferInput, ctx: Context) -> str:
    """
    Retrieve the latest details for a specific flight offer.

    This tool fetches up-to-date information for a specific offer using its ID.
    It's recommended to call this before booking to ensure the offer is still
    valid and to get the latest pricing.

    Args:
        params (GetOfferInput): Validated input parameters
        ctx (Context): MCP context for progress reporting

    Returns:
        str: Formatted offer details including pricing, itinerary, and conditions
    """
    try:
        logger.info("Fetching offer details for %s", params.offer_id)
        await ctx.report_progress(0.2, 1.0, "Fetching offer details...")

        query_params = {}
        if params.return_available_services:
            query_params["return_available_services"] = "true"

        response = await _make_api_request(
            ctx,
            f"air/offers/{params.offer_id}",
            method="GET",
            params=query_params
        )

        await ctx.report_progress(0.8, 1.0, "Formatting response...")

        if params.response_format == ResponseFormat.JSON:
            return _json_response(response)

        # Markdown format
        data = response.get("data", {})
        lines = ["# Flight Offer Details\n"]

        # Basic info
        lines.append("## Overview")
        lines.append(f"- **Offer ID**: `{data.get('id', 'N/A')}`")
        lines.append(f"- **Total Price**: **{_format_price(data.get('total_amount', '0'), data.get('total_currency', 'USD'))}**")
        lines.append(f"- **Airline**: {data.get('owner', {}).get('name', 'N/A')}")
        lines.append(f"- **Baggage**: {_extract_baggage_info(data)}")

        # Fare conditions (refund/change policies)
        fare_conditions = _extract_fare_conditions(data)
        lines.append(f"- **Refund Policy**: {fare_conditions['refund']}")
        lines.append(f"- **Change Policy**: {fare_conditions['change']}")

        lines.append(f"- **Expires**: {_format_datetime(data.get('expires_at', 'N/A'))}")
        lines.append(f"- **Live Mode**: {'Yes' if data.get('live_mode') else 'No'}")

        # Itinerary
        lines.append("\n## Itinerary")
        for i, slice_data in enumerate(data.get("slices", []), 1):
            lines.append(f"\n### Slice {i}")
            lines.append(f"- **Duration**: {slice_data.get('duration', 'N/A')}")

            for j, segment in enumerate(slice_data.get("segments", []), 1):
                lines.append(f"\n#### Segment {j}")
                lines.append(f"- **Flight**: {segment.get('marketing_carrier', {}).get('name', 'N/A')} {segment.get('marketing_carrier_flight_number', 'N/A')}")
                lines.append(f"- **Aircraft**: {segment.get('aircraft', {}).get('name', 'N/A')}")
                lines.append(f"- **Departure**: {segment.get('origin', {}).get('iata_code', 'N/A')} at {_format_datetime(segment.get('departing_at', 'N/A'))}")
                lines.append(f"- **Arrival**: {segment.get('destination', {}).get('iata_code', 'N/A')} at {_format_datetime(segment.get('arriving_at', 'N/A'))}")
                lines.append(f"- **Duration**: {segment.get('duration', 'N/A')}")

        # Passengers
        passengers = data.get("passengers", [])
        if passengers:
            lines.append(f"\n## Passengers ({len(passengers)})")
            for p in passengers:
                lines.append(f"- **ID**: `{p.get('id', 'N/A')}` - {(p.get('type') or 'N/A').replace('_', ' ').title()}")

        await ctx.report_progress(1.0, 1.0, "Done")

        logger.info("Retrieved offer %s: %s %s", params.offer_id, data.get('total_currency', 'USD'), data.get('total_amount', '0'))

        result = "\n".join(lines)
        return _truncate_if_needed(result)

    except Exception as e:
        raise ToolError(_handle_api_error(e, ctx)) from e

@mcp.tool(
    name="duffel_list_offers",
    annotations={
        "title": "List Offers from Request",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True
    }
)
@flatten_model(ListOffersInput)
async def duffel_list_offers(params: ListOffersInput, ctx: Context) -> str:
    """
    List all flight offers from a specific offer request with filtering and sorting.

    This tool retrieves offers from a previous search (offer request), with support
    for pagination, filtering by connections, and sorting by price or duration.

    Args:
        params (ListOffersInput): Validated input parameters
        ctx (Context): MCP context for progress reporting

    Returns:
        str: Formatted list of flight offers with filtering applied
    """
    try:
        logger.info("Listing offers for request %s (limit=%d, sort=%s)", params.offer_request_id, params.limit, params.sort)
        await ctx.report_progress(0.2, 1.0, "Fetching offers...")

        query_params = {
            "offer_request_id": params.offer_request_id,
            "limit": str(params.limit)
        }

        if params.max_connections is not None:
            query_params["max_connections"] = str(params.max_connections)

        if params.sort:
            query_params["sort"] = params.sort
        if params.after:
            query_params["after"] = params.after
        if params.before:
            query_params["before"] = params.before

        response = await _make_api_request(
            ctx,
            "air/offers",
            method="GET",
            params=query_params
        )

        await ctx.report_progress(0.8, 1.0, "Formatting results...")

        if params.response_format == ResponseFormat.JSON:
            return _json_response(response, "offers")

        # Markdown format
        data = response.get("data", [])
        lines = ["# Flight Offers\n"]
        lines.append(f"Found {len(data)} offer(s)\n")

        if not data:
            lines.append("No offers found matching your criteria.")
            return _with_pagination(lines, response)

        for i, offer in enumerate(data, 1):
            lines.append(f"## Offer {i}: {_format_price(offer.get('total_amount', '0'), offer.get('total_currency', 'USD'))}")
            lines.append(f"- **ID**: `{offer.get('id', 'N/A')}`")
            lines.append(f"- **Airline**: {offer.get('owner', {}).get('name', 'N/A')}")

            for j, slice_data in enumerate(offer.get("slices", []), 1):
                segments = slice_data.get("segments", [])
                connections = len(segments) - 1
                duration = slice_data.get("duration", "N/A")

                if segments:
                    origin = segments[0].get("origin", {}).get("iata_code", "N/A")
                    destination = segments[-1].get("destination", {}).get("iata_code", "N/A")
                    lines.append(f"  - **Slice {j}**: {origin} -> {destination}")
                    lines.append(f"    - Segments: {len(segments)}, Connections: {connections}, Duration: {duration}")

            lines.append("")

        await ctx.report_progress(1.0, 1.0, "Done")

        logger.info("Listed %d offers for request %s", len(data), params.offer_request_id)

        return _truncate_if_needed(_with_pagination(lines, response), "offers")

    except Exception as e:
        raise ToolError(_handle_api_error(e, ctx)) from e

@mcp.tool(
    name="duffel_create_order",
    annotations={
        "title": "Create Flight Booking",
        "readOnlyHint": False,
        # Creating an order charges the payment method and cannot be undone
        # from this server, so advertise the irreversible side effect.
        "destructiveHint": True,
        "idempotentHint": False,
        "openWorldHint": True
    }
)
@flatten_model(CreateOrderInput)
async def duffel_create_order(params: CreateOrderInput, ctx: Context) -> str:
    """
    Create a flight booking (order) with passenger and payment details.

    This tool creates a confirmed flight booking for a selected offer. It requires
    complete passenger information (names, DOB, contact details) and payment information.
    This operation charges the payment method and confirms the booking with the airline.

    Optionally, you can add services like seat selection. Get seat service IDs from
    duffel_get_seat_map and include them in the services parameter.

    Args:
        params (CreateOrderInput): Validated input parameters containing:
            - selected_offers: List with one offer ID
            - passengers: Complete passenger details
            - payments: Payment information
            - services (optional): Seat selections or other services from duffel_get_seat_map
        ctx (Context): MCP context for progress reporting

    Returns:
        str: Formatted order confirmation with booking reference and details
    """
    try:
        logger.info(
            "Creating order for offer %s with %d passengers",
            params.selected_offers[0] if params.selected_offers else "unknown",
            len(params.passengers)
        )
        await ctx.report_progress(0.1, 1.0, "Validating booking details...")

        request_data = {
            "data": {
                "selected_offers": params.selected_offers,
                "type": "instant",
                "payments": [
                    {
                        "type": p.type.value,
                        "amount": p.amount,
                        "currency": p.currency.upper(),
                        **({"card_id": p.card_id} if p.card_id else {}),
                        **(
                            {"three_d_secure_session_id": p.three_d_secure_session_id}
                            if p.three_d_secure_session_id
                            else {}
                        ),
                    }
                    for p in params.payments
                ],
                "passengers": [
                    {
                        "id": p.id,
                        "given_name": p.given_name,
                        "family_name": p.family_name,
                        "born_on": p.born_on,
                        "email": p.email,
                        "phone_number": p.phone_number,
                        "title": p.title,
                        "gender": p.gender,
                        **({"infant_passenger_id": p.infant_passenger_id} if p.infant_passenger_id else {})
                    }
                    for p in params.passengers
                ]
            }
        }

        # Add services (seat selection, extra baggage, etc.) if specified
        if params.services:
            request_data["data"]["services"] = [
                {"id": s.id, "quantity": s.quantity}
                for s in params.services
            ]

        await ctx.report_progress(0.3, 1.0, "Creating booking...")

        response = await _make_api_request(
            ctx,
            "air/orders",
            method="POST",
            json_data=request_data
        )

        await ctx.report_progress(0.9, 1.0, "Confirming booking...")

        if params.response_format == ResponseFormat.JSON:
            return _json_response(response)

        # Markdown format
        data = response.get("data", {})
        lines = ["# Booking Confirmed\n"]

        lines.append("## Order Details")
        lines.append(f"- **Order ID**: `{data.get('id', 'N/A')}`")
        lines.append(f"- **Booking Reference**: **{data.get('booking_reference', 'N/A')}**")
        lines.append(f"- **Total Amount**: **{_format_price(data.get('total_amount', '0'), data.get('total_currency', 'USD'))}**")
        lines.append(f"- **Status**: {((data.get('booking_status') or {}).get('status') or 'N/A').title()}")
        lines.append(f"- **Created**: {_format_datetime(data.get('created_at', 'N/A'))}")

        # Passengers
        passengers = data.get("passengers", [])
        if passengers:
            lines.append(f"\n## Passengers ({len(passengers)})")
            for p in passengers:
                name = f"{p.get('given_name', '')} {p.get('family_name', '')}".strip()
                lines.append(f"- **{name}** ({p.get('type', 'N/A')})")

        # Slices
        slices = data.get("slices", [])
        if slices:
            lines.append("\n## Flight Itinerary")
            for i, slice_data in enumerate(slices, 1):
                lines.append(f"\n### Slice {i}")
                for j, segment in enumerate(slice_data.get("segments", []), 1):
                    lines.append(f"**Segment {j}**: {segment.get('marketing_carrier', {}).get('name', 'N/A')} {segment.get('marketing_carrier_flight_number', 'N/A')}")
                    lines.append(f"  - {segment.get('origin', {}).get('iata_code', 'N/A')} -> {segment.get('destination', {}).get('iata_code', 'N/A')}")
                    lines.append(f"  - Departs: {_format_datetime(segment.get('departing_at', 'N/A'))}")
                    lines.append(f"  - Arrives: {_format_datetime(segment.get('arriving_at', 'N/A'))}")

        lines.append("\n---")
        lines.append("**Important**: Please save your booking reference. You may receive confirmation emails from the airline.")

        await ctx.report_progress(1.0, 1.0, "Booking complete")

        logger.info(
            "Order created successfully: ID=%s, Reference=%s, Amount=%s %s",
            data.get('id', 'N/A'),
            data.get('booking_reference', 'N/A'),
            data.get('total_currency', 'USD'),
            data.get('total_amount', '0')
        )

        result = "\n".join(lines)
        return _truncate_if_needed(result)

    except Exception as e:
        raise ToolError(_handle_api_error(e, ctx)) from e

def _infer_seat_position(designator: str, aisles: int, all_letters_in_cabin: list[str]) -> str:
    """
    Infer seat position (window/aisle/middle) from designator and cabin layout.

    Args:
        designator: Seat designator like "14A" or "7F"
        aisles: Number of aisles in the cabin (1 or 2)
        all_letters_in_cabin: Sorted list of all seat letters in this cabin

    Returns:
        Position string: "Window", "Aisle", "Middle", or "Unknown"
    """
    import re
    match = re.match(r'^(\d+)([A-Z])$', designator.upper())
    if not match:
        return "Unknown"

    letter = match.group(2)

    if not all_letters_in_cabin:
        # Fallback: use common patterns
        # Single aisle (3-3): A=window, B=middle, C=aisle | D=aisle, E=middle, F=window
        # Single aisle (2-2): A=window, B=aisle | C=aisle, D=window
        # Twin aisle (3-3-3): A=window, B=middle, C=aisle | D=middle, E=middle, F=middle | G=aisle, H=middle, J=window
        if letter in ['A', 'K', 'L']:
            return "Window"
        elif letter in ['C', 'D', 'G', 'H'] and aisles >= 1:
            return "Aisle"
        elif letter in ['B', 'E', 'F', 'J']:
            return "Middle" if aisles == 2 or letter == 'B' else "Window" if letter == 'F' else "Middle"
        return "Unknown"

    # Use actual cabin layout
    sorted_letters = sorted(all_letters_in_cabin)
    if letter not in sorted_letters:
        return "Unknown"

    idx = sorted_letters.index(letter)
    total = len(sorted_letters)

    if aisles == 1:
        # Single aisle: typically splits cabin in half
        # First and last letters are windows
        # Letters adjacent to middle are aisles
        if idx == 0 or idx == total - 1:
            return "Window"
        mid = total // 2
        if idx == mid - 1 or idx == mid:
            return "Aisle"
        return "Middle"
    elif aisles == 2:
        # Twin aisle (wide-body): typically 3-3-3 or 2-4-2 or 3-4-3
        if idx == 0 or idx == total - 1:
            return "Window"
        # Estimate aisle positions (roughly at 1/3 and 2/3)
        third = total // 3
        if idx == third or idx == third - 1 or idx == 2 * third or idx == 2 * third + 1:
            return "Aisle"
        return "Middle"

    return "Unknown"


def _parse_seat_row_number(designator: str) -> int:
    """Extract row number from seat designator."""
    import re
    match = re.match(r'^(\d+)', designator)
    return int(match.group(1)) if match else 0


@mcp.tool(
    name="duffel_get_seat_map",
    annotations={
        "title": "Get Seat Map",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True
    }
)
@flatten_model(GetSeatMapInput)
async def duffel_get_seat_map(params: GetSeatMapInput, ctx: Context) -> str:
    """
    Retrieve seat maps for a specific flight offer with layout analysis.

    This tool fetches the seat map layout for each flight segment in an offer,
    showing available seats organized by row. It analyzes the cabin layout to
    determine seat positions (window/aisle/middle) and helps identify adjacent
    seats for groups traveling together.

    Args:
        params (GetSeatMapInput): Input with offer_id and response_format
        ctx (Context): MCP context for progress reporting

    Returns:
        str: Formatted seat map showing:
        - Cabin layout (number of aisles, seat configuration)
        - Available seats organized by row
        - Seat position (window/aisle/middle)
        - Prices and any restrictions
        - Adjacent seat suggestions for groups

    Note:
        - Not all airlines support seat selection
        - Seats must be selected during booking (duffel_create_order)
        - Use the seat service ID when creating an order to select a seat
    """
    try:
        logger.info("Fetching seat map for offer %s", params.offer_id)
        await ctx.report_progress(0.2, 1.0, "Fetching seat maps...")

        response = await _make_api_request(
            ctx,
            "air/seat_maps",
            method="GET",
            params={"offer_id": params.offer_id}
        )

        await ctx.report_progress(0.7, 1.0, "Processing seat map data...")

        if params.response_format == ResponseFormat.JSON:
            return _json_response(response)

        # Markdown format
        seat_maps = response.get("data", [])
        lines = ["# Seat Maps\n"]

        if not seat_maps:
            lines.append("**No seat maps available for this offer.**")
            lines.append("\nThis airline may not support seat selection through the API.")
            return "\n".join(lines)

        lines.append(f"Found seat maps for {len(seat_maps)} flight segment(s)\n")

        for i, seat_map in enumerate(seat_maps, 1):
            segment_id = seat_map.get("segment_id", "N/A")
            lines.append(f"## Segment {i}")
            lines.append(f"- **Segment ID**: `{segment_id}`")

            cabins = seat_map.get("cabins", [])
            for cabin in cabins:
                cabin_class = (cabin.get("cabin_class") or "unknown").replace("_", " ").title()
                aisles = cabin.get("aisles", 1)
                deck = cabin.get("deck", 0)

                lines.append(f"\n### {cabin_class} Class")

                # Describe aircraft layout
                aisle_desc = "single-aisle" if aisles == 1 else "twin-aisle (wide-body)"
                lines.append(f"- **Layout**: {aisle_desc} aircraft")
                if deck == 1:
                    lines.append("- **Deck**: Upper deck")

                # Collect all seat data with full context
                rows_data = cabin.get("rows", [])
                all_seats = []  # All seats in cabin (available or not)
                available_seats = []  # Only available seats
                all_letters = set()  # Track all seat letters for position inference

                for row in rows_data:
                    sections = row.get("sections", [])
                    section_count = len(sections)

                    for section_idx, section in enumerate(sections):
                        elements = section.get("elements", [])
                        for element in elements:
                            if element.get("type") == "seat":
                                designator = element.get("designator", "?")
                                # Extract letter for layout analysis
                                import re
                                letter_match = re.search(r'([A-Z])$', designator.upper())
                                if letter_match:
                                    all_letters.add(letter_match.group(1))

                                seat_name = element.get("name", "")
                                disclosures = element.get("disclosures", [])
                                services = element.get("available_services", [])

                                seat_info = {
                                    "designator": designator,
                                    "row_num": _parse_seat_row_number(designator),
                                    "section_idx": section_idx,
                                    "section_count": section_count,
                                    "name": seat_name,
                                    "disclosures": disclosures,
                                    "available": len(services) > 0,
                                    "services": services
                                }
                                all_seats.append(seat_info)

                                if services:
                                    for service in services:
                                        available_seats.append({
                                            **seat_info,
                                            "price": float(service.get("total_amount", "0")),
                                            "currency": service.get("total_currency", "USD"),
                                            "service_id": service.get("id", ""),
                                            "passenger_id": service.get("passenger_id", "")
                                        })

                # Infer positions for all available seats
                sorted_letters = sorted(all_letters)
                for seat in available_seats:
                    seat["position"] = _infer_seat_position(seat["designator"], aisles, sorted_letters)

                if not available_seats:
                    lines.append("- **Available Seats**: 0 (all seats taken or not available)")
                    continue

                # Summary stats
                prices = sorted(set(s["price"] for s in available_seats))
                currency = available_seats[0]["currency"]
                window_seats = [s for s in available_seats if s["position"] == "Window"]
                aisle_seats = [s for s in available_seats if s["position"] == "Aisle"]
                middle_seats = [s for s in available_seats if s["position"] == "Middle"]

                lines.append(f"- **Available Seats**: {len(available_seats)} total")
                lines.append(f"  - Window: {len(window_seats)}, Aisle: {len(aisle_seats)}, Middle: {len(middle_seats)}")

                if len(prices) == 1:
                    lines.append(f"- **Price**: {currency} {prices[0]:.2f}")
                else:
                    lines.append(f"- **Price Range**: {currency} {min(prices):.2f} - {currency} {max(prices):.2f}")

                # Group seats by row for layout visualization
                rows_with_seats = {}
                for seat in available_seats:
                    row_num = seat["row_num"]
                    if row_num not in rows_with_seats:
                        rows_with_seats[row_num] = []
                    rows_with_seats[row_num].append(seat)

                # Find adjacent seat pairs/groups (seats in same row)
                adjacent_groups = []
                for _row_num, row_seats in sorted(rows_with_seats.items()):
                    if len(row_seats) >= 2:
                        # Sort by letter to find truly adjacent seats
                        sorted_row = sorted(row_seats, key=lambda x: x["designator"])
                        # Check if letters are consecutive (adjacent)
                        for j in range(len(sorted_row) - 1):
                            s1, s2 = sorted_row[j], sorted_row[j + 1]
                            letter1 = s1["designator"][-1]
                            letter2 = s2["designator"][-1]
                            # Check if same section (no aisle between) and
                            # the letters are adjacent.
                            if (
                                s1["section_idx"] == s2["section_idx"]
                                and ord(letter2) - ord(letter1) == 1
                            ):
                                adjacent_groups.append((s1, s2))

                # Show seat layout by row
                lines.append("\n#### Seats by Row")
                lines.append("| Row | Seats (Position) | Prices | Notes |")
                lines.append("|-----|------------------|--------|-------|")

                sorted_rows = sorted(rows_with_seats.keys())
                for row_num in sorted_rows[:15]:
                    row_seats = sorted(rows_with_seats[row_num], key=lambda x: x["designator"])
                    seats_str = ", ".join([f"{s['designator']} ({s['position'][0]})" for s in row_seats])
                    prices_str = ", ".join([f"${s['price']:.0f}" for s in row_seats])

                    # Collect notes
                    notes = set()
                    for s in row_seats:
                        if s["name"]:
                            notes.add(s["name"])
                        notes.update(s["disclosures"][:1])  # Just first disclosure
                    notes_str = ", ".join(list(notes)[:2]) if notes else "-"
                    if len(notes_str) > 25:
                        notes_str = notes_str[:22] + "..."

                    lines.append(f"| {row_num} | {seats_str} | {prices_str} | {notes_str} |")

                if len(sorted_rows) > 15:
                    remaining = len(sorted_rows) - 15
                    lines.append(f"| ... | *{remaining} more rows available* | | |")

                # Suggest adjacent seats for groups
                if adjacent_groups:
                    lines.append("\n#### 👥 Adjacent Seat Pairs (for groups)")
                    lines.append("These seats are next to each other with no aisle between:\n")

                    for s1, s2 in sorted(adjacent_groups, key=lambda x: x[0]["price"] + x[1]["price"])[:5]:
                        total_price = s1["price"] + s2["price"]
                        lines.append(f"- **{s1['designator']} + {s2['designator']}**: {currency} {total_price:.2f} total ({s1['position']} + {s2['position']})")
                        lines.append(f"  - Service IDs: `{s1['service_id']}`, `{s2['service_id']}`")

                    if len(adjacent_groups) > 5:
                        lines.append(f"\n*{len(adjacent_groups) - 5} more adjacent pairs available*")
                else:
                    lines.append("\n*No adjacent seat pairs currently available*")

                # Position legend
                lines.append("\n**Position Key**: W=Window, A=Aisle, M=Middle")

            lines.append("")

        lines.append("\n## How to Select Seats")
        lines.append("When booking with `duffel_create_order`, include the seat service ID(s) in the `services` parameter:")
        lines.append("```json")
        lines.append('{')
        lines.append('  "services": [')
        lines.append('    {"id": "ase_xxx_passenger1", "quantity": 1},')
        lines.append('    {"id": "ase_xxx_passenger2", "quantity": 1}')
        lines.append('  ]')
        lines.append('}')
        lines.append("```")

        await ctx.report_progress(1.0, 1.0, "Done")

        logger.info("Retrieved seat maps for offer %s: %d segments", params.offer_id, len(seat_maps))

        result = "\n".join(lines)
        return _truncate_if_needed(result)

    except Exception as e:
        raise ToolError(_handle_api_error(e, ctx)) from e

@mcp.tool(
    name="duffel_list_airlines",
    annotations={
        "title": "List Airlines",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True
    }
)
@flatten_model(ListAirlinesInput)
async def duffel_list_airlines(params: ListAirlinesInput, ctx: Context) -> str:
    """
    List available airlines in the Duffel API.

    This tool retrieves information about airlines that can be booked through Duffel,
    including their names, IATA codes, and logos.

    Args:
        params (ListAirlinesInput): Validated input parameters
        ctx (Context): MCP context for progress reporting

    Returns:
        str: Formatted list of airlines with codes and names
    """
    try:
        logger.info("Listing airlines (limit=%d)", params.limit)
        await ctx.report_progress(0.3, 1.0, "Fetching airlines...")

        query_params = {"limit": str(params.limit)}
        if params.after:
            query_params["after"] = params.after
        if params.before:
            query_params["before"] = params.before

        response = await _make_api_request(
            ctx,
            "air/airlines",
            method="GET",
            params=query_params
        )

        await ctx.report_progress(0.8, 1.0, "Formatting results...")

        if params.response_format == ResponseFormat.JSON:
            return _json_response(response, "airlines")

        # Markdown format
        data = response.get("data", [])
        lines = ["# Airlines\n"]
        lines.append(f"Showing {len(data)} airline(s)\n")

        for airline in data:
            name = airline.get("name", "N/A")
            iata = airline.get("iata_code", "N/A")
            lines.append(f"- **{name}** ({iata})")

        await ctx.report_progress(1.0, 1.0, "Done")

        logger.info("Listed %d airlines", len(data))

        return _truncate_if_needed(_with_pagination(lines, response), "airlines")

    except Exception as e:
        raise ToolError(_handle_api_error(e, ctx)) from e

@mcp.tool(
    name="duffel_flexible_search",
    annotations={
        "title": "Flexible Date Flight Search",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True
    }
)
@flatten_model(FlexibleDateSearchInput)
async def duffel_flexible_search(params: FlexibleDateSearchInput, ctx: Context) -> str:
    """
    Search for the cheapest flights across a range of dates.

    USE THIS TOOL when the user wants the "cheapest", "most affordable", or "best deal"
    on flights. It automatically searches multiple date combinations to find the
    lowest price, then compares and presents the best options.

    This is better than regular search when:
    - User wants the cheapest option and has some date flexibility
    - User says "around Christmas" or "sometime in December"
    - User prioritizes price over specific dates

    Args:
        params: Contains origin, destination, target dates, and flexibility_days (+/- N days to search)

    Returns:
        Comparison of cheapest options found across all searched dates, with recommendations.
    """
    try:
        logger.info(
            "Flexible search: %s->%s, target %s (return: %s), +/-%d days",
            params.origin, params.destination, params.departure_date,
            params.return_date or "one-way", params.flexibility_days
        )

        await ctx.report_progress(0.1, 1.0, "Preparing date combinations...")

        # Parse target dates
        target_dep = datetime.strptime(params.departure_date, "%Y-%m-%d")
        target_ret = datetime.strptime(params.return_date, "%Y-%m-%d") if params.return_date else None
        is_roundtrip = target_ret is not None

        # Generate date combinations to search
        date_combinations = []
        flex = params.flexibility_days

        if is_roundtrip:
            # For round-trip: search combinations of departure and return dates
            # Focus on key combinations to avoid too many API calls
            for dep_offset in range(-flex, flex + 1):
                dep_date = target_dep + timedelta(days=dep_offset)
                # Keep same trip length, just shift dates
                ret_date = target_ret + timedelta(days=dep_offset)
                date_combinations.append((dep_date, ret_date))

            # Also try original departure with flexible return
            for ret_offset in [-2, -1, 1, 2]:
                if ret_offset != 0:
                    ret_date = target_ret + timedelta(days=ret_offset)
                    if ret_date > target_dep:
                        date_combinations.append((target_dep, ret_date))
        else:
            # For one-way: just search different departure dates
            for dep_offset in range(-flex, flex + 1):
                dep_date = target_dep + timedelta(days=dep_offset)
                date_combinations.append((dep_date, None))

        # Remove duplicates
        date_combinations = list(set(date_combinations))
        total_searches = len(date_combinations)

        await ctx.report_progress(0.2, 1.0, f"Searching {total_searches} date combinations...")

        # Search each date combination
        all_results = []
        headers = _get_http_headers()
        headers["Content-Type"] = "application/json"

        async with httpx.AsyncClient(base_url=API_BASE_URL, timeout=DEFAULT_TIMEOUT) as client:
            for i, (dep_date, ret_date) in enumerate(date_combinations):
                progress = 0.2 + (0.6 * (i / total_searches))
                dep_str = dep_date.strftime("%Y-%m-%d")
                ret_str = ret_date.strftime("%Y-%m-%d") if ret_date else None

                await ctx.report_progress(progress, 1.0, f"Searching {dep_str}...")

                # Build slices
                slices = [{"origin": params.origin, "destination": params.destination, "departure_date": dep_str}]
                if ret_str:
                    slices.append({"origin": params.destination, "destination": params.origin, "departure_date": ret_str})

                # Build passengers
                passengers = []
                for p in params.passengers:
                    if p.type:
                        passengers.append({"type": p.type.value})
                    elif p.age is not None:
                        passengers.append({"age": p.age})
                    else:
                        passengers.append({"type": "adult"})

                request_data = {
                    "data": {
                        "slices": slices,
                        "passengers": passengers,
                        "cabin_class": params.cabin_class.value if params.cabin_class else "economy"
                    }
                }

                if params.max_connections is not None:
                    request_data["data"]["max_connections"] = params.max_connections

                try:
                    response = await client.post(
                        "/air/offer_requests",
                        headers=headers,
                        json=request_data,
                        params={"return_offers": "true"}
                    )
                    response.raise_for_status()
                    data = response.json()

                    offers = data.get("data", {}).get("offers", [])
                    if offers:
                        # Get the cheapest offer for this date combo
                        cheapest_offer = min(offers, key=lambda o: float(o.get("total_amount", "999999")))
                        all_results.append({
                            "departure_date": dep_str,
                            "return_date": ret_str,
                            "price": float(cheapest_offer.get("total_amount", 0)),
                            "currency": cheapest_offer.get("total_currency", "USD"),
                            "offer_id": cheapest_offer.get("id"),
                            "airline": cheapest_offer.get("owner", {}).get("name", "Unknown"),
                            "slices": cheapest_offer.get("slices", []),
                            "baggage": _extract_baggage_info(cheapest_offer),
                            "fare_conditions": _format_fare_conditions_brief(cheapest_offer),
                            "is_target_date": (dep_date == target_dep and (ret_date == target_ret or ret_date is None))
                        })
                except Exception as e:
                    logger.warning("Search failed for %s: %s", dep_str, str(e))
                    continue

        await ctx.report_progress(0.9, 1.0, "Analyzing results...")

        if not all_results:
            return "No flights found for any of the searched dates. Try different airports or a wider date range."

        # Sort by price
        all_results.sort(key=lambda x: x["price"])

        # Find cheapest and target date price
        cheapest = all_results[0]
        target_result = next((r for r in all_results if r["is_target_date"]), None)

        # Build response
        lines = ["# Flexible Date Search Results\n"]
        lines.append(f"**Route**: {params.origin} → {params.destination}")
        if is_roundtrip:
            lines.append(f"**Target Dates**: {params.departure_date} to {params.return_date}")
        else:
            lines.append(f"**Target Date**: {params.departure_date}")
        lines.append(f"**Searched**: +/- {params.flexibility_days} days ({len(all_results)} combinations with results)\n")

        # Cheapest overall
        lines.append("## 🏆 Cheapest Option Found\n")
        lines.append(f"**{cheapest['currency']} {cheapest['price']:.2f}** - {cheapest['airline']}")
        lines.append(f"- Depart: {cheapest['departure_date']}")
        if cheapest['return_date']:
            lines.append(f"- Return: {cheapest['return_date']}")
        lines.append(f"- {cheapest.get('baggage', 'Baggage info not available')}")
        lines.append(f"- {cheapest.get('fare_conditions', 'Conditions unknown')}")
        lines.append(f"- Offer ID: `{cheapest['offer_id']}`")

        # Add flight details
        for j, slice_data in enumerate(cheapest.get('slices', [])):
            segments = slice_data.get('segments', [])
            if segments:
                first_seg = segments[0]
                last_seg = segments[-1]
                dep_time = first_seg.get('departing_at', '')[:16].replace('T', ' ')
                arr_time = last_seg.get('arriving_at', '')[:16].replace('T', ' ')
                stops = len(segments) - 1
                stop_text = "direct" if stops == 0 else f"{stops} stop(s)"
                lines.append(f"- Flight {j+1}: {dep_time} → {arr_time} ({stop_text})")

        # Compare to target date
        if target_result and target_result != cheapest:
            savings = target_result['price'] - cheapest['price']
            lines.append(f"\n## 📅 Your Target Dates ({params.departure_date})\n")
            lines.append(f"**{target_result['currency']} {target_result['price']:.2f}** - {target_result['airline']}")
            lines.append(f"\n💰 **Savings**: Flying on {cheapest['departure_date']} instead saves **${savings:.2f}**")

        # Top 5 options
        lines.append("\n## All Options (sorted by price)\n")
        lines.append("| Dates | Price | Airline | vs Target |")
        lines.append("|-------|-------|---------|-----------|")

        target_price = target_result['price'] if target_result else cheapest['price']
        for r in all_results[:10]:
            dates = r['departure_date']
            if r['return_date']:
                dates += f" - {r['return_date']}"
            diff = r['price'] - target_price
            diff_str = f"+${diff:.0f}" if diff > 0 else f"-${abs(diff):.0f}" if diff < 0 else "target"
            marker = " 🏆" if r == cheapest else ""
            lines.append(f"| {dates} | ${r['price']:.2f}{marker} | {r['airline']} | {diff_str} |")

        # Recommendation
        lines.append("\n## 💡 Recommendation\n")
        if cheapest['is_target_date']:
            lines.append(f"Great news! Your target dates are already the cheapest option at **${cheapest['price']:.2f}**.")
        elif target_result:
            savings = target_result['price'] - cheapest['price']
            if savings > 20:
                lines.append(f"Consider flying **{cheapest['departure_date']}** instead of {params.departure_date} to save **${savings:.2f}**.")
            else:
                lines.append(f"Your target dates are close to the best price. Only ${savings:.2f} difference.")
        else:
            lines.append(f"The cheapest option is **${cheapest['price']:.2f}** on {cheapest['departure_date']}.")

        await ctx.report_progress(1.0, 1.0, "Done")
        logger.info("Flexible search complete: found %d options, cheapest $%.2f", len(all_results), cheapest['price'])

        return "\n".join(lines)

    except Exception as e:
        logger.error("Flexible search error: %s", str(e))
        raise ToolError(_handle_api_error(e, ctx)) from e


@mcp.tool(
    name="duffel_search_partial",
    annotations={
        "title": "Mix & Match Flight Search",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True
    }
)
@flatten_model(SearchPartialInput)
async def duffel_search_partial(params: SearchPartialInput, ctx: Context) -> str:
    """
    Search for flights with mix-and-match legs from different airlines.

    USE THIS TOOL to compare per-leg prices from different airlines. This uses
    Duffel's partial offer request API, which returns one partial offer per slice.

    The result is a *search-only* comparison. Duffel's endpoint for combining
    partial offers into a bookable fare is deprecated, and duffel_create_order
    books exactly one full offer, so this tool does not claim the combination
    can be booked.

    This is better than regular search when:
    - User wants the absolute cheapest round-trip
    - User is flexible about airlines
    - User says "mix and match" or "different airlines each way"

    Args:
        params: Slices (2+ for round-trip/multi-city), passengers, cabin class, connection limits

    Returns:
        Per-leg options with prices, plus the cheapest combined total and an
        explicit note that partial offers are search-only.
    """
    try:
        route_summary = " -> ".join([f"{s.origin}->{s.destination}" for s in params.slices])
        logger.info("Partial offer search: %s, %d passengers", route_summary, len(params.passengers))

        await ctx.report_progress(0.1, 1.0, "Preparing partial offer request...")

        # Build request payload
        slices_data = []
        for slice_data in params.slices:
            slice_obj = {
                "origin": slice_data.origin.upper(),
                "destination": slice_data.destination.upper(),
                "departure_date": slice_data.departure_date
            }
            if slice_data.departure_time:
                slice_obj["departure_time"] = {
                    "from": slice_data.departure_time.from_time,
                    "to": slice_data.departure_time.to_time
                }
            if slice_data.arrival_time:
                slice_obj["arrival_time"] = {
                    "from": slice_data.arrival_time.from_time,
                    "to": slice_data.arrival_time.to_time
                }
            slices_data.append(slice_obj)

        passengers_data = [
            {"type": p.type.value} if p.type else {"age": p.age}
            for p in params.passengers
        ]

        request_data = {
            "data": {
                "slices": slices_data,
                "passengers": passengers_data,
                "cabin_class": params.cabin_class.value if params.cabin_class else "economy"
            }
        }

        if params.max_connections is not None:
            request_data["data"]["max_connections"] = params.max_connections

        await ctx.report_progress(0.3, 1.0, "Searching for mix-and-match options...")

        response = await _make_api_request(
            ctx,
            "air/partial_offer_requests",
            method="POST",
            json_data=request_data
        )

        await ctx.report_progress(0.7, 1.0, "Analyzing per-leg options...")

        data = response.get("data", {})
        offers = data.get("offers", [])

        if not offers:
            return "No partial offers found. Try adjusting dates, airports, or removing connection limits."

        def slice_index(offer_slice: dict[str, Any]) -> int | None:
            """Map a partial offer's single slice back to the requested slice."""
            origin = (offer_slice.get("origin") or {}).get("iata_code")
            destination = (offer_slice.get("destination") or {}).get("iata_code")
            departure_date = offer_slice.get("departure_date")
            for idx, requested in enumerate(params.slices):
                if origin != requested.origin.upper():
                    continue
                if destination != requested.destination.upper():
                    continue
                if departure_date and departure_date != requested.departure_date:
                    continue
                return idx
            return None

        # A partial offer contains exactly one slice; group by the slice it
        # actually represents instead of by list position.
        slice_options: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(params.slices))}
        unmatched = 0
        for offer in offers:
            offer_slices = offer.get("slices", [])
            if not offer_slices:
                unmatched += 1
                continue
            idx = slice_index(offer_slices[0])
            if idx is None:
                unmatched += 1
                continue

            offer_slice = offer_slices[0]
            segments = offer_slice.get("segments", [])
            if not segments:
                continue
            first_seg = segments[0]
            last_seg = segments[-1]
            slice_options[idx].append({
                "offer_id": offer.get("id", ""),
                "price": float(offer.get("total_amount", "0") or 0),
                "currency": offer.get("total_currency", "USD"),
                "airline": offer.get("owner", {}).get("name", "Unknown"),
                "departure": first_seg.get("departing_at", "")[:16].replace("T", " "),
                "arrival": last_seg.get("arriving_at", "")[:16].replace("T", " "),
                "stops": max(0, len(segments) - 1),
                "duration": offer_slice.get("duration", "N/A"),
                "baggage": _extract_baggage_info(offer),
            })

        for options in slice_options.values():
            options.sort(key=lambda option: option["price"])

        await ctx.report_progress(0.9, 1.0, "Formatting results...")

        lines = ["# Mix & Match Flight Search\n"]
        lines.append(f"**Route**: {route_summary}")
        lines.append(f"**Passengers**: {len(params.passengers)}")
        lines.append(f"**Partial offers analysed**: {len(offers)}\n")
        if unmatched:
            lines.append(f"*{unmatched} partial offer(s) did not match a requested slice and were ignored.*\n")

        slice_cheapest: list[dict[str, Any]] = []
        for i, slice_input in enumerate(params.slices):
            options = slice_options.get(i, [])
            leg_label = (
                f"{slice_input.origin.upper()} → {slice_input.destination.upper()} "
                f"({slice_input.departure_date})"
            )
            lines.append(f"## Leg {i + 1}: {leg_label}\n")

            if not options:
                lines.append("No options found for this leg.\n")
                continue

            seen_offers: set[str] = set()
            unique_options: list[dict[str, Any]] = []
            for option in options:
                if option["offer_id"] not in seen_offers:
                    seen_offers.add(option["offer_id"])
                    unique_options.append(option)

            display_count = min(len(unique_options), params.top_n or 5)
            lines.append("| # | Price | Airline | Departure | Arrival | Stops | Baggage |")
            lines.append("|---|-------|---------|-----------|---------|-------|---------|")
            for j, option in enumerate(unique_options[:display_count], 1):
                stop_text = "direct" if option["stops"] == 0 else f"{option['stops']} stop(s)"
                lines.append(
                    f"| {j} | {option['currency']} {option['price']:.2f} | {option['airline']} | "
                    f"{option['departure']} | {option['arrival']} | {stop_text} | {option['baggage']} |"
                )
            lines.append("")
            slice_cheapest.append(unique_options[0])

        if len(slice_cheapest) == len(params.slices):
            currency = slice_cheapest[0]["currency"]
            total_cheapest = sum(option["price"] for option in slice_cheapest)
            lines.append("## Cheapest Combination (search only)\n")
            lines.append(f"**Total: {currency} {total_cheapest:.2f}**\n")
            for i, option in enumerate(slice_cheapest):
                lines.append(f"- Leg {i + 1}: {option['airline']} at {currency} {option['price']:.2f}")
            airlines = {option["airline"] for option in slice_cheapest}
            if len(airlines) > 1:
                lines.append("\n💡 **Mix & match**: different airlines per leg give the lowest total.")
            else:
                lines.append(f"\n✈️ **Same airline** ({next(iter(airlines))}) is cheapest for all legs.")

        lines.append(
            "\n---\n**Booking note:** Duffel's partial offers are search-only for new "
            "integrations. The endpoint that combined them into a bookable fare "
            "(`/air/partial_offer_requests/{id}/fares`) is deprecated, and "
            "`duffel_create_order` books exactly one full offer. Use "
            "`duffel_search_flights` and `duffel_create_order` to book, or "
            "`duffel_get_booking_link` if your organisation still has legacy Links access."
        )

        await ctx.report_progress(1.0, 1.0, "Done")
        logger.info("Partial search complete: %d offers, %d slices", len(offers), len(params.slices))

        return _truncate_if_needed("\n".join(lines), "partial offers")

    except Exception as e:
        raise ToolError(_handle_api_error(e, ctx)) from e


# ============================================================================
# Legacy Duffel Links
# ============================================================================

async def _create_duffel_links_session(
    reference: str,
    markup_amount: str | None = None,
    markup_rate: str | None = None,
    currency: str = "USD",
) -> dict[str, Any]:
    """Create a legacy Duffel Links session."""
    session_data: dict[str, Any] = {
        "reference": reference,
        "traveller_currency": currency,
        "flights": {"enabled": True},
        "stays": {"enabled": False},
    }
    if DUFFEL_LINKS_LOGO_URL:
        session_data["logo_url"] = DUFFEL_LINKS_LOGO_URL
    if DUFFEL_LINKS_PRIMARY_COLOR:
        session_data["primary_color"] = DUFFEL_LINKS_PRIMARY_COLOR
    if DUFFEL_LINKS_SUCCESS_URL:
        session_data["success_url"] = DUFFEL_LINKS_SUCCESS_URL
    if DUFFEL_LINKS_FAILURE_URL:
        session_data["failure_url"] = DUFFEL_LINKS_FAILURE_URL
    if DUFFEL_LINKS_ABANDONMENT_URL:
        session_data["abandonment_url"] = DUFFEL_LINKS_ABANDONMENT_URL
    if markup_amount:
        session_data["markup_amount"] = markup_amount
        session_data["markup_currency"] = currency
    if markup_rate:
        session_data["markup_rate"] = markup_rate

    response = await _request_with_retry(
        "POST",
        "/links/sessions",
        json_data={"data": session_data},
    )
    response.raise_for_status()
    return response.json()["data"]


# ============================================================================
# MCP Tools
# ============================================================================


@mcp.tool(
    name="duffel_get_booking_link",
    annotations={
        "title": "Get Booking Link",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True
    }
)
async def duffel_get_booking_link(
    reference: str | None = None,
    currency: str = "USD",
    *,
    ctx: Context
) -> str:
    """
    Get a branded booking link where customers can search and book flights.

    **Legacy:** this uses Duffel Links, which Duffel no longer supports for new
    integrations and does not offer to new customers. It still works for
    organisations that already have access. New integrations should book with
    ``duffel_create_order`` (instant order) or collect a card with a
    PCI-compliant Duffel component and pass the resulting ``card_id``.

    Args:
        reference: Optional user/session reference for tracking (auto-generated if not provided)
        currency: Currency for prices (default: USD)
        ctx: MCP context

    Returns:
        A booking URL for the customer to complete their flight booking.
    """
    try:
        await ctx.report_progress(0.2, 1.0, "Creating booking session...")

        # Generate reference if not provided
        if not reference:
            reference = f"booking_{uuid.uuid4().hex[:12]}"

        # Create Duffel Links session
        session_data = await _create_duffel_links_session(
            reference=reference,
            currency=currency
        )

        await ctx.report_progress(0.8, 1.0, "Booking link ready...")

        booking_url = session_data.get("url", "")
        session_id = session_data.get("id", "")

        if not booking_url:
            raise ToolError("Duffel Links did not return a booking URL")

        logger.info(
            "Duffel Links session created: %s (ref: %s)",
            session_id, reference
        )

        await ctx.report_progress(1.0, 1.0, "Done")

        # Format response
        lines = [
            f"**Book your flight: {booking_url}**",
            "",
            "This link opens a professional booking page where you can:",
            "- Search and compare flights",
            "- Enter passenger details",
            "- Complete secure payment",
            "",
            "The link expires in 24 hours.",
            f"Reference: {reference}"
        ]

        return "\n".join(lines)

    except httpx.HTTPStatusError as e:
        if e.response.status_code in (401, 403, 404):
            raise ToolError(
                "Duffel Links is a legacy product and your organisation does not "
                "currently have access. Use duffel_create_order, or contact Duffel "
                "support about a supported card-collection flow."
            ) from e
        raise ToolError(_handle_api_error(e, ctx)) from e
    except Exception as e:
        raise ToolError(_handle_api_error(e, ctx)) from e



# ============================================================================
# Health check and entry point
# ============================================================================

@mcp.custom_route("/healthz", methods=["GET"])
async def healthz(request):
    """Liveness probe used by Docker, Fly.io and Render."""
    from starlette.responses import JSONResponse

    return JSONResponse({"status": "ok", "version": __version__})


def _parse_csv_env(name: str) -> list[str] | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    return [part.strip() for part in raw.split(",") if part.strip()]


def _http_middleware():
    """Build the ASGI middleware stack for HTTP transports."""
    from starlette.middleware import Middleware

    resolver = TrustedProxyResolver(_parse_csv_env("TRUSTED_PROXIES") or [])
    return [
        Middleware(SecurityHeadersMiddleware),
        Middleware(
            RateLimitMiddleware,
            max_requests=int(os.getenv("RATE_LIMIT_REQUESTS", "120")),
            window_seconds=float(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60")),
            max_clients=int(os.getenv("RATE_LIMIT_MAX_CLIENTS", "10000")),
            resolver=resolver,
        ),
    ]


def main() -> None:
    """Run the Duffel MCP server with a configurable transport."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Duffel MCP Server - flight search and booking via MCP"
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "http", "streamable-http", "sse"],
        default="stdio",
        help=(
            "Transport: 'stdio' (default), 'http'/'streamable-http' for the "
            "current Streamable HTTP transport, or 'sse' for the deprecated "
            "HTTP+SSE transport"
        ),
    )
    parser.add_argument(
        "--host",
        default=os.getenv("HOST", "127.0.0.1"),
        help="Host for HTTP transports (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("PORT", "8000")),
        help="Port for HTTP transports (default: 8000)",
    )
    parser.add_argument(
        "--path",
        default=os.getenv("MCP_PATH", "/mcp"),
        help="Streamable HTTP endpoint path (default: /mcp)",
    )
    parser.add_argument(
        "--json-response",
        action="store_true",
        help="Return JSON responses instead of SSE streams for Streamable HTTP",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    if args.debug:
        logging.getLogger("duffel_mcp").setLevel(logging.DEBUG)
        logger.debug("Debug logging enabled")

    logger.info("Starting Duffel MCP server with transport: %s", args.transport)

    if args.transport == "stdio":
        mcp.run(transport="stdio")
        return

    if args.transport == "sse":
        logger.warning(
            "HTTP+SSE is deprecated in MCP; prefer --transport http (Streamable HTTP)."
        )
        mcp.run(
            transport="sse",
            host=args.host,
            port=args.port,
            middleware=_http_middleware(),
        )
        return

    logger.info(
        "Streamable HTTP listening on http://%s:%d%s (health: /healthz)",
        args.host,
        args.port,
        args.path,
    )
    mcp.run(
        transport="http",
        host=args.host,
        port=args.port,
        path=args.path,
        log_level="debug" if args.debug else "info",
        json_response=args.json_response,
        middleware=_http_middleware(),
        allowed_hosts=_parse_csv_env("ALLOWED_HOSTS"),
        allowed_origins=_parse_csv_env("ALLOWED_ORIGINS"),
    )


if __name__ == "__main__":
    main()
