from datetime import date
from enum import Enum
from typing import Literal

from pydantic import BaseModel


class PlanCategory(str, Enum):
    art_exhibitions = "art_exhibitions"
    photography = "photography"
    cinema = "cinema"
    music_concerts = "music_concerts"
    fashion = "fashion"
    workshops = "workshops"
    comedy_theatre = "comedy_theatre"
    food_drink = "food_drink"
    sports_wellness = "sports_wellness"
    day_trips = "day_trips"
    festivals_markets = "festivals_markets"
    # Deliberately kept as a genuine residual, not the catch-all it used to
    # be — everything that fit one of the more specific categories above
    # (workshops, comedy_theatre, food_drink, sports_wellness, day_trips,
    # festivals_markets) was split out of what used to all land here, so
    # this single "cultural" bucket stopped being ~44% of the catalog and,
    # with it, an artificially dense hub in the trained graph (see
    # graph_recommendation.py's _percentile_rank docstring for why that
    # mattered).
    cultural = "cultural"


CATEGORY_LABELS: dict[PlanCategory, str] = {
    PlanCategory.art_exhibitions: "Art exhibitions and galleries",
    PlanCategory.photography: "Photo exhibitions and art",
    PlanCategory.cinema: "Cinema and film screenings",
    PlanCategory.music_concerts: "Music concerts and live shows",
    PlanCategory.fashion: "Fashion pop-ups and clothing events",
    PlanCategory.workshops: "Hands-on classes and workshops (crafts, cooking, fitness, DIY)",
    PlanCategory.comedy_theatre: "Comedy, theatre, and dance performances",
    PlanCategory.food_drink: "Food and drink tastings, brunches, rooftop bars",
    PlanCategory.sports_wellness: "Sports activities and wellness experiences (spa, yoga, active)",
    PlanCategory.day_trips: "Day trips and guided excursions outside the city",
    PlanCategory.festivals_markets: "Festivals, fairs, and themed markets",
    PlanCategory.cultural: "Other cultural events and performances not covered by a more specific category above",
}

# These are style examples for the LLM (query phrasing), not target content —
# the actual city is injected separately via {city} in source_discovery.QUERY_SYSTEM.
# Deliberately no city name here, so they don't bias generation toward
# whichever city happened to be used when these were written.
CATEGORY_EXAMPLES: dict[PlanCategory, list[str]] = {
    PlanCategory.art_exhibitions: [
        "contemporary art gallery opening this month",
        "emerging artists exhibition this weekend",
    ],
    PlanCategory.photography: [
        "photography exhibition this month",
        "street photography show upcoming",
    ],
    PlanCategory.cinema: [
        "indie film screening this weekend",
        "film festival upcoming",
    ],
    PlanCategory.music_concerts: [
        "live concert this month tickets",
        "indie band playing this weekend",
        "jazz night upcoming",
    ],
    PlanCategory.fashion: [
        "clothing pop-up shop this week",
        "fashion market upcoming",
    ],
    PlanCategory.workshops: [
        "pottery workshop this weekend",
        "cooking class upcoming",
    ],
    PlanCategory.comedy_theatre: [
        "stand-up comedy night this week",
        "theatre play upcoming",
    ],
    PlanCategory.food_drink: [
        "wine tasting event this weekend",
        "rooftop cocktail bar upcoming",
    ],
    PlanCategory.sports_wellness: [
        "padel tournament this weekend",
        "spa and massage experience upcoming",
    ],
    PlanCategory.day_trips: [
        "day trip guided excursion this weekend",
        "outdoor tour near the city upcoming",
    ],
    PlanCategory.festivals_markets: [
        "artisan market this weekend",
        "cultural festival upcoming",
    ],
    PlanCategory.cultural: [
        "cultural talk or civic event this month",
        "one-off cultural happening upcoming",
    ],
}


class City(BaseModel):
    """One entry of data/cities.json."""
    name: str
    country: str
    # ISO 639-1 code of the language locals search in — discovery writes one
    # query in it and one in English (see source_discovery.QUERY_SYSTEM).
    language: str = "en"
    # Postal code prefixes of the area this city's plans may be in — a plan
    # whose venue postal code starts with none of them is in another town
    # (domain/validation.py). Empty = no postal check.
    postal_prefixes: list[str] = []


class CardSelectors(BaseModel):
    """CSS selectors for a listing page's event cards (domain/card_selectors.py):
    `card` matches one element per event, the rest are relative to it."""
    card: str
    title: str
    link: str | None = None
    date: str | None = None
    image: str | None = None
    location: str | None = None
    description: str | None = None


class FixedSource(BaseModel):
    name: str
    url: str
    city: str
    promoted_by: str | None = None
    # True for a source whose page mixes multiple event types (a general city
    # "what's on" guide/calendar), as opposed to one that's inherently
    # single-category (a cinema chain, an Eventbrite category page, a
    # concerts-only platform like Songkick/Dice). promoted_by only records
    # which category SEARCH discovered the source, not what every event ON
    # it actually is — trusting it for a general listing would blanket-tag
    # e.g. concerts and exhibitions scraped from it as whatever category
    # happened to find it first. See ingestion.py's run_fixed_pipeline.
    is_general_listing: bool = False
    # How run_fixed_pipeline reads this source, recorded once by
    # `main.py --mode setup-sources`: "wp_api" = the site's WordPress events
    # API only, "page" = fetch the page (JSON-LD → dice.fm data → LLM) without
    # probing the API first. None (new, unchecked source) = try both.
    extractor: Literal["wp_api", "page"] | None = None
    # CSS selectors for this page's event cards, learned and checked once by
    # `main.py --mode setup-sources` — when set, the page is read without the LLM.
    selectors: CardSelectors | None = None
    # For a site with one programme page per day: that page's URL, with
    # {date} where the ISO date goes. When set, the next DAILY_PAGES_AHEAD
    # days are read (JSON-LD only) instead of `url`.
    daily_url: str | None = None

    def promoted_category(self) -> str | None:
        """The category this source was promoted under, e.g.
        "explorer/music_concerts", "explorer/PlanCategory.music_concerts"
        (older entries) or "manual/cinema" → that category's value; None
        when promoted_by names none. run_fixed_pipeline stamps it on the
        source's plans — otherwise every plan scraped from a fixed source
        comes in with category=None."""
        if not self.promoted_by:
            return None
        token = self.promoted_by.rsplit(".", 1)[-1].rsplit("/", 1)[-1]
        try:
            return PlanCategory(token).value
        except ValueError:
            return None


class PlanData(BaseModel):
    title: str
    short_title: str = ""
    description: str
    start_date: date | None = None
    end_date: date | None = None
    url: str | None = None        # dedicated event page (vs listing page)
    ticket_url: str | None = None
    location: str | None = None
    image_url: str | None = None
    price: float | None = None
    tags: list[str] = []
    category: str | None = None
    source_url: str
    source_type: str  # "fixed" or "exploratory"
    # Stamped by the ingestion orchestration layer (ingestion.py / source_discovery.py), never
    # asked of the LLM extractor — always non-empty by the time a plan is
    # validated/stored. Defaults "" only so PlanData stays constructible
    # before that stamping happens.
    city: str = ""
    # Where the source says the event is — JSON-LD address or the LLM
    # extractor, raw as found (normalised by domain/countries.py). Only read
    # by validation's wrong-country check; not persisted.
    country: str | None = None
    postal_code: str | None = None


class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str
