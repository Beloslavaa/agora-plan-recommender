"""Re-point plans scraped from esmadrid.com at madridcitytourism.com.

In 2026-11 esmadrid.com moved to madridcitytourism.com: every old event page
now 301s to the new site's generic "What's on" page, and the old image host
(estaticos.esmadrid.com) no longer serves anything, so those plans show the
no-photo card and link nowhere useful. Re-scraping can't fix them: the
upsert keeps a stored url/image_url over a fresh one (COALESCE).

For each plan whose url, image_url or source_url is on esmadrid.com:

1. Its event's new page: the new site kept most event slugs, at
   /en/whats-on/<slug> (English) or /agenda/<slug> (Spanish). Live plans
   only: that page is fetched and its own event node read
   (event_parsing.extract_next_flight_events), for the new url and photo.
2. Otherwise, the same title among the events listed on the six new source
   pages (normalised exact match or fuzzy_same_event_by_title; nothing
   looser, since loose word overlap paired e.g. "SIX, the Musical" with
   "El Alma al Aire, the Musical").
3. Matched → url and image_url replaced; ticket_url, location and price
   filled only where empty (or, for ticket_url, still on esmadrid).
   Unmatched (gone from the new site, or stale) → the dead esmadrid url and
   image_url cleared, so the card is a clean no-photo one.
4. source_url is moved to the matching new listing page either way.

Rows are patched by id, so saved plans and interactions stay attached. No
LLM calls. --dry-run fetches and matches but writes nothing.

Run from the project root (in the container: cd /app):

    python scripts/repair_esmadrid_plans.py --dry-run
    python scripts/repair_esmadrid_plans.py
"""

import argparse
import asyncio
import logging
from urllib.parse import urlparse

from agora.backend.domain.event_parsing import extract_next_flight_events
from agora.backend.domain.plan_matching import _normalize_title, fuzzy_same_event_by_title
from agora.backend.infrastructure.http.fetcher import fetch_page
from agora.backend.infrastructure.persistence.postgres_repository import (
    get_plans_linking_to,
    init_db,
    pool,
    update_plan_fields,
)

OLD_DOMAIN = "esmadrid.com"
NEW_ORIGIN = "https://www.madridcitytourism.com"

# Old fixed-source listing → its new page (each old one 301s there).
SOURCE_MOVES = {
    "https://www.esmadrid.com/en/whats-on-exhibitions-madrid": f"{NEW_ORIGIN}/en/whats-on-madrid/exhibitions",
    "https://www.esmadrid.com/en/events-calendar": f"{NEW_ORIGIN}/en/whats-on-madrid/events-calendar",
    "https://www.esmadrid.com/en/whats-on-theatre-and-dance-madrid": f"{NEW_ORIGIN}/en/whats-on-madrid/theatre-and-dance",
    "https://www.esmadrid.com/en/whats-on-madrid": f"{NEW_ORIGIN}/en/whats-on-madrid",
    "https://www.esmadrid.com/agenda-exposiciones-madrid": f"{NEW_ORIGIN}/agenda-de-eventos/exposiciones",
    "https://www.esmadrid.com/calendario-eventos-madrid": f"{NEW_ORIGIN}/agenda-de-eventos/eventos-anuales-madrid",
}

_sem = asyncio.Semaphore(6)


def _on_old_site(url: str | None) -> bool:
    return bool(url) and OLD_DOMAIN in (urlparse(url).hostname or "")


def _new_event_url(old_url: str | None) -> str | None:
    """Where the new site keeps an old esmadrid event page, by its slug."""
    if not _on_old_site(old_url):
        return None
    path = urlparse(old_url).path.rstrip("/")
    slug = path.rsplit("/", 1)[-1]
    if not slug:
        return None
    if path.startswith("/en/whats-on/"):
        return f"{NEW_ORIGIN}/en/whats-on/{slug}"
    if path.startswith("/agenda/"):
        return f"{NEW_ORIGIN}/agenda/{slug}"
    return None


def _new_source_url(old: str | None) -> str | None:
    if not _on_old_site(old):
        return None
    key = old.replace("http://", "https://", 1).rstrip("/")
    return SOURCE_MOVES.get(key)


async def _events_on(url: str) -> list[dict]:
    async with _sem:
        try:
            html = await fetch_page(url)
        except Exception as e:  # 404 = event gone from the new site
            logging.debug("  ✗ %s: %s", url, e)
            return []
    return extract_next_flight_events(html, url)


async def _event_page_matches(rows: list[dict]) -> dict[int, dict]:
    """plan id → its event, read from the event's own page on the new site."""
    targets = {r["id"]: u for r in rows if not r["is_stale"] and (u := _new_event_url(r["url"]))}
    results = await asyncio.gather(*[_events_on(u) for u in targets.values()])
    out: dict[int, dict] = {}
    for (plan_id, url), events in zip(targets.items(), results):
        # The page can also list related events: take its own one.
        ev = next((e for e in events if e["url"] == url), None)
        if ev:
            out[plan_id] = ev
    return out


async def _listed_events() -> list[dict]:
    lists = await asyncio.gather(*[_events_on(u) for u in SOURCE_MOVES.values()])
    return [ev for events in lists for ev in events]


def _match_by_title(title: str, events: list[dict]) -> dict | None:
    norm = _normalize_title(title)
    return (next((e for e in events if _normalize_title(e["title"]) == norm), None)
            or next((e for e in events if fuzzy_same_event_by_title(title, e["title"])), None))


def _updates(row: dict, ev: dict | None) -> dict:
    updates: dict = {}
    if ev:
        if ev["url"] != row["url"]:
            updates["url"] = ev["url"]
        if ev.get("image_url"):
            if ev["image_url"] != row["image_url"]:
                updates["image_url"] = ev["image_url"]
        elif _on_old_site(row["image_url"]):
            updates["image_url"] = None
        if ev.get("ticket_url") and (not row["ticket_url"] or _on_old_site(row["ticket_url"])):
            updates["ticket_url"] = ev["ticket_url"]
        if ev.get("location") and not row["location"]:
            updates["location"] = ev["location"]
        if ev.get("price") is not None and row["price"] is None:
            updates["price"] = ev["price"]
    else:
        for col in ("url", "image_url", "ticket_url"):
            if _on_old_site(row[col]):
                updates[col] = None
    new_source = _new_source_url(row["source_url"])
    if new_source:
        updates["source_url"] = new_source
    return updates


async def _plan(rows: list[dict]) -> list[tuple[dict, dict | None, str]]:
    by_page = await _event_page_matches(rows)
    listed = await _listed_events()
    logging.info("Event pages found on the new site: %d; events on the new listing pages: %d",
                 len(by_page), len(listed))
    out = []
    for r in rows:
        if r["id"] in by_page:
            out.append((r, by_page[r["id"]], "event page"))
        elif not r["is_stale"] and (ev := _match_by_title(r["title"], listed)):
            out.append((r, ev, "title"))
        else:
            out.append((r, None, "stale" if r["is_stale"] else "not on new site"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="fetch and match, but write nothing")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every plan's decision")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    init_db()

    try:
        rows = get_plans_linking_to(OLD_DOMAIN)
        live = sum(1 for r in rows if not r["is_stale"])
        print(f"Plans linking to {OLD_DOMAIN}: {len(rows)} ({live} live, {len(rows) - live} stale)")
        if not rows:
            return

        decisions = asyncio.run(_plan(rows))
        counts: dict[str, int] = {}
        photos = 0
        for row, ev, how in decisions:
            counts[how] = counts.get(how, 0) + 1
            updates = _updates(row, ev)
            if updates.get("image_url"):
                photos += 1
            if args.verbose:
                print(f"  [{how}] #{row['id']} {row['title'][:60]!r}: {sorted(updates) or 'no change'}")
            if updates and not args.dry_run:
                update_plan_fields(row["id"], updates)

        print("Matched by event page: {}, by title: {}; unmatched live: {}, stale: {}".format(
            counts.get("event page", 0), counts.get("title", 0),
            counts.get("not on new site", 0), counts.get("stale", 0)))
        print(f"Plans getting a new photo: {photos}")
        print("Dry run: nothing written" if args.dry_run else "Saved")
    finally:
        pool.close()


if __name__ == "__main__":
    main()
