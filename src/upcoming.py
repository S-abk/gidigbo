"""Upcoming UFC cards, fetched on demand from Wikipedia.

UFCStats only lists completed fights in the CSV data, and its website now sits behind
a JavaScript browser check, so scheduled cards come from Wikipedia's public API:
  - "List of UFC events" -> section "Scheduled events" (event page + date)
  - each event page -> "Fight card" section ({{MMAevent bout ...}} templates)

Nothing here runs at app start-up: the app calls these functions only when the user
asks for upcoming cards, and caches the result.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from datetime import date

import pandas as pd

from src.config import USER_AGENT
from src.identity import (
    BoutResolution,
    FighterCandidate,
    IdentityResolution,
    ResolutionStatus,
    apply_manual_selection,
    make_bout_slot_keys,
    make_event_key,
    resolve_card,
    resolve_fighter,
    validate_bout_pair,
)

__all__ = [
    "API",
    "MONTHS",
    "USER_AGENT",
    "ParseFailure",
    "parse_scheduled_events",
    "fetch_scheduled_events",
    "parse_fight_card",
    "fetch_fight_card",
    "match_fighter",
    "ResolutionStatus",
    "FighterCandidate",
    "IdentityResolution",
    "BoutResolution",
    "resolve_fighter",
    "apply_manual_selection",
    "validate_bout_pair",
    "make_event_key",
    "make_bout_slot_keys",
    "resolve_card",
]

API = "https://en.wikipedia.org/w/api.php"
MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], start=1)}


# --------------------------------------------------------------------------- wikipedia
def _wikitext(page: str, section: int | None = None, timeout: float = 15) -> str:
    params = {"action": "parse", "page": page, "prop": "wikitext", "format": "json", "redirects": 1}
    if section is not None:
        params["section"] = section
    req = urllib.request.Request(f"{API}?{urllib.parse.urlencode(params)}", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    if "error" in data:
        raise RuntimeError(data["error"].get("info", "Wikipedia API error"))
    return data["parse"]["wikitext"]["*"]


def _section_index(page: str, title: str) -> int:
    params = {"action": "parse", "page": page, "prop": "sections", "format": "json"}
    req = urllib.request.Request(f"{API}?{urllib.parse.urlencode(params)}", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=15) as resp:
        sections = json.load(resp)["parse"]["sections"]
    for s in sections:
        if s["line"].strip().lower() == title.lower():
            return int(s["index"])
    raise RuntimeError(f"section {title!r} not found on {page!r}")


def _plain(text: str) -> str:
    """Wikitext -> plain text: drop refs/templates, keep link labels."""
    text = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", text, flags=re.S)
    text = re.sub(r"\{\{[^{}]*\}\}", "", text)
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"<[^>]+>|'''?|\(c\)", "", text)
    return re.sub(r"\s+", " ", text).strip()


class ParseFailure(RuntimeError):
    """Raised when a Wikipedia page looks like it has the expected content, but our
    regex-based wikitext parser extracted nothing from it -- almost always a sign that
    the page's template markup changed, not that there is genuinely nothing there. We'd
    rather fail loudly here than have the app silently show "no events"/"no bouts"."""


def parse_scheduled_events(wikitext: str, today: date) -> pd.DataFrame:
    """Scheduled UFC events on or after `today`, soonest first: columns event, page, date."""
    all_rows, future_rows = [], []
    for row in wikitext.split("|-")[1:]:
        link = re.search(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]", row)
        d = re.search(r"\{\{dts\|(\d{4})\|(\w{3})\w*\|(\d{1,2})", row)
        if not (link and d) or d.group(2) not in MONTHS:
            continue
        when = date(int(d.group(1)), MONTHS[d.group(2)], int(d.group(3)))
        all_rows.append(when)
        if when >= today:
            future_rows.append({"event": (link.group(2) or link.group(1)).strip(),
                                "page": link.group(1).strip(), "date": when})
    # "{{dts|" templates are present (the section has rows) but none parsed as a valid
    # (link, date) pair: a parsing break, not "no events" -- distinct from the ordinary
    # case where every parsed row is simply in the past relative to `today`.
    if not all_rows and "{{dts|" in wikitext:
        raise ParseFailure(
            "Found date templates in Wikipedia's 'Scheduled events' table but could not parse any "
            "event out of them. The page format likely changed; src/upcoming.py needs an update."
        )
    return pd.DataFrame(future_rows, columns=["event", "page", "date"]).sort_values("date").reset_index(drop=True)


def fetch_scheduled_events(today: date | None = None) -> pd.DataFrame:
    """Scheduled UFC events (today or later), soonest first: columns event, page, date."""
    wt = _wikitext("List_of_UFC_events", _section_index("List_of_UFC_events", "Scheduled events"))
    return parse_scheduled_events(wt, today or date.today())


def parse_fight_card(wikitext: str) -> pd.DataFrame:
    """Bouts from {{MMAevent card}} / {{MMAevent bout}} templates, in card order."""
    rows, segment = [], ""
    for m in re.finditer(r"\{\{MMAevent (card|bout)\s*\|(.*?)\n?\}\}(?=\s*(?:\{\{|<ref|$|\n))",
                         wikitext, flags=re.S):
        kind, body = m.group(1), m.group(2)
        if kind == "card":
            segment = _plain(body.split("|")[0])
            continue
        fields = [f.strip() for f in re.split(r"\n\|", "\n|" + body.strip())[1:]]
        fields += [""] * (8 - len(fields))
        weight_class, f1, _vs, f2 = (_plain(x) for x in fields[:4])
        if f1 and f2:
            rows.append({"segment": segment, "weight_class": weight_class, "fighter_1": f1, "fighter_2": f2,
                         "notes": _plain(fields[7])})
    # A page with {{MMAevent bout ...}} templates that none of them parsed into a
    # fighter_1/fighter_2 pair means our field-order assumptions broke, not that the
    # event genuinely has zero bouts.
    if not rows and "{{MMAevent bout" in wikitext:
        raise ParseFailure(
            "Found '{{MMAevent bout' templates on this page but parsed zero bouts from them. The "
            "template's field layout likely changed; src/upcoming.py needs an update."
        )
    return pd.DataFrame(rows, columns=["segment", "weight_class", "fighter_1", "fighter_2", "notes"])


def fetch_fight_card(page: str) -> pd.DataFrame:
    return parse_fight_card(_wikitext(page))


# --------------------------------------------------------------------------- name matching
def match_fighter(
    name: str,
    weight_class: str,
    fighters: pd.DataFrame,
    roster: pd.DataFrame,
) -> tuple[str | None, str]:
    """Compatibility wrapper around ``resolve_fighter``.

    Returns ``(fighter_id, how)`` for resolved and unknown fighters, and ``(None, reason)``
    for ambiguous or invalid identities so no arbitrary tie-break selection is ever made.
    Prefer ``resolve_fighter`` for structured provenance and candidate disambiguation.
    """
    res = resolve_fighter(name, weight_class, fighters, roster)
    if res.status in (ResolutionStatus.EXACT, ResolutionStatus.ALIAS):
        return res.fighter_id, "matched"
    if res.status is ResolutionStatus.INFERRED:
        return res.fighter_id, f"inferred: {res.reason}"
    if res.status is ResolutionStatus.UNKNOWN:
        return res.prediction_fighter_id, "not in UFCStats data"
    if res.status is ResolutionStatus.AMBIGUOUS:
        return None, f"ambiguous: {res.reason}"
    return None, f"invalid: {res.reason}"
