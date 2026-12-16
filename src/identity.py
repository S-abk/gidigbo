"""Deterministic, explainable fighter identity resolution for upcoming fight cards.

This module is independent of Streamlit rendering and Wikipedia scraping. It never
uses dataframe row order, iloc[0], idxmin ties, recency, alphabetical ordering or
arbitrary ID ordering to infer which fighter is intended. Stable sorting is used
solely for deterministic candidate presentation.

Historical training identity resolution in ``src/build_dataset.py`` is untouched.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import math
import re
from typing import Mapping

import pandas as pd

from src.build_dataset import NAME_ALIASES, canonical_weight_class
from src.data_loader import normalize_name

SUFFIX_RE = re.compile(r",?\s+(Jr\.?|Sr\.?|II|III|IV)$", re.IGNORECASE)

# Exact normalized tokens for unannounced-opponent placeholders on scheduled fight cards.
# Matched strictly by equality on normalize_name() so real fighter names containing these
# substrings are never rejected.
UNANNOUNCED_PLACEHOLDERS: frozenset[str] = frozenset({
    "tbd",
    "tba",
    "tbc",
    "tobedetermined",
    "tobeannounced",
    "tobeconfirmed",
})

# Official Unified Rules UFC division brackets (base division -> (lower_exclusive, upper_inclusive)).
# Strawweight uses an inclusive 105 lb floor so listed weights in [110, 115] match cleanly.
STANDARD_DIVISION_BOUNDS: dict[str, tuple[float, float]] = {
    "Strawweight": (105.0, 115.0),
    "Flyweight": (115.0, 125.0),
    "Bantamweight": (125.0, 135.0),
    "Featherweight": (135.0, 145.0),
    "Lightweight": (145.0, 155.0),
    "Welterweight": (155.0, 170.0),
    "Middleweight": (170.0, 185.0),
    "Light Heavyweight": (185.0, 205.0),
    "Heavyweight": (205.0, float("inf")),
}

STANDARD_WEIGHT_CLASSES: frozenset[str] = frozenset(
    list(STANDARD_DIVISION_BOUNDS)
    + [f"Women's {d}" for d in ("Strawweight", "Flyweight", "Bantamweight", "Featherweight")]
)

# Evidence thresholds for listed-weight inference:
# - Non-Heavyweight divisions are separated by 10-20 lbs (midpoint >= 5 lbs), and >92% of
#   UFCStats non-Heavyweight fighters have listed weight within 0-5 lbs of their division limit.
# - Requiring <= 5 lbs tolerance prevents arbitrarily distant weights from counting as a match.
# - Requiring >= 20 lbs separation from every rival candidate prevents weight-only inference
#   across a single adjacent division (10-15 lbs), where fighters routinely move up or down.
MAX_WEIGHT_MATCH_TOLERANCE_LBS: float = 5.0
MIN_WEIGHT_SEPARATION_LBS: float = 20.0


class ResolutionStatus(str, Enum):
    EXACT = "exact"
    ALIAS = "alias"
    INFERRED = "inferred"
    AMBIGUOUS = "ambiguous"
    UNKNOWN = "unknown"
    MANUAL = "manual"
    INVALID = "invalid"


@dataclass(frozen=True)
class FighterCandidate:
    fighter_id: str
    name: str
    display_name: str
    in_roster: bool
    n_fights: int
    last_weight_class: str | None
    last_fight_year: int | None
    tott_weight_lbs: float | None
    synthetic: bool = False
    fighter_url: str | None = None
    label: str = ""


@dataclass(frozen=True)
class IdentityResolution:
    input_name: str
    normalized_name: str
    lookup_name: str
    status: ResolutionStatus
    fighter_id: str | None
    candidates: tuple[FighterCandidate, ...]
    reason: str
    evidence: tuple[str, ...]
    match_route: str | None = None

    @property
    def resolved_candidate(self) -> FighterCandidate | None:
        if self.fighter_id is None:
            return None
        for c in self.candidates:
            if c.fighter_id == self.fighter_id:
                return c
        return None

    @property
    def is_known_fighter(self) -> bool:
        return self.fighter_id is not None

    @property
    def is_known_zero_history(self) -> bool:
        cand = self.resolved_candidate
        return cand is not None and cand.n_fights == 0

    @property
    def is_unknown_external(self) -> bool:
        return self.status is ResolutionStatus.UNKNOWN

    @property
    def is_ambiguous(self) -> bool:
        return self.status is ResolutionStatus.AMBIGUOUS

    @property
    def is_invalid(self) -> bool:
        return self.status is ResolutionStatus.INVALID

    @property
    def is_unannounced_placeholder(self) -> bool:
        return self.status is ResolutionStatus.INVALID and "unannounced_placeholder" in self.evidence

    @property
    def can_predict(self) -> bool:
        return self.status in (
            ResolutionStatus.EXACT,
            ResolutionStatus.ALIAS,
            ResolutionStatus.INFERRED,
            ResolutionStatus.MANUAL,
            ResolutionStatus.UNKNOWN,
        )

    @property
    def has_alternatives(self) -> bool:
        return len(self.candidates) > 1

    @property
    def prediction_fighter_id(self) -> str | None:
        if self.fighter_id is not None:
            return self.fighter_id
        if self.status is ResolutionStatus.UNKNOWN and self.normalized_name:
            return f"new_{self.normalized_name}"
        return None

    @property
    def display_name(self) -> str | None:
        """Roster display_name when the resolved fighter is in the active historical roster."""
        cand = self.resolved_candidate
        if cand is not None and cand.in_roster:
            return cand.display_name
        return None


@dataclass(frozen=True)
class BoutResolution:
    slot_key_1: str
    slot_key_2: str
    auto_1: IdentityResolution
    auto_2: IdentityResolution
    res_1: IdentityResolution
    res_2: IdentityResolution
    predictable: bool
    block_reason: str | None


# ------------------------------------------------------------------ normalization & weight helpers
def _coerce_str(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if pd.isna(value):
        return ""
    return str(value)


def _collapse_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _normalize_url(url: str | None) -> str:
    raw = _coerce_str(url).strip().rstrip("/").lower()
    if raw.startswith("https://"):
        raw = "http://" + raw[len("https://"):]
    return raw


def _valid_weight(val: object) -> float | None:
    if val is None or pd.isna(val):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and f > 0 else None


def _is_strong_weight_match(weight_lbs: float, canon_wc: str) -> bool:
    base = canon_wc.removeprefix("Women's ")
    lo, hi = STANDARD_DIVISION_BOUNDS[base]
    if base == "Heavyweight":
        return weight_lbs > lo
    in_bracket = (lo <= weight_lbs <= hi) if base == "Strawweight" else (lo < weight_lbs <= hi)
    return in_bracket and abs(weight_lbs - hi) <= MAX_WEIGHT_MATCH_TOLERANCE_LBS


def _is_plausible_weight_match(weight_lbs: float, canon_wc: str) -> bool:
    base = canon_wc.removeprefix("Women's ")
    lo, hi = STANDARD_DIVISION_BOUNDS[base]
    if base == "Heavyweight":
        return weight_lbs > lo
    return abs(weight_lbs - hi) <= MAX_WEIGHT_MATCH_TOLERANCE_LBS


# ------------------------------------------------------------------ candidate assembly & presentation
def _presentation_sort_key(cand: FighterCandidate) -> tuple:
    """Deterministic ordering for candidate presentation ONLY (never used for selection)."""
    return (
        0 if cand.in_roster else 1,
        -cand.n_fights,
        -(cand.last_fight_year or 0),
        cand.display_name.casefold(),
        cand.fighter_id,
    )


def _format_candidate_base_label(cand: FighterCandidate) -> str:
    parts = [cand.display_name]
    if cand.in_roster:
        if cand.last_weight_class and cand.last_weight_class not in cand.display_name:
            parts.append(cand.last_weight_class)
        parts.append(f"{cand.n_fights} UFC fight{'s' if cand.n_fights != 1 else ''}")
        if cand.last_fight_year is not None and f"last {cand.last_fight_year}" not in cand.display_name:
            parts.append(f"last {cand.last_fight_year}")
    else:
        if cand.tott_weight_lbs is not None:
            parts.append(f"listed {int(round(cand.tott_weight_lbs))} lbs")
        else:
            parts.append("weight unknown")
        parts.append("0 UFC fights")
    return " · ".join(parts)


def _build_candidates(cands_df: pd.DataFrame, roster: pd.DataFrame | None) -> tuple[FighterCandidate, ...]:
    matched_ids = set(cands_df["fighter_id"].astype(str))
    if roster is not None and not roster.empty and matched_ids:
        sub_roster = roster[roster["fighter_id"].astype(str).isin(matched_ids)]
        roster_lookup = _index_roster(sub_roster)
    else:
        roster_lookup = {}
    has_weight = "tott_weight_lbs" in cands_df.columns
    has_synthetic = "synthetic" in cands_df.columns
    has_url = "fighter_url" in cands_df.columns

    raw_cands: list[FighterCandidate] = []
    seen_ids: set[str] = set()
    for row in cands_df.itertuples(index=False):
        fid = str(row.fighter_id)
        if fid in seen_ids:
            continue
        seen_ids.add(fid)
        name = _coerce_str(row.name)
        r_info = roster_lookup.get(fid)
        if r_info is not None:
            display_name = r_info["display_name"]
            in_roster = True
            n_fights = r_info["n_fights"]
            last_wc = r_info["last_weight_class"]
            last_year = r_info["last_fight_year"]
        else:
            display_name = name
            in_roster = False
            n_fights = 0
            last_wc = None
            last_year = None
        weight_lbs = _valid_weight(getattr(row, "tott_weight_lbs", None)) if has_weight else None
        synthetic = bool(getattr(row, "synthetic", False)) if has_synthetic else False
        f_url = _coerce_str(getattr(row, "fighter_url", None)).strip() or None if has_url else None
        raw_cands.append(FighterCandidate(
            fighter_id=fid,
            name=name,
            display_name=display_name,
            in_roster=in_roster,
            n_fights=n_fights,
            last_weight_class=last_wc,
            last_fight_year=last_year,
            tott_weight_lbs=weight_lbs,
            synthetic=synthetic,
            fighter_url=f_url,
        ))

    ordered = sorted(raw_cands, key=_presentation_sort_key)
    base_labels = [_format_candidate_base_label(c) for c in ordered]
    counts: dict[str, int] = {}
    for lbl in base_labels:
        counts[lbl] = counts.get(lbl, 0) + 1

    final: list[FighterCandidate] = []
    for cand, lbl in zip(ordered, base_labels):
        if counts[lbl] > 1 and cand.fighter_id not in lbl:
            lbl = f"{lbl} [{cand.fighter_id}]"
        final.append(FighterCandidate(
            fighter_id=cand.fighter_id,
            name=cand.name,
            display_name=cand.display_name,
            in_roster=cand.in_roster,
            n_fights=cand.n_fights,
            last_weight_class=cand.last_weight_class,
            last_fight_year=cand.last_fight_year,
            tott_weight_lbs=cand.tott_weight_lbs,
            synthetic=cand.synthetic,
            fighter_url=cand.fighter_url,
            label=lbl,
        ))
    return tuple(final)


def _index_roster(roster: pd.DataFrame | None) -> dict[str, dict]:
    if roster is None or roster.empty:
        return {}
    has_display = "display_name" in roster.columns
    has_wc = "last_weight_class" in roster.columns
    has_lf = "last_fight" in roster.columns
    has_nf = "n_fights" in roster.columns
    out: dict[str, dict] = {}
    for row in roster.itertuples(index=False):
        fid = str(row.fighter_id)
        name = _coerce_str(getattr(row, "name", ""))
        display = _coerce_str(getattr(row, "display_name", name)) if has_display else name
        wc_raw = getattr(row, "last_weight_class", None) if has_wc else None
        wc = None if (wc_raw is None or pd.isna(wc_raw) or not str(wc_raw).strip()) else str(wc_raw).strip()
        lf_raw = getattr(row, "last_fight", None) if has_lf else None
        last_year = None
        if lf_raw is not None and not pd.isna(lf_raw):
            try:
                last_year = int(pd.Timestamp(lf_raw).year)
            except (TypeError, ValueError):
                last_year = None
        nf_raw = getattr(row, "n_fights", 0) if has_nf else 0
        n_fights = 0 if (nf_raw is None or pd.isna(nf_raw)) else int(nf_raw)
        out[fid] = {
            "display_name": display or name,
            "last_weight_class": wc,
            "last_fight_year": last_year,
            "n_fights": n_fights,
        }
    return out


# ------------------------------------------------------------------ multi-candidate disambiguation
def _disambiguate_candidates(
    *,
    input_name: str,
    normalized_name: str,
    lookup_name: str,
    weight_class: str | None,
    candidates: tuple[FighterCandidate, ...],
    route: str,
    route_evidence: tuple[str, ...],
    fighter_url: str | None = None,
) -> IdentityResolution:
    def _ambiguous(reason: str, ev_tag: str) -> IdentityResolution:
        return IdentityResolution(
            input_name=input_name,
            normalized_name=normalized_name,
            lookup_name=lookup_name,
            status=ResolutionStatus.AMBIGUOUS,
            fighter_id=None,
            candidates=candidates,
            reason=reason,
            evidence=route_evidence + (ev_tag,),
            match_route=route,
        )

    # Optional external reference narrows multiple candidates cleanly if present in existing data.
    if fighter_url:
        norm_url = _normalize_url(fighter_url)
        url_hits = [c for c in candidates if c.fighter_url and _normalize_url(c.fighter_url) == norm_url]
        if len(url_hits) == 1:
            winner = url_hits[0]
            return IdentityResolution(
                input_name=input_name,
                normalized_name=normalized_name,
                lookup_name=lookup_name,
                status=ResolutionStatus.EXACT,
                fighter_id=winner.fighter_id,
                candidates=candidates,
                reason=f"Matched {winner.label} via external fighter URL.",
                evidence=route_evidence + ("external_url_match",),
                match_route="external_url",
            )

    raw_wc = _collapse_spaces(_coerce_str(weight_class))
    canon_wc, target_lbs, bout_female, _ = canonical_weight_class(raw_wc)
    if canon_wc not in STANDARD_WEIGHT_CLASSES:
        wc_desc = raw_wc or "unknown weight class"
        return _ambiguous(
            f"Multiple fighters match '{input_name}', and '{wc_desc}' does not identify a standard UFC division.",
            f"non_standard_division:{wc_desc}",
        )

    # Evaluate division and listed-weight evidence for each candidate.
    div_info: dict[str, tuple[bool, bool, bool]] = {}  # fid -> (has_div, div_matches, gender_conflicts)
    wt_info: dict[str, tuple[bool, bool, bool, bool]] = {}  # fid -> (has_wt, wt_strong, wt_plausible, wt_contradicts)
    for c in candidates:
        c_canon, _, c_female, _ = canonical_weight_class(c.last_weight_class or "")
        has_div = c_canon in STANDARD_WEIGHT_CLASSES
        div_matches = has_div and c_canon == canon_wc
        gender_conflicts = has_div and (c_female != bout_female)
        div_info[c.fighter_id] = (has_div, div_matches, gender_conflicts)

        has_wt = c.tott_weight_lbs is not None
        wt_strong = has_wt and (not gender_conflicts) and _is_strong_weight_match(c.tott_weight_lbs, canon_wc)
        wt_plausible = has_wt and (not gender_conflicts) and _is_plausible_weight_match(c.tott_weight_lbs, canon_wc)
        wt_contradicts = has_wt and (not wt_plausible)
        wt_info[c.fighter_id] = (has_wt, wt_strong, wt_plausible, wt_contradicts)

    # 1. Conservative division-based inference
    div_matched = [c for c in candidates if div_info[c.fighter_id][1]]
    if len(div_matched) > 1:
        return _ambiguous(
            f"Multiple fighters named '{input_name}' last competed in {canon_wc}.",
            f"division_tie:{canon_wc}",
        )

    if len(div_matched) == 1:
        winner = div_matched[0]
        others = [c for c in candidates if c.fighter_id != winner.fighter_id]
        w_has_wt, _, _, w_wt_contradicts = wt_info[winner.fighter_id]
        if w_wt_contradicts:
            return _ambiguous(
                f"Contradictory evidence for '{input_name}': {winner.display_name} last fought at "
                f"{canon_wc}, but listed weight ({int(round(winner.tott_weight_lbs))} lbs) conflicts "
                "with that division.",
                f"contradictory_weight:{canon_wc}",
            )
        if any(wt_info[o.fighter_id][2] for o in others):
            return _ambiguous(
                f"Conflicting or overlapping evidence for '{input_name}': another candidate's listed "
                f"weight is also compatible with {canon_wc}.",
                f"rival_weight_compatible:{canon_wc}",
            )
        if any((not div_info[o.fighter_id][0]) and (not wt_info[o.fighter_id][0]) for o in others):
            return _ambiguous(
                f"Cannot safely infer '{input_name}' at {canon_wc}: another candidate has no recorded "
                "UFC division history or listed weight.",
                "missing_candidate_evidence",
            )

        ev = list(route_evidence) + [f"division_match:{canon_wc}"]
        if w_has_wt:
            ev.append(f"listed_weight_corroborated:{int(round(winner.tott_weight_lbs))}lbs")
        return IdentityResolution(
            input_name=input_name,
            normalized_name=normalized_name,
            lookup_name=lookup_name,
            status=ResolutionStatus.INFERRED,
            fighter_id=winner.fighter_id,
            candidates=candidates,
            reason=f"Inferred {winner.display_name}: uniquely matched last UFC division ({canon_wc}).",
            evidence=tuple(ev),
            match_route=route,
        )

    # 2. Conservative listed-weight-only inference (no candidate matched last_weight_class)
    if not all(wt_info[c.fighter_id][0] for c in candidates):
        return _ambiguous(
            f"Multiple fighters match '{input_name}', none have prior UFC fights at {canon_wc}, "
            "and at least one candidate is missing listed weight.",
            "missing_candidate_weight",
        )

    strong = [c for c in candidates if wt_info[c.fighter_id][1]]
    if len(strong) == 0:
        return _ambiguous(
            f"Multiple fighters match '{input_name}', and none have a prior division or listed weight "
            f"matching {canon_wc}.",
            f"no_weight_match:{canon_wc}",
        )
    if len(strong) > 1:
        return _ambiguous(
            f"Multiple fighters match '{input_name}' with listed weights compatible with {canon_wc}.",
            f"weight_tie:{canon_wc}",
        )

    winner = strong[0]
    others = [c for c in candidates if c.fighter_id != winner.fighter_id]

    # Do not infer by listed weight alone if the candidate's own UFC division history contradicts the bout.
    if div_info[winner.fighter_id][0]:
        return _ambiguous(
            f"Contradictory evidence for '{input_name}': {winner.display_name} is listed at "
            f"{int(round(winner.tott_weight_lbs))} lbs, but last competed at {winner.last_weight_class}.",
            f"contradictory_division:{winner.last_weight_class}",
        )

    if any(wt_info[o.fighter_id][2] for o in others):
        return _ambiguous(
            f"Multiple candidates for '{input_name}' have listed weights near {canon_wc}.",
            f"rival_weight_plausible:{canon_wc}",
        )

    base_div = canon_wc.removeprefix("Women's ")
    for other in others:
        pair_gap = abs(other.tott_weight_lbs - winner.tott_weight_lbs)
        target_gap = float("inf") if base_div == "Heavyweight" else abs(other.tott_weight_lbs - target_lbs)
        if pair_gap < MIN_WEIGHT_SEPARATION_LBS or target_gap < MIN_WEIGHT_SEPARATION_LBS:
            return _ambiguous(
                f"Insufficient listed-weight separation for '{input_name}' at {canon_wc} "
                f"(requires >= {int(MIN_WEIGHT_SEPARATION_LBS)} lbs separation from all rivals).",
                f"insufficient_weight_separation:{canon_wc}",
            )

    w_lbs = int(round(winner.tott_weight_lbs))
    return IdentityResolution(
        input_name=input_name,
        normalized_name=normalized_name,
        lookup_name=lookup_name,
        status=ResolutionStatus.INFERRED,
        fighter_id=winner.fighter_id,
        candidates=candidates,
        reason=(f"Inferred {winner.display_name}: listed weight ({w_lbs} lbs) matches {canon_wc} "
                f"and all rivals are at least {int(MIN_WEIGHT_SEPARATION_LBS)} lbs away."),
        evidence=route_evidence + (f"listed_weight_match:{w_lbs}lbs~{canon_wc}",),
        match_route=route,
    )


# Curated upcoming-card name aliases (external card spelling -> UFCStats spelling).
# Kept strictly in the upcoming identity layer so historical dataset construction
# (src/build_dataset.py) and historical fighter IDs remain untouched.
UPCOMING_NAME_ALIASES: dict[str, str] = {
    "Carlos Diego Ferreira": "Diego Ferreira",
}

# Combined default curated alias map for upcoming resolution. Historical NAME_ALIASES
# entries retain precedence if a key ever appears in both maps.
DEFAULT_NAME_ALIASES: dict[str, str] = {
    **UPCOMING_NAME_ALIASES,
    **NAME_ALIASES,
}

# Precomputed normalized alias lookup for the default curated alias map.
_DEFAULT_NORM_ALIASES: dict[str, tuple[str, str]] = {
    normalize_name(k): (k, v) for k, v in DEFAULT_NAME_ALIASES.items() if normalize_name(k)
}


def _filter_non_amb(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    f_ids = df["fighter_id"].astype(str)
    mask = ~f_ids.str.startswith("amb_")
    return df if mask.all() else df[mask]


# ------------------------------------------------------------------ main fighter resolver
def resolve_fighter(
    name: str | None,
    weight_class: str | None,
    fighters: pd.DataFrame,
    roster: pd.DataFrame | None = None,
    *,
    fighter_url: str | None = None,
    aliases: Mapping[str, str] | None = None,
) -> IdentityResolution:
    """Resolve a scheduled bout fighter name deterministically against ``fighters`` and ``roster``."""
    raw_input = _coerce_str(name)
    cleaned = _collapse_spaces(raw_input)
    norm = normalize_name(cleaned)
    if not cleaned or not norm:
        return IdentityResolution(
            input_name=raw_input,
            normalized_name="",
            lookup_name="",
            status=ResolutionStatus.INVALID,
            fighter_id=None,
            candidates=(),
            reason="Missing or unusable fighter name.",
            evidence=("invalid_name",),
            match_route=None,
        )

    if norm in UNANNOUNCED_PLACEHOLDERS:
        return IdentityResolution(
            input_name=raw_input,
            normalized_name=norm,
            lookup_name="",
            status=ResolutionStatus.INVALID,
            fighter_id=None,
            candidates=(),
            reason=f"Opponent has not been announced ('{cleaned}' is a placeholder).",
            evidence=("unannounced_placeholder",),
            match_route=None,
        )

    # Optional direct external reference match (when UFCStats URL is explicitly supplied).
    if fighter_url and "fighter_url" in fighters.columns:
        norm_url = _normalize_url(fighter_url)
        if norm_url:
            url_hits = _filter_non_amb(fighters[fighters["fighter_url"].map(_normalize_url) == norm_url])
            if len(url_hits) == 1:
                cands = _build_candidates(url_hits, roster)
                cand = cands[0]
                return IdentityResolution(
                    input_name=raw_input,
                    normalized_name=norm,
                    lookup_name=norm,
                    status=ResolutionStatus.EXACT,
                    fighter_id=cand.fighter_id,
                    candidates=cands,
                    reason=f"Matched {cand.label} via external fighter URL.",
                    evidence=("external_url_match",),
                    match_route="external_url",
                )

    name_norm_series = fighters["name_norm"] if "name_norm" in fighters.columns else fighters["name"].map(normalize_name)
    cleaned_cf = cleaned.casefold()

    if aliases is None:
        alias_map = DEFAULT_NAME_ALIASES
        norm_alias_map = _DEFAULT_NORM_ALIASES
    else:
        alias_map = aliases
        norm_alias_map = {normalize_name(k): (k, v) for k, v in alias_map.items() if normalize_name(k)}

    # Lookup routes in strict evidence-strength order:
    # 1. Exact literal name match (case/whitespace-insensitive; subset of normalized matches)
    # 2. Normalized name match (accents/punctuation-insensitive)
    # 3. Curated recognized alias (NAME_ALIASES + UPCOMING_NAME_ALIASES)
    # 4. Supported trailing suffix fallback (Jr./Sr./II/III/IV)
    routes: list[tuple[str, str, pd.DataFrame, tuple[str, ...]]] = []

    norm_hits = _filter_non_amb(fighters[name_norm_series == norm])
    if len(norm_hits):
        exact_mask = norm_hits["name"].map(lambda s: _collapse_spaces(_coerce_str(s)).casefold() == cleaned_cf)
        exact_hits = norm_hits[exact_mask]
        if len(exact_hits):
            routes.append(("exact", norm, exact_hits, ("exact_name_match",)))
        else:
            routes.append(("normalized", norm, norm_hits, ("normalized_name_match",)))
    else:
        alias_entry = (cleaned, alias_map[cleaned]) if cleaned in alias_map else norm_alias_map.get(norm)
        if alias_entry is not None:
            alias_src, alias_dst = alias_entry
            alias_norm = normalize_name(alias_dst)
            if alias_norm:
                alias_hits = _filter_non_amb(fighters[name_norm_series == alias_norm])
                if len(alias_hits):
                    routes.append((
                        "alias",
                        alias_norm,
                        alias_hits,
                        (f"alias_match:{alias_src}->{alias_dst}",),
                    ))
        if not routes:
            m_suf = SUFFIX_RE.search(cleaned)
            if m_suf:
                suffix_token = m_suf.group(1)
                stripped = SUFFIX_RE.sub("", cleaned).strip()
                stripped_norm = normalize_name(stripped)
                if stripped_norm and stripped_norm != norm:
                    suf_hits = _filter_non_amb(fighters[name_norm_series == stripped_norm])
                    if len(suf_hits):
                        routes.append((
                            "suffix",
                            stripped_norm,
                            suf_hits,
                            (f"suffix_stripped_match:{suffix_token}",),
                        ))

    if not routes:
        return IdentityResolution(
            input_name=raw_input,
            normalized_name=norm,
            lookup_name=norm,
            status=ResolutionStatus.UNKNOWN,
            fighter_id=None,
            candidates=(),
            reason=f"No fighter matching '{cleaned}' was found in UFCStats data; using a neutral profile.",
            evidence=("unmatched_external_name",),
            match_route=None,
        )

    route, lookup_name, hits_df, route_evidence = routes[0]
    candidates = _build_candidates(hits_df, roster)

    if len(candidates) == 1:
        cand = candidates[0]
        if route == "exact":
            status = ResolutionStatus.EXACT
            reason = f"Exact match to {cand.display_name}."
        elif route == "normalized":
            status = ResolutionStatus.EXACT
            reason = f"Matched {cand.display_name} after accent/punctuation normalization."
        elif route == "alias":
            status = ResolutionStatus.ALIAS
            reason = f"Matched {cand.display_name} via recognized alias."
        else:
            status = ResolutionStatus.INFERRED
            reason = f"Matched {cand.display_name} after removing name suffix from '{cleaned}'."
        return IdentityResolution(
            input_name=raw_input,
            normalized_name=norm,
            lookup_name=lookup_name,
            status=status,
            fighter_id=cand.fighter_id,
            candidates=candidates,
            reason=reason,
            evidence=route_evidence,
            match_route=route,
        )

    return _disambiguate_candidates(
        input_name=raw_input,
        normalized_name=norm,
        lookup_name=lookup_name,
        weight_class=weight_class,
        candidates=candidates,
        route=route,
        route_evidence=route_evidence,
        fighter_url=fighter_url,
    )


# ------------------------------------------------------------------ manual override & card helpers
def apply_manual_selection(
    resolution: IdentityResolution,
    selected_fighter_id: str | None,
) -> tuple[IdentityResolution, bool]:
    """Validate and apply a manual candidate selection against ``resolution.candidates``.

    Returns ``(effective_resolution, is_valid_override)``.
    If ``selected_fighter_id`` is empty/None, returns ``(resolution, True)``.
    If ``selected_fighter_id`` is not in current viable candidates (e.g. stale/removed
    candidate), returns ``(resolution, False)`` so callers can evict the invalid selection.
    """
    if not selected_fighter_id:
        return resolution, True
    if not resolution.has_alternatives:
        return resolution, False
    for cand in resolution.candidates:
        if cand.fighter_id == selected_fighter_id:
            return IdentityResolution(
                input_name=resolution.input_name,
                normalized_name=resolution.normalized_name,
                lookup_name=resolution.lookup_name,
                status=ResolutionStatus.MANUAL,
                fighter_id=cand.fighter_id,
                candidates=resolution.candidates,
                reason=f"Manually selected {cand.label}.",
                evidence=(f"manual_selection:{cand.fighter_id}",),
                match_route="manual",
            ), True
    return resolution, False


def validate_bout_pair(res_1: IdentityResolution, res_2: IdentityResolution) -> tuple[bool, str | None]:
    """Check whether two resolved fighter corners can safely produce a bout prediction."""
    if res_1.is_unannounced_placeholder or res_2.is_unannounced_placeholder:
        return False, "Opponent has not been announced."
    if res_1.is_invalid or res_2.is_invalid:
        return False, "Missing or unusable fighter name."
    if res_1.is_ambiguous or res_2.is_ambiguous:
        return False, "Needs fighter selection."
    pid_1 = res_1.prediction_fighter_id
    pid_2 = res_2.prediction_fighter_id
    if not pid_1 or not pid_2:
        return False, "Unresolved fighter identity."
    if pid_1 == pid_2:
        return False, "Both corners resolved to the same fighter identity."
    return True, None


def make_event_key(page: str | None, event: str | None, event_date: object) -> str:
    """Stable identifier for a scheduled UFC event."""
    parts = [
        _collapse_spaces(_coerce_str(page)).casefold(),
        _collapse_spaces(_coerce_str(event)).casefold(),
        _collapse_spaces(_coerce_str(event_date)),
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12]


def make_bout_slot_keys(card: pd.DataFrame, event_key: str) -> list[tuple[str, str]]:
    """Order-independent stable keys for every (fighter_1, fighter_2) slot on a fight card.

    Keys depend on event identity, canonical/raw weight class, both fighter names and
    corner position, plus an occurrence counter only for duplicate identical bouts on
    the same card. Reordering rows never swaps selections between bouts; switching
    events or replacing either fighter invalidates any previous selection.
    """
    seen_bouts: dict[tuple[str, str, str], int] = {}
    keys: list[tuple[str, str]] = []
    for row in card.itertuples(index=False):
        wc_raw = _collapse_spaces(_coerce_str(getattr(row, "weight_class", "")))
        canon_wc, _, _, _ = canonical_weight_class(wc_raw)
        wc_token = canon_wc if canon_wc != "Other" else wc_raw.casefold()
        f1_raw = _collapse_spaces(_coerce_str(getattr(row, "fighter_1", "")))
        f2_raw = _collapse_spaces(_coerce_str(getattr(row, "fighter_2", "")))
        f1_tok = normalize_name(f1_raw) or f1_raw.casefold()
        f2_tok = normalize_name(f2_raw) or f2_raw.casefold()
        sig = (wc_token, f1_tok, f2_tok)
        occ = seen_bouts.get(sig, 0)
        seen_bouts[sig] = occ + 1
        base = f"{event_key}|{wc_token}|{f1_tok}|{f2_tok}|{occ}"
        k1 = hashlib.sha256(f"{base}|f1".encode("utf-8")).hexdigest()[:16]
        k2 = hashlib.sha256(f"{base}|f2".encode("utf-8")).hexdigest()[:16]
        keys.append((k1, k2))
    return keys


def resolve_card(
    card: pd.DataFrame,
    fighters: pd.DataFrame,
    roster: pd.DataFrame,
    *,
    event_key: str = "",
    manual_overrides: Mapping[str, str] | None = None,
) -> tuple[list[BoutResolution], list[str]]:
    """Resolve every bout on ``card``, revalidating any manual overrides against viable candidates.

    Returns ``(bout_resolutions, stale_slot_keys)`` where ``stale_slot_keys`` lists any
    manual override keys for this card whose stored fighter ID is no longer viable.
    """
    overrides = manual_overrides or {}
    slot_keys = make_bout_slot_keys(card, event_key)
    bouts: list[BoutResolution] = []
    stale_keys: list[str] = []

    for row, (k1, k2) in zip(card.itertuples(index=False), slot_keys):
        wc = getattr(row, "weight_class", "")
        auto_1 = resolve_fighter(getattr(row, "fighter_1", ""), wc, fighters, roster)
        auto_2 = resolve_fighter(getattr(row, "fighter_2", ""), wc, fighters, roster)

        ov_1 = overrides.get(k1)
        res_1, ok_1 = apply_manual_selection(auto_1, ov_1)
        if ov_1 and not ok_1:
            stale_keys.append(k1)

        ov_2 = overrides.get(k2)
        res_2, ok_2 = apply_manual_selection(auto_2, ov_2)
        if ov_2 and not ok_2:
            stale_keys.append(k2)

        predictable, block_reason = validate_bout_pair(res_1, res_2)
        bouts.append(BoutResolution(
            slot_key_1=k1,
            slot_key_2=k2,
            auto_1=auto_1,
            auto_2=auto_2,
            res_1=res_1,
            res_2=res_2,
            predictable=predictable,
            block_reason=block_reason,
        ))
    return bouts, stale_keys
