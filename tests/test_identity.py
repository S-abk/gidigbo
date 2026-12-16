"""Deterministic fighter identity resolution tests (M3).

Primary coverage uses small, deterministic synthetic fighter/roster tables across
multiple row permutations. Supplementary integration tests verify the real pinned
dataset (including the confirmed Bruno Silva ordering defect) without modifying
historical build_dataset resolution.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from src.data_loader import normalize_name
from src.identity import (
    MAX_WEIGHT_MATCH_TOLERANCE_LBS,
    MIN_WEIGHT_SEPARATION_LBS,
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
from src.upcoming import match_fighter


# ------------------------------------------------------------------ synthetic fixture builders
def make_synthetic_fighters(rows: list[dict]) -> pd.DataFrame:
    """Build a minimal fighters DataFrame matching the production schema."""
    records = []
    for row in rows:
        name = row["name"]
        records.append({
            "fighter_id": row["fighter_id"],
            "name": name,
            "height_in": row.get("height_in", np.nan),
            "reach_in": row.get("reach_in", np.nan),
            "tott_weight_lbs": row.get("tott_weight_lbs", np.nan),
            "stance": row.get("stance", "Orthodox"),
            "dob": pd.Timestamp(row["dob"]) if row.get("dob") else pd.NaT,
            "fighter_url": row.get("fighter_url", f"http://ufcstats.com/fighter-details/{row['fighter_id']}"),
            "name_norm": normalize_name(name),
            "synthetic": row.get("synthetic", False),
        })
    return pd.DataFrame(records)


def make_synthetic_roster(rows: list[dict]) -> pd.DataFrame:
    """Build a minimal active historical roster DataFrame matching Predictor.roster."""
    if not rows:
        return pd.DataFrame(columns=["fighter_id", "name", "last_fight", "last_weight_class",
                                     "n_fights", "display_name"])
    records = []
    for row in rows:
        records.append({
            "fighter_id": row["fighter_id"],
            "name": row["name"],
            "last_fight": pd.Timestamp(row.get("last_fight", "2025-06-01")),
            "last_weight_class": row.get("last_weight_class"),
            "n_fights": int(row.get("n_fights", 1)),
            "display_name": row.get("display_name", row["name"]),
        })
    return pd.DataFrame(records)


def _base_fixtures():
    """Core synthetic fighter & roster dataset covering unique, duplicate, alias, suffix,
    non-roster, missing-weight, contradictory and distinct-identity cases."""
    fighters = make_synthetic_fighters([
        # 1. Unique exact fighter
        {"fighter_id": "f_islam", "name": "Islam Makhachev", "tott_weight_lbs": 155.0},
        # 2. Accented fighter stored as ASCII in UFCStats
        {"fighter_id": "f_natalia", "name": "Natalia Silva", "tott_weight_lbs": 125.0},
        # 3. Alias target (Zach Reese -> Zachary Reese; Kai Kamaka III -> Kai Kamaka)
        {"fighter_id": "f_zach", "name": "Zachary Reese", "tott_weight_lbs": 185.0},
        {"fighter_id": "f_kai", "name": "Kai Kamaka", "tott_weight_lbs": 145.0},
        # 4. Unique fighter for unlisted suffix variation ("Carlos Veteran Jr.")
        {"fighter_id": "f_carlos", "name": "Carlos Veteran", "tott_weight_lbs": 170.0},
        # 5. Distinct father / son pair that must NOT collapse
        {"fighter_id": "f_gibson_sr", "name": "Lance Gibson", "tott_weight_lbs": 155.0},
        {"fighter_id": "f_gibson_jr", "name": "Lance Gibson Jr.", "tott_weight_lbs": 155.0},
        # 6. Similar but unrelated spelling
        {"fighter_id": "f_smyth", "name": "John Smyth", "tott_weight_lbs": 170.0},
        # 7. Duplicate name with clear division/weight separation (synthetic Bruno Silva)
        {"fighter_id": "f_bruno_flw", "name": "Bruno Silva", "tott_weight_lbs": 125.0},
        {"fighter_id": "f_bruno_mw", "name": "Bruno Silva", "tott_weight_lbs": 185.0},
        # 8. Duplicate name with identical listed weights (155 vs 155)
        {"fighter_id": "f_twin_a", "name": "Alex Twin", "tott_weight_lbs": 155.0},
        {"fighter_id": "f_twin_b", "name": "Alex Twin", "tott_weight_lbs": 155.0},
        # 9. Duplicate name where one candidate is missing weight and history
        {"fighter_id": "f_davis_lw", "name": "Mike Davis", "tott_weight_lbs": 155.0},
        {"fighter_id": "f_davis_na", "name": "Mike Davis", "tott_weight_lbs": np.nan},
        # 10. Duplicate name with contradictory division vs listed weight
        {"fighter_id": "f_contra_a", "name": "Sam Clash", "tott_weight_lbs": 185.0},
        {"fighter_id": "f_contra_b", "name": "Sam Clash", "tott_weight_lbs": 155.0},
        # 11. Duplicate name where both candidates are absent from roster (non-roster only)
        {"fighter_id": "f_nonr_bw", "name": "Tony Prospect", "tott_weight_lbs": 135.0},
        {"fighter_id": "f_nonr_lw", "name": "Tony Prospect", "tott_weight_lbs": 155.0},
        # 12. Duplicate name with adjacent weights only (no roster history) -> 10 lbs apart
        {"fighter_id": "f_adj_fw", "name": "Diego Close", "tott_weight_lbs": 145.0},
        {"fighter_id": "f_adj_lw", "name": "Diego Close", "tott_weight_lbs": 155.0},
        # 13. Known zero-history fighter (in fighters, absent from roster)
        {"fighter_id": "f_zero", "name": "Tom Prospect", "tott_weight_lbs": 155.0},
        # 14. Duplicate name where both lack listed weight but have distinct division histories
        {"fighter_id": "f_nowt_flw", "name": "Luis History", "tott_weight_lbs": np.nan},
        {"fighter_id": "f_nowt_mw", "name": "Luis History", "tott_weight_lbs": np.nan},
        # 15. Duplicate name where one has Catch Weight as last_weight_class
        {"fighter_id": "f_cw_a", "name": "Chris Catch", "tott_weight_lbs": 170.0},
        {"fighter_id": "f_cw_b", "name": "Chris Catch", "tott_weight_lbs": 185.0},
        # 16. Duplicate name with 3 candidates (for multi-permutation ordering tests)
        {"fighter_id": "f_tri_1", "name": "Dan Triple", "tott_weight_lbs": 155.0},
        {"fighter_id": "f_tri_2", "name": "Dan Triple", "tott_weight_lbs": 155.0},
        {"fighter_id": "f_tri_3", "name": "Dan Triple", "tott_weight_lbs": np.nan},
        # 17. Men's vs Women's same listed weight (125 lbs)
        {"fighter_id": "f_pat_m", "name": "Pat Gender", "tott_weight_lbs": 125.0},
        {"fighter_id": "f_pat_w", "name": "Pat Gender", "tott_weight_lbs": 125.0},
        # 18. Roster LW + non-roster LW (same weight, one has 0 UFC fights)
        {"fighter_id": "f_debut_vet", "name": "Marco Samewt", "tott_weight_lbs": 155.0},
        {"fighter_id": "f_debut_new", "name": "Marco Samewt", "tott_weight_lbs": 155.0},
        # 19. Heavyweight vs Light Heavyweight non-roster
        {"fighter_id": "f_hw_lhw", "name": "Big Tony", "tott_weight_lbs": 205.0},
        {"fighter_id": "f_hw_hw", "name": "Big Tony", "tott_weight_lbs": 250.0},
    ])
    roster = make_synthetic_roster([
        {"fighter_id": "f_islam", "name": "Islam Makhachev", "last_weight_class": "Lightweight",
         "n_fights": 16, "last_fight": "2025-01-18", "display_name": "Islam Makhachev"},
        {"fighter_id": "f_natalia", "name": "Natalia Silva", "last_weight_class": "Women's Flyweight",
         "n_fights": 6, "last_fight": "2025-05-10", "display_name": "Natalia Silva"},
        {"fighter_id": "f_zach", "name": "Zachary Reese", "last_weight_class": "Middleweight",
         "n_fights": 4, "last_fight": "2025-03-01", "display_name": "Zachary Reese"},
        {"fighter_id": "f_kai", "name": "Kai Kamaka", "last_weight_class": "Featherweight",
         "n_fights": 4, "last_fight": "2021-07-31", "display_name": "Kai Kamaka"},
        {"fighter_id": "f_carlos", "name": "Carlos Veteran", "last_weight_class": "Welterweight",
         "n_fights": 7, "last_fight": "2024-11-01", "display_name": "Carlos Veteran"},
        {"fighter_id": "f_gibson_sr", "name": "Lance Gibson", "last_weight_class": "Lightweight",
         "n_fights": 2, "last_fight": "2001-02-23", "display_name": "Lance Gibson"},
        {"fighter_id": "f_gibson_jr", "name": "Lance Gibson Jr.", "last_weight_class": "Lightweight",
         "n_fights": 1, "last_fight": "2025-09-01", "display_name": "Lance Gibson Jr."},
        {"fighter_id": "f_smyth", "name": "John Smyth", "last_weight_class": "Welterweight",
         "n_fights": 3, "last_fight": "2024-06-01", "display_name": "John Smyth"},
        {"fighter_id": "f_bruno_flw", "name": "Bruno Silva", "last_weight_class": "Flyweight",
         "n_fights": 13, "last_fight": "2026-02-01", "display_name": "Bruno Silva (Flyweight, last 2026)"},
        {"fighter_id": "f_bruno_mw", "name": "Bruno Silva", "last_weight_class": "Middleweight",
         "n_fights": 11, "last_fight": "2025-05-01", "display_name": "Bruno Silva (Middleweight, last 2025)"},
        {"fighter_id": "f_twin_a", "name": "Alex Twin", "last_weight_class": "Lightweight",
         "n_fights": 5, "last_fight": "2025-04-01", "display_name": "Alex Twin (Lightweight, last 2025)"},
        {"fighter_id": "f_twin_b", "name": "Alex Twin", "last_weight_class": "Lightweight",
         "n_fights": 2, "last_fight": "2023-02-01", "display_name": "Alex Twin (Lightweight, last 2023)"},
        {"fighter_id": "f_davis_lw", "name": "Mike Davis", "last_weight_class": "Lightweight",
         "n_fights": 8, "last_fight": "2026-01-15", "display_name": "Mike Davis"},
        {"fighter_id": "f_contra_a", "name": "Sam Clash", "last_weight_class": "Lightweight",
         "n_fights": 4, "last_fight": "2025-01-01", "display_name": "Sam Clash (Lightweight, last 2025)"},
        {"fighter_id": "f_contra_b", "name": "Sam Clash", "last_weight_class": "Middleweight",
         "n_fights": 4, "last_fight": "2024-01-01", "display_name": "Sam Clash (Middleweight, last 2024)"},
        {"fighter_id": "f_nowt_flw", "name": "Luis History", "last_weight_class": "Flyweight",
         "n_fights": 5, "last_fight": "2025-02-01", "display_name": "Luis History (Flyweight, last 2025)"},
        {"fighter_id": "f_nowt_mw", "name": "Luis History", "last_weight_class": "Middleweight",
         "n_fights": 6, "last_fight": "2025-03-01", "display_name": "Luis History (Middleweight, last 2025)"},
        {"fighter_id": "f_cw_a", "name": "Chris Catch", "last_weight_class": "Catch Weight",
         "n_fights": 2, "last_fight": "2025-01-01", "display_name": "Chris Catch (Catch Weight, last 2025)"},
        {"fighter_id": "f_cw_b", "name": "Chris Catch", "last_weight_class": "Middleweight",
         "n_fights": 3, "last_fight": "2024-01-01", "display_name": "Chris Catch (Middleweight, last 2024)"},
        {"fighter_id": "f_tri_1", "name": "Dan Triple", "last_weight_class": "Lightweight",
         "n_fights": 9, "last_fight": "2025-06-01", "display_name": "Dan Triple (Lightweight, last 2025)"},
        {"fighter_id": "f_tri_2", "name": "Dan Triple", "last_weight_class": "Lightweight",
         "n_fights": 3, "last_fight": "2022-01-01", "display_name": "Dan Triple (Lightweight, last 2022)"},
        {"fighter_id": "f_pat_m", "name": "Pat Gender", "last_weight_class": "Flyweight",
         "n_fights": 4, "last_fight": "2025-01-01", "display_name": "Pat Gender (Flyweight, last 2025)"},
        {"fighter_id": "f_pat_w", "name": "Pat Gender", "last_weight_class": "Women's Flyweight",
         "n_fights": 5, "last_fight": "2025-03-01", "display_name": "Pat Gender (Women's Flyweight, last 2025)"},
        {"fighter_id": "f_debut_vet", "name": "Marco Samewt", "last_weight_class": "Lightweight",
         "n_fights": 6, "last_fight": "2025-02-01", "display_name": "Marco Samewt"},
    ])
    return fighters, roster


@pytest.fixture
def synth():
    return _base_fixtures()


# ------------------------------------------------------------------ 1-4: unique matches
def test_1_unique_exact_identity(synth):
    fighters, roster = synth
    res = resolve_fighter("Islam Makhachev", "Lightweight", fighters, roster)
    assert isinstance(res, IdentityResolution)
    assert res.status is ResolutionStatus.EXACT
    assert res.fighter_id == "f_islam"
    assert res.input_name == "Islam Makhachev"
    assert res.normalized_name == "islammakhachev"
    assert res.match_route == "exact"
    assert len(res.candidates) == 1
    assert isinstance(res.candidates[0], FighterCandidate)
    assert res.candidates[0].fighter_id == "f_islam"
    assert res.can_predict and not res.is_ambiguous
    assert match_fighter("Islam Makhachev", "Lightweight", fighters, roster) == ("f_islam", "matched")


def test_2_accent_normalization(synth):
    fighters, roster = synth
    res = resolve_fighter("Natália Silva", "Women's Flyweight", fighters, roster)
    assert res.status is ResolutionStatus.EXACT
    assert res.fighter_id == "f_natalia"
    assert res.normalized_name == "nataliasilva"
    assert res.match_route == "normalized"
    assert "normalized_name_match" in res.evidence
    assert match_fighter("Natália Silva", "Women's Flyweight", fighters, roster) == ("f_natalia", "matched")


def test_3_recognized_alias(synth):
    fighters, roster = synth
    for raw, fid in (("Zach Reese", "f_zach"), ("zach reese", "f_zach"), ("Kai Kamaka III", "f_kai")):
        res = resolve_fighter(raw, "Featherweight", fighters, roster)
        assert res.status is ResolutionStatus.ALIAS
        assert res.fighter_id == fid
        assert res.match_route == "alias"
        assert any(e.startswith("alias_match:") for e in res.evidence)
        assert match_fighter(raw, "Featherweight", fighters, roster) == (fid, "matched")


def test_4_supported_suffix_variation(synth):
    fighters, roster = synth
    res = resolve_fighter("Carlos Veteran Jr.", "Welterweight", fighters, roster)
    assert res.status is ResolutionStatus.INFERRED
    assert res.fighter_id == "f_carlos"
    assert res.match_route == "suffix"
    assert any(e.startswith("suffix_stripped_match:") for e in res.evidence)
    assert len(res.candidates) == 1
    assert not res.has_alternatives
    fid, how = match_fighter("Carlos Veteran Jr.", "Welterweight", fighters, roster)
    assert fid == "f_carlos" and "inferred" in how.lower()


# ------------------------------------------------------------------ 5-14: multiple candidates
def test_5_multiple_identical_names_ambiguous(synth):
    fighters, roster = synth
    res = resolve_fighter("Alex Twin", "Lightweight", fighters, roster)
    assert res.status is ResolutionStatus.AMBIGUOUS
    assert res.fighter_id is None
    assert res.prediction_fighter_id is None
    assert not res.can_predict
    assert {c.fighter_id for c in res.candidates} == {"f_twin_a", "f_twin_b"}
    fid, how = match_fighter("Alex Twin", "Lightweight", fighters, roster)
    assert fid is None and "ambiguous" in how.lower()


def test_6_unique_division_evidence(synth):
    fighters, roster = synth
    res_flw = resolve_fighter("Bruno Silva", "Flyweight", fighters, roster)
    assert res_flw.status is ResolutionStatus.INFERRED
    assert res_flw.fighter_id == "f_bruno_flw"
    assert {c.fighter_id for c in res_flw.candidates} == {"f_bruno_flw", "f_bruno_mw"}
    assert res_flw.has_alternatives
    assert any("Flyweight" in e for e in res_flw.evidence)

    res_mw = resolve_fighter("Bruno Silva", "Middleweight", fighters, roster)
    assert res_mw.status is ResolutionStatus.INFERRED
    assert res_mw.fighter_id == "f_bruno_mw"

    # Men's vs Women's Flyweight disambiguates cleanly even with identical 125 lbs listed weight
    res_w = resolve_fighter("Pat Gender", "Women's Flyweight", fighters, roster)
    assert res_w.status is ResolutionStatus.INFERRED
    assert res_w.fighter_id == "f_pat_w"
    res_m = resolve_fighter("Pat Gender", "Flyweight", fighters, roster)
    assert res_m.status is ResolutionStatus.INFERRED
    assert res_m.fighter_id == "f_pat_m"


def test_7_equal_weight_distance_tie_and_distant_weight_not_inferred(synth):
    fighters, roster = synth
    # Equal distance: 125 vs 185 around 155 (both 30 lbs away)
    res_lw = resolve_fighter("Bruno Silva", "Lightweight", fighters, roster)
    assert res_lw.status is ResolutionStatus.AMBIGUOUS
    assert res_lw.fighter_id is None
    assert {c.fighter_id for c in res_lw.candidates} == {"f_bruno_flw", "f_bruno_mw"}

    # Arbitrarily distant weight (125 vs 185 around Featherweight 145: 20 lbs vs 40 lbs)
    # Neither fighter belongs to Featherweight -> must NOT pick 125 just because it is closer!
    res_fw = resolve_fighter("Bruno Silva", "Featherweight", fighters, roster)
    assert res_fw.status is ResolutionStatus.AMBIGUOUS
    assert res_fw.fighter_id is None

    # Non-roster equal-distance tie: 135 vs 155 around Featherweight 145 (both 10 lbs away)
    res_tie = resolve_fighter("Tony Prospect", "Featherweight", fighters, roster)
    assert res_tie.status is ResolutionStatus.AMBIGUOUS
    assert {c.fighter_id for c in res_tie.candidates} == {"f_nonr_bw", "f_nonr_lw"}


def test_8_identical_listed_weights(synth):
    fighters, roster = synth
    # Both roster fighters listed at 155 lbs
    res = resolve_fighter("Alex Twin", "Lightweight", fighters, roster)
    assert res.status is ResolutionStatus.AMBIGUOUS
    assert res.fighter_id is None

    # One roster LW (155) and one non-roster fighter ALSO listed at 155 -> non-roster must not be dropped!
    res2 = resolve_fighter("Marco Samewt", "Lightweight", fighters, roster)
    assert res2.status is ResolutionStatus.AMBIGUOUS
    assert {c.fighter_id for c in res2.candidates} == {"f_debut_vet", "f_debut_new"}


def test_9_unknown_weight_class(synth):
    fighters, roster = synth
    for wc in ("", "   ", None, "Unknown Division", "Open Weight"):
        res = resolve_fighter("Bruno Silva", wc, fighters, roster)
        assert res.status is ResolutionStatus.AMBIGUOUS, wc
        assert res.fighter_id is None
        assert {c.fighter_id for c in res.candidates} == {"f_bruno_flw", "f_bruno_mw"}


def test_10_catch_weight_always_ambiguous(synth):
    fighters, roster = synth
    res_bruno = resolve_fighter("Bruno Silva", "Catch Weight", fighters, roster)
    assert res_bruno.status is ResolutionStatus.AMBIGUOUS
    assert res_bruno.fighter_id is None

    # Even if one candidate's last_weight_class was "Catch Weight", Catch Weight is not a standard division
    res_cw = resolve_fighter("Chris Catch", "Catch Weight", fighters, roster)
    assert res_cw.status is ResolutionStatus.AMBIGUOUS
    assert res_cw.fighter_id is None


def test_11_missing_candidate_weights(synth):
    fighters, roster = synth
    # Mike Davis: one has Lightweight/155, other has missing history AND missing weight -> must not silently drop
    res = resolve_fighter("Mike Davis", "Lightweight", fighters, roster)
    assert res.status is ResolutionStatus.AMBIGUOUS
    assert res.fighter_id is None
    assert {c.fighter_id for c in res.candidates} == {"f_davis_lw", "f_davis_na"}

    # Missing listed weights on BOTH candidates, but both have distinct known division histories -> INFERRED
    res_hist = resolve_fighter("Luis History", "Flyweight", fighters, roster)
    assert res_hist.status is ResolutionStatus.INFERRED
    assert res_hist.fighter_id == "f_nowt_flw"


def test_12_contradictory_evidence(synth):
    fighters, roster = synth
    # f_contra_a has last_wc=Lightweight but listed=185; f_contra_b has last_wc=Middleweight but listed=155
    res_lw = resolve_fighter("Sam Clash", "Lightweight", fighters, roster)
    assert res_lw.status is ResolutionStatus.AMBIGUOUS
    assert res_lw.fighter_id is None
    assert "contradict" in res_lw.reason.lower() or "conflict" in res_lw.reason.lower()

    res_mw = resolve_fighter("Sam Clash", "Middleweight", fighters, roster)
    assert res_mw.status is ResolutionStatus.AMBIGUOUS
    assert res_mw.fighter_id is None


def test_13_candidate_dataframe_reordering_invariance(synth):
    fighters, roster = synth
    # Test every single permutation of a 3-candidate ambiguous group and 2-candidate groups
    tri_f = fighters[fighters["name"] == "Dan Triple"].reset_index(drop=True)
    tri_r = roster[roster["name"] == "Dan Triple"].reset_index(drop=True)
    baseline_tri = resolve_fighter("Dan Triple", "Lightweight", tri_f, tri_r)
    assert baseline_tri.status is ResolutionStatus.AMBIGUOUS
    for perm in itertools.permutations(range(len(tri_f))):
        f_perm = tri_f.iloc[list(perm)].reset_index(drop=True)
        for r_perm in itertools.permutations(range(len(tri_r))):
            got = resolve_fighter("Dan Triple", "Lightweight", f_perm, tri_r.iloc[list(r_perm)].reset_index(drop=True))
            assert got.status == baseline_tri.status
            assert got.fighter_id == baseline_tri.fighter_id
            assert [c.fighter_id for c in got.candidates] == [c.fighter_id for c in baseline_tri.candidates]
            assert [c.label for c in got.candidates] == [c.label for c in baseline_tri.candidates]
            assert got.evidence == baseline_tri.evidence

    # Reorder entire synthetic tables across multiple deterministic seeds
    cases = [
        ("Bruno Silva", "Flyweight", ResolutionStatus.INFERRED, "f_bruno_flw"),
        ("Bruno Silva", "Lightweight", ResolutionStatus.AMBIGUOUS, None),
        ("Bruno Silva", "Catch Weight", ResolutionStatus.AMBIGUOUS, None),
        ("Mike Davis", "Lightweight", ResolutionStatus.AMBIGUOUS, None),
        ("Sam Clash", "Lightweight", ResolutionStatus.AMBIGUOUS, None),
        ("Tony Prospect", "Bantamweight", ResolutionStatus.INFERRED, "f_nonr_bw"),
        ("Diego Close", "Lightweight", ResolutionStatus.AMBIGUOUS, None),
    ]
    for seed in range(6):
        rng = np.random.default_rng(seed)
        f_shuf = fighters.iloc[rng.permutation(len(fighters))].reset_index(drop=True)
        r_shuf = roster.iloc[rng.permutation(len(roster))].reset_index(drop=True)
        for name, wc, exp_status, exp_fid in cases:
            base = resolve_fighter(name, wc, fighters, roster)
            got = resolve_fighter(name, wc, f_shuf, r_shuf)
            assert got.status is exp_status
            assert got.fighter_id == exp_fid
            assert got == base


def test_14_candidates_absent_from_historical_roster(synth):
    fighters, roster = synth
    # Both non-roster with >= MIN_WEIGHT_SEPARATION_LBS (135 vs 155 -> 20 lbs)
    assert MIN_WEIGHT_SEPARATION_LBS == 20.0
    assert MAX_WEIGHT_MATCH_TOLERANCE_LBS == 5.0
    res_bw = resolve_fighter("Tony Prospect", "Bantamweight", fighters, roster)
    assert res_bw.status is ResolutionStatus.INFERRED
    assert res_bw.fighter_id == "f_nonr_bw"
    assert all(not c.in_roster and c.n_fights == 0 for c in res_bw.candidates)
    assert len({c.label for c in res_bw.candidates}) == 2

    # Heavyweight vs Light Heavyweight (250 vs 205 -> 45 lbs separation)
    res_hw = resolve_fighter("Big Tony", "Heavyweight", fighters, roster)
    assert res_hw.status is ResolutionStatus.INFERRED
    assert res_hw.fighter_id == "f_hw_hw"

    # Adjacent divisions only (145 vs 155 -> 10 lbs < 20 lbs) with no roster history -> AMBIGUOUS
    res_adj = resolve_fighter("Diego Close", "Lightweight", fighters, roster)
    assert res_adj.status is ResolutionStatus.AMBIGUOUS
    assert res_adj.fighter_id is None
    assert all(not c.in_roster for c in res_adj.candidates)
    # Candidate labels still unique and descriptive without roster presence
    assert len({c.label for c in res_adj.candidates}) == 2
    assert all("0 UFC fights" in c.label for c in res_adj.candidates)

    # Identical non-roster candidates with same weight still get distinct labels via fighter_id
    dup_nonr = make_synthetic_fighters([
        {"fighter_id": "id_same_1", "name": "No History", "tott_weight_lbs": 155.0},
        {"fighter_id": "id_same_2", "name": "No History", "tott_weight_lbs": 155.0},
    ])
    res_same = resolve_fighter("No History", "Lightweight", dup_nonr, make_synthetic_roster([]))
    assert res_same.status is ResolutionStatus.AMBIGUOUS
    labels = [c.label for c in res_same.candidates]
    assert len(set(labels)) == 2
    assert any("id_same_1" in lbl for lbl in labels) and any("id_same_2" in lbl for lbl in labels)


# ------------------------------------------------------------------ 15-20: unknown, zero-history, invalid, dupes, sorting, distinctness
def test_15_unknown_external_identity(synth):
    fighters, roster = synth
    res = resolve_fighter("Zzyzx Notarealfighter", "Lightweight", fighters, roster)
    assert res.status is ResolutionStatus.UNKNOWN
    assert res.fighter_id is None
    assert res.prediction_fighter_id == "new_zzyzxnotarealfighter"
    assert res.is_unknown_external and not res.is_known_zero_history and not res.is_ambiguous
    assert res.can_predict
    assert res.candidates == ()
    assert "debut" not in res.reason.lower()
    assert match_fighter("Zzyzx Notarealfighter", "Lightweight", fighters, roster) == (
        "new_zzyzxnotarealfighter", "not in UFCStats data"
    )


def test_16_known_zero_history_identity(synth):
    fighters, roster = synth
    res = resolve_fighter("Tom Prospect", "Lightweight", fighters, roster)
    assert res.status is ResolutionStatus.EXACT
    assert res.fighter_id == "f_zero"
    assert res.prediction_fighter_id == "f_zero"
    assert res.is_known_fighter and res.is_known_zero_history and not res.is_unknown_external
    assert res.display_name is None  # not in historical roster -> not openable in Predict tab
    assert res.can_predict
    assert len(res.candidates) == 1 and res.candidates[0].n_fights == 0 and not res.candidates[0].in_roster


def test_17_invalid_or_empty_name(synth):
    fighters, roster = synth
    for bad in ("", "   ", None, float("nan"), "---", "???", "12345"):
        res = resolve_fighter(bad, "Lightweight", fighters, roster)
        assert res.status is ResolutionStatus.INVALID, repr(bad)
        assert res.fighter_id is None
        assert res.prediction_fighter_id is None
        assert not res.can_predict
        fid, how = match_fighter(bad, "Lightweight", fighters, roster)
        assert fid is None and "invalid" in how.lower()


@pytest.mark.parametrize("placeholder", [
    "TBD",
    "tbd",
    "  TBD  ",
    "T.B.D.",
    "T. B. D.",
    "(TBD)",
    "TBA",
    "tba",
    "T.B.A.",
    "t.b.a.",
    "TBC",
    "tbc",
    "T.B.C.",
    "To be determined",
    "TO BE DETERMINED",
    "  To   Be   Determined. ",
    "To-be-determined",
    "To be announced",
    "To Be Announced!",
    "To be confirmed",
    "to.be.confirmed",
])
def test_unannounced_opponent_placeholders_are_invalid(synth, placeholder):
    fighters, roster = synth
    res = resolve_fighter(placeholder, "Lightweight", fighters, roster)
    assert res.status is ResolutionStatus.INVALID
    assert res.fighter_id is None
    assert res.prediction_fighter_id is None
    assert not res.can_predict
    assert res.candidates == ()
    assert "unannounced_placeholder" in res.evidence
    assert "not been announced" in res.reason.lower()

    fid, how = match_fighter(placeholder, "Lightweight", fighters, roster)
    assert fid is None
    assert "invalid" in how.lower()
    assert "not been announced" in how.lower()

    known = resolve_fighter("Islam Makhachev", "Lightweight", fighters, roster)
    ok, block = validate_bout_pair(known, res)
    assert not ok and block and "not been announced" in block.lower()


@pytest.mark.parametrize("name", [
    "Katba Silva",
    "Matbd Oliveira",
    "Otbc Mendes",
    "Tbd Fighter",
    "John Tba",
    "To Be Announced Jr.",
])
def test_legitimate_unknown_names_containing_placeholder_substrings_are_not_rejected(synth, name):
    """Exact normalized matching only: substring occurrences must still behave as genuine unknown fighters."""
    fighters, roster = synth
    res = resolve_fighter(name, "Lightweight", fighters, roster)
    assert res.status is ResolutionStatus.UNKNOWN
    assert res.fighter_id is None
    assert res.prediction_fighter_id == f"new_{normalize_name(name)}"
    assert res.can_predict


def test_18_both_fighters_resolving_to_same_id(synth):
    fighters, roster = synth
    r1 = resolve_fighter("Islam Makhachev", "Lightweight", fighters, roster)
    r2 = resolve_fighter("Islam Makhachev", "Lightweight", fighters, roster)
    ok, err = validate_bout_pair(r1, r2)
    assert not ok and err and "same fighter" in err.lower()

    # Identical unknown names also collide on neutral profile ID -> rejected
    u1 = resolve_fighter("Mystery Fighter", "Lightweight", fighters, roster)
    u2 = resolve_fighter("Mystery Fighter", "Lightweight", fighters, roster)
    ok_u, err_u = validate_bout_pair(u1, u2)
    assert not ok_u and err_u and "same fighter" in err_u.lower()

    # Manual selection forcing both ambiguous corners to the same candidate -> rejected
    a1 = resolve_fighter("Bruno Silva", "Lightweight", fighters, roster)
    a2 = resolve_fighter("Bruno Silva", "Lightweight", fighters, roster)
    m1, valid1 = apply_manual_selection(a1, "f_bruno_flw")
    m2, valid2 = apply_manual_selection(a2, "f_bruno_flw")
    assert valid1 and valid2 and m1.status is ResolutionStatus.MANUAL
    ok_m, err_m = validate_bout_pair(m1, m2)
    assert not ok_m and err_m and "same fighter" in err_m.lower()

    # Selecting the two distinct candidates succeeds
    m2_other, valid2_other = apply_manual_selection(a2, "f_bruno_mw")
    assert valid2_other
    ok_diff, err_diff = validate_bout_pair(m1, m2_other)
    assert ok_diff and err_diff is None


def test_19_stable_candidate_ordering_for_presentation(synth):
    fighters, roster = synth
    # Dan Triple: f_tri_1 (roster, 9 fights), f_tri_2 (roster, 3 fights), f_tri_3 (non-roster, 0 fights)
    res_fwd = resolve_fighter("Dan Triple", "Lightweight", fighters, roster)
    res_rev = resolve_fighter("Dan Triple", "Lightweight", fighters.iloc[::-1].reset_index(drop=True),
                              roster.iloc[::-1].reset_index(drop=True))
    expected_order = ["f_tri_1", "f_tri_2", "f_tri_3"]
    assert [c.fighter_id for c in res_fwd.candidates] == expected_order
    assert [c.fighter_id for c in res_rev.candidates] == expected_order
    # Ensure ordering is strictly presentation-only: status remains AMBIGUOUS (never auto-picks candidates[0])
    assert res_fwd.status is ResolutionStatus.AMBIGUOUS and res_fwd.fighter_id is None


def test_20_unrelated_identities_remain_distinct(synth):
    fighters, roster = synth
    # Lance Gibson vs Lance Gibson Jr. stay completely distinct
    sr = resolve_fighter("Lance Gibson", "Lightweight", fighters, roster)
    jr = resolve_fighter("Lance Gibson Jr.", "Lightweight", fighters, roster)
    jr_nodot = resolve_fighter("Lance Gibson Jr", "Lightweight", fighters, roster)
    assert sr.status is ResolutionStatus.EXACT and sr.fighter_id == "f_gibson_sr"
    assert jr.status is ResolutionStatus.EXACT and jr.fighter_id == "f_gibson_jr"
    assert jr_nodot.status is ResolutionStatus.EXACT and jr_nodot.fighter_id == "f_gibson_jr"

    # Similar spelling ("John Smith" vs "John Smyth") must NOT collapse
    smith = resolve_fighter("John Smith", "Welterweight", fighters, roster)
    smyth = resolve_fighter("John Smyth", "Welterweight", fighters, roster)
    assert smyth.status is ResolutionStatus.EXACT and smyth.fighter_id == "f_smyth"
    assert smith.status is ResolutionStatus.UNKNOWN and smith.fighter_id is None


def test_external_fighter_url_and_amb_placeholder_filtering(synth):
    fighters, roster = synth
    # External UFCStats URL disambiguates even an otherwise ambiguous Catch Weight matchup
    res_url = resolve_fighter(
        "Bruno Silva", "Catch Weight", fighters, roster,
        fighter_url="https://ufcstats.com/fighter-details/f_bruno_mw/",
    )
    assert res_url.status is ResolutionStatus.EXACT
    assert res_url.fighter_id == "f_bruno_mw"
    assert res_url.match_route == "external_url"

    # Historical fight-scoped 'amb_...' placeholders must never pollute upcoming resolution
    with_amb = pd.concat([
        fighters,
        make_synthetic_fighters([
            {"fighter_id": "amb_islammakhachev_fight99", "name": "Islam Makhachev", "synthetic": True},
        ]),
    ], ignore_index=True)
    res_islam = resolve_fighter("Islam Makhachev", "Lightweight", with_amb, roster)
    assert res_islam.status is ResolutionStatus.EXACT
    assert res_islam.fighter_id == "f_islam"
    assert len(res_islam.candidates) == 1


# ------------------------------------------------------------------ card & slot-key isolation unit tests
def test_card_slot_keys_isolated_across_reordering_events_and_replacements(synth):
    fighters, roster = synth
    ev_a = make_event_key("UFC_A", "UFC A", "2026-10-01")
    ev_b = make_event_key("UFC_B", "UFC B", "2026-10-08")
    assert ev_a != ev_b

    card_1 = pd.DataFrame([
        {"segment": "Main card", "weight_class": "Lightweight", "fighter_1": "Bruno Silva",
         "fighter_2": "Islam Makhachev", "notes": ""},
        {"segment": "Main card", "weight_class": "Catch Weight", "fighter_1": "Bruno Silva",
         "fighter_2": "Carlos Veteran", "notes": ""},
    ])
    card_1_reordered = card_1.iloc[[1, 0]].reset_index(drop=True)
    card_replaced = card_1.copy()
    card_replaced.loc[0, "fighter_2"] = "Zach Reese"

    keys_1 = make_bout_slot_keys(card_1, ev_a)
    keys_reordered = make_bout_slot_keys(card_1_reordered, ev_a)
    keys_other_event = make_bout_slot_keys(card_1, ev_b)
    keys_replaced = make_bout_slot_keys(card_replaced, ev_a)

    # Reordering card rows preserves exact bout slot keys
    assert keys_reordered[1] == keys_1[0]
    assert keys_reordered[0] == keys_1[1]
    # Different events get different keys
    assert set(k for pair in keys_1 for k in pair).isdisjoint(k for pair in keys_other_event for k in pair)
    # Replacing an opponent changes both corners' keys for that bout only
    assert keys_replaced[0] != keys_1[0]
    assert keys_replaced[1] == keys_1[1]

    # Applying an override to bout 0 stays attached to bout 0 after reordering, never leaks to bout 1 or replaced bout
    overrides = {keys_1[0][0]: "f_bruno_mw"}
    bouts_reord, stale_reord = resolve_card(card_1_reordered, fighters, roster, event_key=ev_a,
                                            manual_overrides=overrides)
    assert not stale_reord
    assert bouts_reord[0].res_1.status is ResolutionStatus.AMBIGUOUS  # Bruno vs Carlos stayed unresolved
    assert bouts_reord[1].res_1.status is ResolutionStatus.MANUAL     # Bruno vs Islam kept its selection
    assert bouts_reord[1].res_1.fighter_id == "f_bruno_mw"

    # Stale/removed candidate ID in overrides is rejected and reported as stale
    bouts_stale, stale_keys = resolve_card(card_1, fighters, roster, event_key=ev_a,
                                           manual_overrides={keys_1[0][0]: "f_removed_candidate"})
    assert keys_1[0][0] in stale_keys
    assert bouts_stale[0].res_1.status is ResolutionStatus.AMBIGUOUS
    assert bouts_stale[0].res_1.fighter_id is None


# ------------------------------------------------------------------ real dataset supplementary integration tests
def test_real_dataset_bruno_silva_ordering_invariance(predictor):
    """Reproduces the independently confirmed Bruno Silva defect across candidate reorderings."""
    f_fwd = predictor.fighters.reset_index(drop=True)
    f_rev = predictor.fighters.iloc[::-1].reset_index(drop=True)
    r_fwd = predictor.roster.reset_index(drop=True)
    r_rev = predictor.roster.iloc[::-1].reset_index(drop=True)

    # Flyweight -> uniquely inferred as Flyweight Bruno Silva (294aa73dbf37d281)
    flw_fwd = resolve_fighter("Bruno Silva", "Flyweight", f_fwd, r_fwd)
    flw_rev = resolve_fighter("Bruno Silva", "Flyweight", f_rev, r_rev)
    assert flw_fwd == flw_rev
    assert flw_fwd.status is ResolutionStatus.INFERRED
    assert flw_fwd.fighter_id == "294aa73dbf37d281"
    assert {c.fighter_id for c in flw_fwd.candidates} == {"294aa73dbf37d281", "12ebd7d157e91701"}

    # Middleweight -> uniquely inferred as Middleweight Bruno Silva (12ebd7d157e91701)
    mw_fwd = resolve_fighter("Bruno Silva", "Middleweight", f_fwd, r_fwd)
    mw_rev = resolve_fighter("Bruno Silva", "Middleweight", f_rev, r_rev)
    assert mw_fwd == mw_rev
    assert mw_fwd.status is ResolutionStatus.INFERRED
    assert mw_fwd.fighter_id == "12ebd7d157e91701"

    # Lightweight (equal distance: 125 vs 185 around 155) -> AMBIGUOUS and identical across reordering
    lw_fwd = resolve_fighter("Bruno Silva", "Lightweight", f_fwd, r_fwd)
    lw_rev = resolve_fighter("Bruno Silva", "Lightweight", f_rev, r_rev)
    assert lw_fwd == lw_rev
    assert lw_fwd.status is ResolutionStatus.AMBIGUOUS
    assert lw_fwd.fighter_id is None
    assert match_fighter("Bruno Silva", "Lightweight", f_fwd, r_fwd) == match_fighter(
        "Bruno Silva", "Lightweight", f_rev, r_rev
    )
    assert match_fighter("Bruno Silva", "Lightweight", f_fwd, r_fwd)[0] is None

    # Catch Weight -> AMBIGUOUS and identical across reordering
    cw_fwd = resolve_fighter("Bruno Silva", "Catch Weight", f_fwd, r_fwd)
    cw_rev = resolve_fighter("Bruno Silva", "Catch Weight", f_rev, r_rev)
    assert cw_fwd == cw_rev
    assert cw_fwd.status is ResolutionStatus.AMBIGUOUS
    assert cw_fwd.fighter_id is None
    assert match_fighter("Bruno Silva", "Catch Weight", f_fwd, r_fwd) == match_fighter(
        "Bruno Silva", "Catch Weight", f_rev, r_rev
    )
    assert match_fighter("Bruno Silva", "Catch Weight", f_fwd, r_fwd)[0] is None


def test_real_dataset_all_duplicate_groups_are_order_independent(predictor):
    """Every duplicate-name group in the real pinned dataset resolves identically under row reversal."""
    f_fwd = predictor.fighters.reset_index(drop=True)
    f_rev = predictor.fighters.iloc[::-1].reset_index(drop=True)
    r_fwd = predictor.roster.reset_index(drop=True)
    r_rev = predictor.roster.iloc[::-1].reset_index(drop=True)

    dups = f_fwd[f_fwd["name_norm"].duplicated(keep=False)]["name"].unique()
    assert len(dups) >= 1
    for name in dups:
        for wc in ("Flyweight", "Bantamweight", "Featherweight", "Lightweight",
                   "Welterweight", "Middleweight", "Light Heavyweight", "Heavyweight", "Catch Weight"):
            a = resolve_fighter(name, wc, f_fwd, r_fwd)
            b = resolve_fighter(name, wc, f_rev, r_rev)
            assert a == b, (name, wc)
            assert match_fighter(name, wc, f_fwd, r_fwd) == match_fighter(name, wc, f_rev, r_rev)


# ------------------------------------------------------------------ upcoming curated alias regressions (Ferreira)
def _ferreira_synthetic_fixtures():
    fighters = make_synthetic_fighters([
        {"fighter_id": "f_diego_ferreira", "name": "Diego Ferreira", "tott_weight_lbs": 155.0},
        {"fighter_id": "f_cezar_ferreira", "name": "Cezar Ferreira", "tott_weight_lbs": 185.0},
        {"fighter_id": "f_brunno_ferreira", "name": "Brunno Ferreira", "tott_weight_lbs": 185.0},
        {"fighter_id": "f_alexandre_ferreira", "name": "Alexandre Ferreira", "tott_weight_lbs": 205.0},
        # Known zero-history Ferreira (in fighters table, absent from active roster)
        {"fighter_id": "f_erisson_ferreira", "name": "Erisson Ferreira", "tott_weight_lbs": 125.0},
        {"fighter_id": "f_marquel_mederos", "name": "MarQuel Mederos", "tott_weight_lbs": 155.0},
    ])
    roster = make_synthetic_roster([
        {"fighter_id": "f_diego_ferreira", "name": "Diego Ferreira", "last_weight_class": "Lightweight",
         "n_fights": 18, "last_fight": "2026-08-08", "display_name": "Diego Ferreira"},
        {"fighter_id": "f_cezar_ferreira", "name": "Cezar Ferreira", "last_weight_class": "Middleweight",
         "n_fights": 15, "last_fight": "2019-07-13", "display_name": "Cezar Ferreira"},
        {"fighter_id": "f_brunno_ferreira", "name": "Brunno Ferreira", "last_weight_class": "Middleweight",
         "n_fights": 11, "last_fight": "2026-09-19", "display_name": "Brunno Ferreira"},
        {"fighter_id": "f_alexandre_ferreira", "name": "Alexandre Ferreira", "last_weight_class": "Light Heavyweight",
         "n_fights": 1, "last_fight": "2010-11-13", "display_name": "Alexandre Ferreira"},
        {"fighter_id": "f_marquel_mederos", "name": "MarQuel Mederos", "last_weight_class": "Lightweight",
         "n_fights": 5, "last_fight": "2026-06-01", "display_name": "MarQuel Mederos"},
    ])
    return fighters, roster


def test_upcoming_alias_stays_in_identity_layer_not_build_dataset():
    """Curated upcoming aliases must not alter historical build_dataset.NAME_ALIASES."""
    from src.build_dataset import NAME_ALIASES
    from src.identity import DEFAULT_NAME_ALIASES, UPCOMING_NAME_ALIASES

    assert "Carlos Diego Ferreira" not in NAME_ALIASES
    assert UPCOMING_NAME_ALIASES["Carlos Diego Ferreira"] == "Diego Ferreira"
    assert DEFAULT_NAME_ALIASES["Carlos Diego Ferreira"] == "Diego Ferreira"
    for k, v in NAME_ALIASES.items():
        assert DEFAULT_NAME_ALIASES[k] == v


@pytest.mark.parametrize("variant", [
    "Carlos Diego Ferreira",
    "carlos diego ferreira",
    "CARLOS DIEGO FERREIRA",
    "  Carlos   Diego   Ferreira  ",
    "Carlos-Diego Ferreira",
    "Carlos Diego Ferreira.",
    "Cárlos Diégo Ferreira",
])
def test_carlos_diego_ferreira_alias_and_variants_synthetic(variant):
    fighters, roster = _ferreira_synthetic_fixtures()
    res = resolve_fighter(variant, "Lightweight", fighters, roster)
    assert res.status is ResolutionStatus.ALIAS
    assert res.fighter_id == "f_diego_ferreira"
    assert res.prediction_fighter_id == "f_diego_ferreira"
    assert res.display_name == "Diego Ferreira"
    assert res.match_route == "alias"
    assert "alias_match:Carlos Diego Ferreira->Diego Ferreira" in res.evidence
    assert "alias" in res.reason.lower() and "Diego Ferreira" in res.reason
    assert res.resolved_candidate is not None
    assert res.resolved_candidate.n_fights == 18
    assert match_fighter(variant, "Lightweight", fighters, roster) == ("f_diego_ferreira", "matched")


@pytest.mark.parametrize("exact_name", [
    "Diego Ferreira",
    "diego ferreira",
    "  Diego   Ferreira ",
])
def test_diego_ferreira_exact_matching_preserved(exact_name):
    fighters, roster = _ferreira_synthetic_fixtures()
    res = resolve_fighter(exact_name, "Lightweight", fighters, roster)
    assert res.status is ResolutionStatus.EXACT
    assert res.fighter_id == "f_diego_ferreira"
    assert res.match_route == "exact"
    assert "exact_name_match" in res.evidence
    assert match_fighter(exact_name, "Lightweight", fighters, roster) == ("f_diego_ferreira", "matched")


@pytest.mark.parametrize("unknown_name", [
    "Carlos Ferreira",
    "Marcos Diego Ferreira",
    "Paulo Ferreira",
    "Diego Carlos Ferreira",
    "Carlos Diego Silva",
    "Carlos Diego Ferreira Jr.",
    "Zzyzx Notarealfighter",
])
def test_unrelated_unknown_and_similar_ferreira_names_remain_unknown(unknown_name):
    """No fuzzy matching or general first-name stripping: unrelated names stay unknown."""
    fighters, roster = _ferreira_synthetic_fixtures()
    res = resolve_fighter(unknown_name, "Lightweight", fighters, roster)
    assert res.status is ResolutionStatus.UNKNOWN
    assert res.fighter_id is None
    assert res.prediction_fighter_id == f"new_{normalize_name(unknown_name)}"
    assert res.is_unknown_external
    assert res.candidates == ()


def test_unrelated_ferreira_fighters_remain_distinct_synthetic():
    fighters, roster = _ferreira_synthetic_fixtures()
    expected = [
        ("Cezar Ferreira", "Middleweight", "f_cezar_ferreira", False),
        ("Brunno Ferreira", "Middleweight", "f_brunno_ferreira", False),
        ("Alexandre Ferreira", "Light Heavyweight", "f_alexandre_ferreira", False),
        ("Erisson Ferreira", "Flyweight", "f_erisson_ferreira", True),
    ]
    for name, wc, exp_id, exp_zero in expected:
        res = resolve_fighter(name, wc, fighters, roster)
        assert res.status is ResolutionStatus.EXACT
        assert res.fighter_id == exp_id
        assert res.is_known_zero_history is exp_zero


def test_exact_roster_name_takes_precedence_over_curated_alias():
    """If a literal 'Carlos Diego Ferreira' exists in fighters, exact matching wins over the alias."""
    base_f, base_r = _ferreira_synthetic_fixtures()
    fighters = pd.concat([
        base_f,
        make_synthetic_fighters([
            {"fighter_id": "f_literal_cdf", "name": "Carlos Diego Ferreira", "tott_weight_lbs": 170.0},
        ]),
    ], ignore_index=True)
    roster = pd.concat([
        base_r,
        make_synthetic_roster([
            {"fighter_id": "f_literal_cdf", "name": "Carlos Diego Ferreira", "last_weight_class": "Welterweight",
             "n_fights": 2, "last_fight": "2026-01-01", "display_name": "Carlos Diego Ferreira"},
        ]),
    ], ignore_index=True)

    res = resolve_fighter("Carlos Diego Ferreira", "Lightweight", fighters, roster)
    assert res.status is ResolutionStatus.EXACT
    assert res.fighter_id == "f_literal_cdf"
    assert res.match_route == "exact"
    assert "exact_name_match" in res.evidence

    # Diego Ferreira still resolves cleanly to its own ID.
    res_df = resolve_fighter("Diego Ferreira", "Lightweight", fighters, roster)
    assert res_df.status is ResolutionStatus.EXACT
    assert res_df.fighter_id == "f_diego_ferreira"


def test_ambiguous_alias_target_handled_safely_and_order_independently():
    """If an alias target matches multiple fighters, conservative disambiguation applies."""
    # Two same-division Diego Ferreiras -> must remain AMBIGUOUS regardless of row order.
    same_div_f = make_synthetic_fighters([
        {"fighter_id": "f_df_1", "name": "Diego Ferreira", "tott_weight_lbs": 155.0},
        {"fighter_id": "f_df_2", "name": "Diego Ferreira", "tott_weight_lbs": 155.0},
    ])
    same_div_r = make_synthetic_roster([
        {"fighter_id": "f_df_1", "name": "Diego Ferreira", "last_weight_class": "Lightweight",
         "n_fights": 18, "last_fight": "2026-08-08", "display_name": "Diego Ferreira (Lightweight, last 2026)"},
        {"fighter_id": "f_df_2", "name": "Diego Ferreira", "last_weight_class": "Lightweight",
         "n_fights": 3, "last_fight": "2024-05-01", "display_name": "Diego Ferreira (Lightweight, last 2024)"},
    ])

    fwd = resolve_fighter("Carlos Diego Ferreira", "Lightweight", same_div_f, same_div_r)
    rev = resolve_fighter(
        "Carlos Diego Ferreira", "Lightweight",
        same_div_f.iloc[::-1].reset_index(drop=True),
        same_div_r.iloc[::-1].reset_index(drop=True),
    )
    assert fwd == rev
    assert fwd.status is ResolutionStatus.AMBIGUOUS
    assert fwd.fighter_id is None
    assert fwd.prediction_fighter_id is None
    assert not fwd.can_predict
    assert fwd.match_route == "alias"
    assert "alias_match:Carlos Diego Ferreira->Diego Ferreira" in fwd.evidence
    assert {c.fighter_id for c in fwd.candidates} == {"f_df_1", "f_df_2"}
    assert match_fighter("Carlos Diego Ferreira", "Lightweight", same_div_f, same_div_r)[0] is None

    # Distinct divisions (Lightweight vs Heavyweight): Catch Weight stays AMBIGUOUS; Lightweight is INFERRED with alternatives.
    split_f = make_synthetic_fighters([
        {"fighter_id": "f_df_lw", "name": "Diego Ferreira", "tott_weight_lbs": 155.0},
        {"fighter_id": "f_df_hw", "name": "Diego Ferreira", "tott_weight_lbs": 240.0},
    ])
    split_r = make_synthetic_roster([
        {"fighter_id": "f_df_lw", "name": "Diego Ferreira", "last_weight_class": "Lightweight",
         "n_fights": 18, "last_fight": "2026-08-08", "display_name": "Diego Ferreira (Lightweight, last 2026)"},
        {"fighter_id": "f_df_hw", "name": "Diego Ferreira", "last_weight_class": "Heavyweight",
         "n_fights": 4, "last_fight": "2025-01-01", "display_name": "Diego Ferreira (Heavyweight, last 2025)"},
    ])
    cw = resolve_fighter("Carlos Diego Ferreira", "Catch Weight", split_f, split_r)
    assert cw.status is ResolutionStatus.AMBIGUOUS and cw.fighter_id is None
    lw = resolve_fighter("Carlos Diego Ferreira", "Lightweight", split_f, split_r)
    assert lw.status is ResolutionStatus.INFERRED
    assert lw.fighter_id == "f_df_lw"
    assert lw.has_alternatives
    assert {c.fighter_id for c in lw.candidates} == {"f_df_lw", "f_df_hw"}


def test_real_dataset_carlos_diego_ferreira_resolution_profile_and_distinct_ferreiras(predictor):
    """Real-dataset integration test deriving expected IDs, prior fights, and predictions dynamically."""
    diego_id = predictor.resolve("Diego Ferreira")
    mederos_id = predictor.resolve("MarQuel Mederos")
    diego_prior = int(predictor.profile_row(diego_id)["n_fights"].iloc[0])
    mederos_prior = int(predictor.profile_row(mederos_id)["n_fights"].iloc[0])
    assert diego_prior > 0 and mederos_prior > 0

    # Alias resolves Carlos Diego Ferreira -> Diego Ferreira with full historical profile.
    res_alias = resolve_fighter("Carlos Diego Ferreira", "Lightweight", predictor.fighters, predictor.roster)
    assert res_alias.status is ResolutionStatus.ALIAS
    assert res_alias.fighter_id == diego_id
    assert res_alias.prediction_fighter_id == diego_id
    assert res_alias.display_name == "Diego Ferreira"
    assert res_alias.match_route == "alias"
    assert "alias_match:Carlos Diego Ferreira->Diego Ferreira" in res_alias.evidence
    assert res_alias.resolved_candidate is not None
    assert res_alias.resolved_candidate.n_fights == diego_prior
    assert not res_alias.is_unknown_external
    assert not res_alias.is_known_zero_history

    # Exact Diego Ferreira matching remains intact.
    res_exact = resolve_fighter("Diego Ferreira", "Lightweight", predictor.fighters, predictor.roster)
    assert res_exact.status is ResolutionStatus.EXACT
    assert res_exact.fighter_id == diego_id
    assert res_exact.match_route == "exact"

    # Full-precision prediction equality against direct Predictor inference using the roster ID,
    # and distinct from a neutral-profile fallback prediction.
    pred_via_alias = predictor.predict_ids(
        res_alias.prediction_fighter_id, mederos_id,
        weight_class="Lightweight", scheduled_rounds=3, is_title=False,
    )
    pred_direct = predictor.predict_ids(
        diego_id, mederos_id,
        weight_class="Lightweight", scheduled_rounds=3, is_title=False,
    )
    pred_neutral = predictor.predict_ids(
        "new_carlosdiegoferreira", mederos_id,
        weight_class="Lightweight", scheduled_rounds=3, is_title=False,
    )
    assert pred_via_alias["a_prior_fights"] == diego_prior
    assert pred_via_alias["b_prior_fights"] == mederos_prior
    assert pred_via_alias["prob_a"] == pred_direct["prob_a"]
    assert pred_via_alias["prob_b"] == pred_direct["prob_b"]
    assert pred_via_alias["method"] == pred_direct["method"]
    assert pred_via_alias["prob_a"] != pred_neutral["prob_a"]

    # Unrelated real Ferreira fighters in UFCStats stay distinct (including known zero-history Erisson Ferreira).
    ferreiras = predictor.fighters[predictor.fighters["name"].str.contains("ferreira", case=False, na=False)]
    other_names = [n for n in ferreiras["name"].unique() if n != "Diego Ferreira"]
    assert len(other_names) >= 1
    for other_name in other_names:
        res_other = resolve_fighter(other_name, "Lightweight", predictor.fighters, predictor.roster)
        assert res_other.status is ResolutionStatus.EXACT
        assert res_other.fighter_id != diego_id
    erisson_rows = ferreiras[ferreiras["name"] == "Erisson Ferreira"]
    if not erisson_rows.empty:
        res_erisson = resolve_fighter("Erisson Ferreira", "Flyweight", predictor.fighters, predictor.roster)
        assert res_erisson.status is ResolutionStatus.EXACT
        assert res_erisson.fighter_id == str(erisson_rows["fighter_id"].iloc[0])
        assert res_erisson.fighter_id != diego_id
        if res_erisson.fighter_id not in set(predictor.roster["fighter_id"].astype(str)):
            assert res_erisson.is_known_zero_history and not res_erisson.is_unknown_external
