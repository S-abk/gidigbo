"""M3: offline Streamlit AppTest integration tests for deterministic fighter identity
resolution, manual candidate selection, inferred-identity correction, session-state
isolation, duplicate-identity prevention, M1 bout-context preservation, unknown/zero-
history behaviour, and optional missing-method-model degradation.

Never calls live Wikipedia services. Verifies stored fighter IDs and unrounded
numerical predictions against fresh Predictor calls.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit.testing.v1")
import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 240
TOL = 1e-12
METHODS = ("KO/TKO", "SUB", "DEC")

BRUNO_FLW_ID = "294aa73dbf37d281"
BRUNO_MW_ID = "12ebd7d157e91701"
ZERO_HISTORY_NAME = "Tom Aaron"
ZERO_HISTORY_ID = "93fe7332d16c6ad9"


# ------------------------------------------------------------------ helpers
def click(at: AppTest, label: str) -> AppTest:
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception, at.exception
    return at


def card_df(at: AppTest) -> pd.DataFrame:
    return pd.concat([d.value for d in at.dataframe if "KO / Sub / Dec" in d.value.columns]).reset_index(drop=True)


def bout_state(at: AppTest, index: int) -> dict:
    return at.session_state["card_state"]["bouts"][index]


def make_events(specs: list[tuple[str, str, int]]) -> pd.DataFrame:
    today = dt.date.today()
    return pd.DataFrame([
        {"event": title, "page": page, "date": today + dt.timedelta(days=offset)}
        for title, page, offset in specs
    ])


def make_card(rows: list[tuple[str, str, str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame([
        {"segment": seg, "weight_class": wc, "fighter_1": f1, "fighter_2": f2, "notes": notes}
        for seg, wc, f1, f2, notes in rows
    ])


def assert_bout_matches_predictor(at: AppTest, predictor, idx: int, fid_a: str, fid_b: str,
                                  wc: str, rounds: int, is_title: bool) -> dict:
    st_bout = bout_state(at, idx)
    row = card_df(at).loc[idx]
    exp = predictor.predict_ids(fid_a, fid_b, weight_class=wc, scheduled_rounds=rounds, is_title=is_title)

    assert st_bout["predictable"] is True
    assert st_bout["id_1"] == fid_a
    assert st_bout["id_2"] == fid_b
    assert st_bout["prob_a"] == pytest.approx(exp["prob_a"], abs=TOL)
    assert st_bout["prob_b"] == pytest.approx(exp["prob_b"], abs=TOL)
    assert row["F1 win"] == pytest.approx(exp["prob_a"], abs=TOL)
    assert row["F2 win"] == pytest.approx(exp["prob_b"], abs=TOL)

    if exp["method"] is None:
        assert st_bout["method_overall"] is None
        assert row["KO / Sub / Dec"] == "—"
        assert row["Most likely result"] == "—"
    else:
        for m in METHODS:
            assert st_bout["method_overall"][m] == pytest.approx(exp["method"]["overall"][m], abs=TOL)
        exp_str = " / ".join(f"{exp['method']['overall'][m]:.0%}" for m in METHODS)
        assert row["KO / Sub / Dec"] == exp_str
    return exp


@pytest.fixture
def launch_card(monkeypatch):
    """Launch AppTest with offline event/card mocks; clears Streamlit data cache per call."""
    import src.upcoming as upcoming

    def _launch(events_df: pd.DataFrame, cards_by_page: dict[str, pd.DataFrame]) -> AppTest:
        st.cache_data.clear()
        monkeypatch.setattr(upcoming, "fetch_scheduled_events", lambda today=None: events_df.copy())
        monkeypatch.setattr(upcoming, "fetch_fight_card", lambda page: cards_by_page[page].copy())
        at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
        assert not at.exception, at.exception
        return click(at, "Load upcoming events")

    yield _launch
    st.cache_data.clear()


# ------------------------------------------------------------------ 1-7: ambiguous withholding, manual selection, reruns, change & clear
def test_ambiguous_withheld_manual_selection_change_rerun_and_clear(launch_card, predictor):
    events = make_events([("UFC M3 Night", "UFC_M3_Night", 14)])
    card = make_card([
        ("Main card", "Lightweight", "Bruno Silva", "Charles Oliveira", "For the UFC Championship."),
        ("Main card", "Featherweight", "Andre Fili", "Kai Kamaka III", ""),
    ])
    at = launch_card(events, {"UFC_M3_Night": card})

    # 1. Ambiguous bout appears without prediction; no auto-selection of first candidate
    b0 = bout_state(at, 0)
    assert b0["predictable"] is False
    assert b0["status_1"] == "ambiguous"
    assert b0["id_1"] is None
    assert b0["prob_a"] is None and b0["prob_b"] is None
    rows = card_df(at)
    assert pd.isna(rows.loc[0, "F1 win"]) and pd.isna(rows.loc[0, "F2 win"])
    assert rows.loc[0, "KO / Sub / Dec"] == "—"
    assert any("ambiguous fighter" in w.value.lower() for w in at.warning)

    sk1 = b0["slot_key_1"]
    wkey = f"id_pick_{sk1}"
    assert at.selectbox(key=wkey).value == ""  # does not auto-select first candidate

    # 2. Unaffected resolved bout (with alias Kai Kamaka III -> Kai Kamaka) still predicts accurately
    fili_id = predictor.resolve("Andre Fili")
    kai_id = predictor.resolve("Kai Kamaka")
    assert bout_state(at, 1)["status_2"] == "alias"
    assert_bout_matches_predictor(at, predictor, 1, fili_id, kai_id, "Featherweight", 3, False)

    # Ambiguous bout is NOT in Open-in-Predict selector yet (only bout 1 is openable)
    assert list(at.selectbox(key="card_bout").options) == ["Andre Fili vs. Kai Kamaka III"]

    # 3. Explicit manual selection -> Flyweight Bruno Silva reaches prediction engine
    oliv_id = predictor.resolve("Charles Oliveira")
    at.selectbox(key=wkey).select(BRUNO_FLW_ID).run()
    assert not at.exception, at.exception
    assert bout_state(at, 0)["status_1"] == "manual"
    exp_flw = assert_bout_matches_predictor(at, predictor, 0, BRUNO_FLW_ID, oliv_id, "Lightweight", 5, True)
    assert any("Bruno Silva (Flyweight" in lbl for lbl in at.selectbox(key="card_bout").options)

    # 4. Manual selection survives ordinary reruns
    at.run()
    at.run()
    assert not at.exception, at.exception
    assert at.selectbox(key=wkey).value == BRUNO_FLW_ID
    assert_bout_matches_predictor(at, predictor, 0, BRUNO_FLW_ID, oliv_id, "Lightweight", 5, True)

    # 5. Changing manual selection -> Middleweight Bruno Silva produces distinct numerical prediction
    at.selectbox(key=wkey).select(BRUNO_MW_ID).run()
    assert not at.exception, at.exception
    exp_mw = assert_bout_matches_predictor(at, predictor, 0, BRUNO_MW_ID, oliv_id, "Lightweight", 5, True)
    assert exp_mw["prob_a"] != pytest.approx(exp_flw["prob_a"], abs=1e-4)

    # 6. M1 scheduled context (Lightweight, 5 rds, title=True) preserved when opening resolved bout in Predict tab
    at.selectbox(key="card_bout").select_index(0).run()
    click(at, "Open in Predict tab")
    res = at.session_state["result"]
    assert res["fighter_a"]["fighter_id"] == BRUNO_MW_ID
    assert res["fighter_b"]["fighter_id"] == oliv_id
    ctx = res["method"]["context"]
    assert (ctx["weight_class"], ctx["scheduled_rounds"], ctx["is_title"]) == ("Lightweight", 5, True)
    detail_exp = predictor.predict_fight(res["fighter_a"]["display_name"], res["fighter_b"]["display_name"],
                                         explain=False, weight_class="Lightweight", scheduled_rounds=5, is_title=True)
    assert res["prob_a"] == pytest.approx(detail_exp["prob_a"], abs=TOL)
    assert res["prob_a"] == pytest.approx(exp_mw["prob_a"], abs=TOL)
    assert len(res["method"]["rounds"]["by_round"]) == 5

    # 7. Clearing manual selection via Clear button withholds prediction again
    at.button(key=f"id_clear_{sk1}").click().run()
    assert not at.exception, at.exception
    b0_cleared = bout_state(at, 0)
    assert b0_cleared["predictable"] is False
    assert b0_cleared["status_1"] == "ambiguous"
    assert b0_cleared["id_1"] is None
    assert pd.isna(card_df(at).loc[0, "F1 win"])
    assert at.selectbox(key=wkey).value == ""
    assert list(at.selectbox(key="card_bout").options) == ["Andre Fili vs. Kai Kamaka III"]


# ------------------------------------------------------------------ 8: inferred identity correction
def test_inferred_identity_warning_override_and_reset(launch_card, predictor):
    events = make_events([("UFC Inferred", "UFC_Inferred", 10)])
    card = make_card([
        ("Main card", "Flyweight", "Bruno Silva", "Max Holloway", ""),
    ])
    at = launch_card(events, {"UFC_Inferred": card})

    holloway_id = predictor.resolve("Max Holloway")
    b0 = bout_state(at, 0)
    assert b0["status_1"] == "inferred"
    assert any("inferred" in info.value.lower() for info in at.info)
    exp_auto = assert_bout_matches_predictor(at, predictor, 0, BRUNO_FLW_ID, holloway_id, "Flyweight", 5, False)

    # Override inferred Flyweight Bruno Silva to Middleweight Bruno Silva
    sk1 = b0["slot_key_1"]
    wkey = f"id_pick_{sk1}"
    assert at.selectbox(key=wkey).value == ""
    at.selectbox(key=wkey).select(BRUNO_MW_ID).run()
    assert not at.exception, at.exception
    assert bout_state(at, 0)["status_1"] == "manual"
    exp_manual = assert_bout_matches_predictor(at, predictor, 0, BRUNO_MW_ID, holloway_id, "Flyweight", 5, False)
    assert exp_manual["prob_a"] != pytest.approx(exp_auto["prob_a"], abs=1e-4)

    # Reset back to auto-inferred by selecting ""
    at.selectbox(key=wkey).select("").run()
    assert not at.exception, at.exception
    assert bout_state(at, 0)["status_1"] == "inferred"
    assert_bout_matches_predictor(at, predictor, 0, BRUNO_FLW_ID, holloway_id, "Flyweight", 5, False)


# ------------------------------------------------------------------ 9-10: event-switch, replacement, reordering & stale eviction
def test_session_state_isolation_events_replacements_reordering_and_stale_candidates(launch_card, predictor):
    events = make_events([
        ("UFC Event A", "UFC_Event_A", 14),
        ("UFC Event B", "UFC_Event_B", 21),
    ])
    card_a_initial = make_card([
        ("Main card", "Lightweight", "Bruno Silva", "Max Holloway", ""),
        ("Main card", "Catch Weight", "Bruno Silva", "Andre Fili", ""),
    ])
    card_b = make_card([
        ("Main card", "Lightweight", "Bruno Silva", "Max Holloway", ""),
    ])
    cards = {"UFC_Event_A": card_a_initial, "UFC_Event_B": card_b}
    at = launch_card(events, cards)

    holloway_id = predictor.resolve("Max Holloway")
    sk_a0 = bout_state(at, 0)["slot_key_1"]
    sk_a1 = bout_state(at, 1)["slot_key_1"]

    # Resolve bout 0 on Event A (Bruno Silva vs Max Holloway) to Middleweight Bruno Silva; leave bout 1 unresolved
    at.selectbox(key=f"id_pick_{sk_a0}").select(BRUNO_MW_ID).run()
    assert_bout_matches_predictor(at, predictor, 0, BRUNO_MW_ID, holloway_id, "Lightweight", 5, False)
    assert bout_state(at, 1)["predictable"] is False

    # 1. Event-switch isolation: Event B has identical bout text but MUST NOT inherit Event A's selection
    at.selectbox(key="card_event").select(1).run()
    assert not at.exception, at.exception
    b_ev_b = bout_state(at, 0)
    assert b_ev_b["predictable"] is False
    assert b_ev_b["status_1"] == "ambiguous"
    assert b_ev_b["slot_key_1"] != sk_a0
    assert at.selectbox(key=f"id_pick_{b_ev_b['slot_key_1']}").value == ""

    # Switch back to Event A: Event A's selection is preserved
    at.selectbox(key="card_event").select(0).run()
    assert bout_state(at, 0)["id_1"] == BRUNO_MW_ID

    # 2. Card-row reordering isolation: reverse bout rows and Refresh -> selection follows its bout, not row index
    cards["UFC_Event_A"] = card_a_initial.iloc[[1, 0]].reset_index(drop=True)
    click(at, "Refresh")
    assert bout_state(at, 0)["fighter_2"] == "Andre Fili"
    assert bout_state(at, 0)["predictable"] is False
    assert bout_state(at, 0)["slot_key_1"] == sk_a1
    assert bout_state(at, 1)["fighter_2"] == "Max Holloway"
    assert bout_state(at, 1)["status_1"] == "manual"
    assert bout_state(at, 1)["slot_key_1"] == sk_a0
    assert_bout_matches_predictor(at, predictor, 1, BRUNO_MW_ID, holloway_id, "Lightweight", 3, False)

    # 3. Replacement opponent invalidation: replace Max Holloway with Charles Oliveira -> must NOT inherit old selection
    cards["UFC_Event_A"] = make_card([
        ("Main card", "Lightweight", "Bruno Silva", "Charles Oliveira", ""),
    ])
    click(at, "Refresh")
    b_rep = bout_state(at, 0)
    assert b_rep["slot_key_1"] != sk_a0
    assert b_rep["predictable"] is False
    assert b_rep["status_1"] == "ambiguous"
    assert b_rep["id_1"] is None

    # 4. Stale / removed candidate in session state is evicted and never stays selected
    sk_rep = b_rep["slot_key_1"]
    at.session_state["card_identity_overrides"][sk_rep] = "removed_fighter_id_xyz"
    at.run()
    assert not at.exception, at.exception
    assert sk_rep not in at.session_state["card_identity_overrides"]
    assert sk_rep in at.session_state["card_state"]["stale_keys_cleared"]
    assert bout_state(at, 0)["predictable"] is False
    assert bout_state(at, 0)["id_1"] is None
    assert at.selectbox(key=f"id_pick_{sk_rep}").value == ""


# ------------------------------------------------------------------ 11: duplicate identity & invalid name prevention
def test_duplicate_identity_and_invalid_bout_rejected_without_breaking_card(launch_card, predictor):
    events = make_events([("UFC Guardrails", "UFC_Guardrails", 12)])
    card = make_card([
        ("Main card", "Lightweight", "Bruno Silva", "Bruno Silva", ""),
        ("Main card", "Lightweight", "Islam Makhachev", "Islam Makhachev", ""),
        ("Preliminary card", "Lightweight", "", "Andre Fili", ""),
        ("Preliminary card", "Featherweight", "Max Holloway", "Andre Fili", ""),
    ])
    at = launch_card(events, {"UFC_Guardrails": card})

    # Exact duplicate (bout 1) and invalid empty name (bout 2) are withheld without crashing
    assert bout_state(at, 1)["predictable"] is False
    assert "same fighter" in bout_state(at, 1)["block_reason"].lower()
    assert bout_state(at, 2)["predictable"] is False
    assert bout_state(at, 2)["status_1"] == "invalid"
    assert any("withheld" in e.value.lower() for e in at.error)

    # Unaffected bout 3 still predicts normally and is openable
    hol_id, fili_id = predictor.resolve("Max Holloway"), predictor.resolve("Andre Fili")
    assert_bout_matches_predictor(at, predictor, 3, hol_id, fili_id, "Featherweight", 3, False)
    assert list(at.selectbox(key="card_bout").options) == ["Max Holloway vs. Andre Fili"]

    # Manually assigning BOTH corners of bout 0 to the same Bruno Silva is rejected
    b0 = bout_state(at, 0)
    at.selectbox(key=f"id_pick_{b0['slot_key_1']}").select(BRUNO_FLW_ID).run()
    at.selectbox(key=f"id_pick_{b0['slot_key_2']}").select(BRUNO_FLW_ID).run()
    assert not at.exception, at.exception
    assert bout_state(at, 0)["predictable"] is False
    assert "same fighter" in bout_state(at, 0)["block_reason"].lower()
    assert pd.isna(card_df(at).loc[0, "F1 win"])
    assert list(at.selectbox(key="card_bout").options) == ["Max Holloway vs. Andre Fili"]

    # Assigning distinct Bruno Silvas succeeds and matches Predictor
    at.selectbox(key=f"id_pick_{b0['slot_key_2']}").select(BRUNO_MW_ID).run()
    assert not at.exception, at.exception
    assert_bout_matches_predictor(at, predictor, 0, BRUNO_FLW_ID, BRUNO_MW_ID, "Lightweight", 5, False)
    assert len(at.selectbox(key="card_bout").options) == 2
    assert any("Bruno Silva (Flyweight" in lbl and "Bruno Silva (Middleweight" in lbl
               for lbl in at.selectbox(key="card_bout").options)


# ------------------------------------------------------------------ 12: unknown external vs known zero-history
def test_unknown_external_and_known_zero_history_fighters_safe_and_distinct(launch_card, predictor):
    events = make_events([("UFC Newcomers", "UFC_Newcomers", 7)])
    card = make_card([
        ("Main card", "Lightweight", "Zzyzx Notarealfighter", "Andre Fili", ""),
        ("Main card", "Lightweight", ZERO_HISTORY_NAME, "Max Holloway", ""),
        ("Preliminary card", "Featherweight", "Andre Fili", "Max Holloway", ""),
    ])
    at = launch_card(events, {"UFC_Newcomers": card})

    fili_id, hol_id = predictor.resolve("Andre Fili"), predictor.resolve("Max Holloway")

    # Bout 0: unknown external fighter -> neutral profile, never called a confirmed UFC debut, not openable
    b0 = bout_state(at, 0)
    assert b0["status_1"] == "unknown"
    assert b0["display_1"] is None
    assert_bout_matches_predictor(at, predictor, 0, "new_zzyzxnotarealfighter", fili_id, "Lightweight", 5, False)
    note_0 = card_df(at).loc[0, "Notes"].lower()
    assert "not in ufcstats data" in note_0 and "ufc debut" not in note_0

    # Bout 1: known zero-history fighter in fighters table (not in roster) -> real ID, distinct note, not openable
    b1 = bout_state(at, 1)
    assert b1["status_1"] == "exact"
    assert b1["display_1"] is None
    assert_bout_matches_predictor(at, predictor, 1, ZERO_HISTORY_ID, hol_id, "Lightweight", 3, False)
    note_1 = card_df(at).loc[1, "Notes"].lower()
    assert "0 prior ufc fights" in note_1 and "not in ufcstats" not in note_1

    # Only bout 2 (both on active roster) is openable -> no crash on unsupported detail paths
    assert list(at.selectbox(key="card_bout").options) == ["Andre Fili vs. Max Holloway"]


# ------------------------------------------------------------------ 13: missing optional method model
def test_ambiguous_resolution_degrades_gracefully_without_method_model(launch_card, predictor, monkeypatch):
    import src.predict as sp

    original_init = sp.Predictor.__init__

    def init_without_method(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.method_model = None

    events = make_events([("UFC No Method", "UFC_No_Method", 5)])
    card = make_card([
        ("Main card", "Lightweight", "Bruno Silva", "Charles Oliveira", ""),
        ("Main card", "Featherweight", "Andre Fili", "Max Holloway", ""),
    ])

    st.cache_resource.clear()
    monkeypatch.setattr(sp.Predictor, "__init__", init_without_method)
    try:
        at = launch_card(events, {"UFC_No_Method": card})
        assert bout_state(at, 0)["predictable"] is False
        assert card_df(at).loc[1, "KO / Sub / Dec"] == "—"
        assert pd.notna(card_df(at).loc[1, "F1 win"])

        sk1 = bout_state(at, 0)["slot_key_1"]
        at.selectbox(key=f"id_pick_{sk1}").select(BRUNO_MW_ID).run()
        assert not at.exception, at.exception

        b0 = bout_state(at, 0)
        oliv_id = predictor.resolve("Charles Oliveira")
        exp = predictor.predict_ids(BRUNO_MW_ID, oliv_id, weight_class="Lightweight", scheduled_rounds=5)
        assert b0["predictable"] is True
        assert b0["id_1"] == BRUNO_MW_ID
        assert b0["prob_a"] == pytest.approx(exp["prob_a"], abs=TOL)
        assert b0["method_overall"] is None
        assert card_df(at).loc[0, "KO / Sub / Dec"] == "—"
        assert card_df(at).loc[0, "Most likely result"] == "—"

        at.selectbox(key="card_bout").select(0).run()
        click(at, "Open in Predict tab")
        assert at.session_state["result"]["fighter_a"]["fighter_id"] == BRUNO_MW_ID
        assert at.session_state["result"]["method"] is None
    finally:
        st.cache_resource.clear()


# ------------------------------------------------------------------ 14: Wikipedia parser -> UI placeholder regression
WIKI_PLACEHOLDER_CARD = """==Fight card==
{{MMAevent}}
{{MMAevent card|Main card}}
{{MMAevent bout
|Lightweight
|[[Islam Makhachev]]
|vs.
|TBD
|
|
|
|For the [[UFC Lightweight Championship]].
}}
{{MMAevent bout
|Welterweight
|[[Andre Fili]]
|vs.
|T.B.A.
|
|
|
|
}}
{{MMAevent bout
|Middleweight
|To be confirmed
|vs.
|[[Max Holloway]]
|
|
|
|
}}
{{MMAevent card|Preliminary card|header=no}}
{{MMAevent bout
|Featherweight
|[[Andre Fili]]
|vs.
|Zzyzx Notarealfighter
|
|
|
|
}}
{{MMAevent bout
|Lightweight
|[[Bruno Silva]]
|vs.
|[[Charles Oliveira]]
|
|
|
|
}}
{{MMAevent bout
|Featherweight
|[[Max Holloway]]
|vs.
|[[Andre Fili]]
|
|
|
|
}}
{{MMAevent end|notes=yes}}
"""


def test_wikipedia_parsed_card_withholds_placeholders_while_preserving_unknown_known_and_manual(
    launch_card, predictor
):
    """End-to-end offline Wikipedia wikitext -> parse_fight_card -> Streamlit UI test."""
    from src.upcoming import parse_fight_card

    parsed_card = parse_fight_card(WIKI_PLACEHOLDER_CARD)
    assert len(parsed_card) == 6
    events = make_events([("UFC Placeholder Card", "UFC_Placeholder_Card", 15)])
    at = launch_card(events, {"UFC_Placeholder_Card": parsed_card})

    rows = card_df(at)
    # Bouts 0, 1, 2 contain unannounced placeholders (TBD, T.B.A., To be confirmed)
    for idx, placeholder_side in ((0, "2"), (1, "2"), (2, "1")):
        b = bout_state(at, idx)
        assert b["predictable"] is False, idx
        assert b[f"status_{placeholder_side}"] == "invalid"
        assert b[f"id_{placeholder_side}"] is None
        assert b["prob_a"] is None and b["prob_b"] is None
        assert b["method_overall"] is None
        assert "not been announced" in (b["block_reason"] or "").lower()
        assert pd.isna(rows.loc[idx, "F1 win"]) and pd.isna(rows.loc[idx, "F2 win"])
        assert rows.loc[idx, "KO / Sub / Dec"] == "—"
        assert "not announced" in rows.loc[idx, "Most likely result"].lower()
        assert "not yet announced" in rows.loc[idx, "Notes"].lower()

    assert any("not been announced" in msg.value.lower() for msg in at.info)

    # Bout 3: genuine unknown external fighter retains neutral-profile prediction
    fili_id = predictor.resolve("Andre Fili")
    b3 = bout_state(at, 3)
    assert b3["status_2"] == "unknown"
    assert b3["display_2"] is None
    assert_bout_matches_predictor(at, predictor, 3, fili_id, "new_zzyzxnotarealfighter", "Featherweight", 3, False)

    # Bout 5: valid known matchup predicts normally and is the only initially openable bout
    hol_id = predictor.resolve("Max Holloway")
    assert_bout_matches_predictor(at, predictor, 5, hol_id, fili_id, "Featherweight", 3, False)
    assert list(at.selectbox(key="card_bout").options) == ["Max Holloway vs. Andre Fili"]

    # Bout 4: ambiguous Bruno Silva manual selection still works alongside withheld placeholder bouts
    oliv_id = predictor.resolve("Charles Oliveira")
    b4 = bout_state(at, 4)
    assert b4["predictable"] is False and b4["status_1"] == "ambiguous"
    sk4 = b4["slot_key_1"]
    at.selectbox(key=f"id_pick_{sk4}").select(BRUNO_MW_ID).run()
    assert not at.exception, at.exception
    assert bout_state(at, 4)["status_1"] == "manual"
    assert_bout_matches_predictor(at, predictor, 4, BRUNO_MW_ID, oliv_id, "Lightweight", 3, False)
    # Placeholder bouts remain withheld and excluded from Open in Predict
    for idx in (0, 1, 2):
        assert bout_state(at, idx)["predictable"] is False
    open_opts = list(at.selectbox(key="card_bout").options)
    assert len(open_opts) == 2
    assert not any(tok in opt for opt in open_opts for tok in ("TBD", "T.B.A.", "To be confirmed"))


# ------------------------------------------------------------------ 15: Carlos Diego Ferreira curated upcoming alias UI integration
WIKI_FERREIRA_CARD = """==Fight card==
{{MMAevent}}
{{MMAevent card|Main card}}
{{MMAevent bout
|Featherweight
|[[Yair Rodríguez]]
|vs.
|[[Steve Garcia]]
|
|
|
|
}}
{{MMAevent bout
|Lightweight
|[[Carlos Diego Ferreira]]
|vs.
|[[MarQuel Mederos]]
|
|
|
|
}}
{{MMAevent card|Preliminary card|header=no}}
{{MMAevent bout
|Lightweight
|Zzyzx Notarealfighter
|vs.
|[[Andre Fili]]
|
|
|
|
}}
{{MMAevent end|notes=yes}}
"""


def test_upcoming_card_carlos_diego_ferreira_alias_resolution_and_predict_handoff(launch_card, predictor):
    """Offline Wikipedia card -> Streamlit Upcoming Card -> Predict tab integration for Ferreira alias."""
    from src.upcoming import parse_fight_card

    diego_id = predictor.resolve("Diego Ferreira")
    mederos_id = predictor.resolve("MarQuel Mederos")
    diego_prior = int(predictor.profile_row(diego_id)["n_fights"].iloc[0])
    mederos_prior = int(predictor.profile_row(mederos_id)["n_fights"].iloc[0])
    assert diego_prior > 0 and mederos_prior > 0

    parsed_card = parse_fight_card(WIKI_FERREIRA_CARD)
    assert len(parsed_card) == 3
    events = pd.DataFrame([
        {
            "event": "UFC Fight Night: Rodríguez vs. Garcia",
            "page": "UFC_Fight_Night:_Rodríguez_vs._Garcia",
            "date": dt.date(2027, 1, 16),
        }
    ])
    at = launch_card(events, {"UFC_Fight_Night:_Rodríguez_vs._Garcia": parsed_card})

    # Bout 1: Carlos Diego Ferreira vs. MarQuel Mederos (Lightweight, 3 rds, non-title)
    b1 = bout_state(at, 1)
    assert b1["predictable"] is True
    assert b1["status_1"] == "alias"
    assert b1["status_2"] == "exact"
    assert b1["id_1"] == diego_id
    assert b1["id_2"] == mederos_id
    assert b1["display_1"] == "Diego Ferreira"
    assert b1["display_2"] == "MarQuel Mederos"
    assert (b1["weight_class"], b1["scheduled_rounds"], b1["is_title"]) == ("Lightweight", 3, False)

    rows = card_df(at)
    assert rows.loc[1, "Bout"] == "Lightweight · 3 rds"
    assert "matched via alias (Diego Ferreira)" in rows.loc[1, "Notes"]
    assert "not in ufcstats" not in rows.loc[1, "Notes"].lower()

    # Full-precision equality against direct Predictor.predict_ids using roster IDs
    exp = predictor.predict_ids(
        diego_id, mederos_id, weight_class="Lightweight", scheduled_rounds=3, is_title=False,
    )
    neutral = predictor.predict_ids(
        "new_carlosdiegoferreira", mederos_id, weight_class="Lightweight", scheduled_rounds=3, is_title=False,
    )
    assert b1["prob_a"] == exp["prob_a"]
    assert b1["prob_b"] == exp["prob_b"]
    assert b1["prob_a"] != neutral["prob_a"]
    assert b1["method_overall"] == exp["method"]["overall"]
    assert rows.loc[1, "F1 win"] == exp["prob_a"]
    assert rows.loc[1, "F2 win"] == exp["prob_b"]

    # Genuine unknown fighter on bout 2 remains unknown external
    b2 = bout_state(at, 2)
    assert b2["status_1"] == "unknown"
    assert b2["id_1"] == "new_zzyzxnotarealfighter"

    # Opening the Ferreira bout in Predict tab preserves historical IDs, prior fights, and 3-rd Lightweight context
    at.selectbox(key="card_bout").select(1).run()
    click(at, "Open in Predict tab")
    res = at.session_state["result"]
    assert res["fighter_a"]["fighter_id"] == diego_id
    assert res["fighter_b"]["fighter_id"] == mederos_id
    assert res["fighter_a"]["n_fights"] == diego_prior
    assert res["fighter_b"]["n_fights"] == mederos_prior
    ctx = res["method"]["context"]
    assert (ctx["weight_class"], ctx["scheduled_rounds"], ctx["is_title"]) == ("Lightweight", 3, False)
    assert res["prob_a"] == exp["prob_a"]
    assert res["prob_b"] == exp["prob_b"]
    assert res["method"]["overall"] == exp["method"]["overall"]
    assert len(res["method"]["rounds"]["by_round"]) == 3
