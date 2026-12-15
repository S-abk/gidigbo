"""M1: opening a scheduled card bout in the Predict tab keeps its structured bout context.

Drives the real app.py with Streamlit's AppTest, a local (offline) fight card and the shipped
models. Expected contexts are hard-coded below, never parsed from the "Bout" display string.
"""
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 240

# (fighter_1, fighter_2, card weight class, notes, expected (weight class, rounds, title))
CARD = [
    ("Ilia Topuria", "Max Holloway", "Featherweight", "", ("Featherweight", 5, False)),       # 0: 5-rd non-title
    ("Islam Makhachev", "Charles Oliveira", "Lightweight",
     "For the UFC Lightweight Championship.", ("Lightweight", 5, True)),                      # 1: 5-rd title
    ("Andre Fili", "Kai Kamaka III", "Featherweight", "", ("Featherweight", 3, False)),       # 2: 3-rd regular
    ("Charles Oliveira", "Max Holloway", "Catch Weight", "", ("Catch Weight", 3, False)),     # 3: odd division
    ("Charles Oliveira", "Islam Makhachev", "Lightweight",
     "For the UFC Lightweight Championship.", ("Lightweight", 5, True)),                      # 4: reversal of 1
]
SELECT_BOUT_LABELS = [f"{a} vs. {b}" for a, b, *_ in CARD]


@pytest.fixture
def card_app(monkeypatch):
    """Factory for an AppTest whose Wikipedia fetches are replaced by CARD (no network)."""
    import src.upcoming as upcoming
    events = pd.DataFrame({"event": ["UFC Fixture Night"], "page": ["UFC_Fixture"],
                           "date": [dt.date.today() + dt.timedelta(days=30)]})
    card = pd.DataFrame([{"segment": "Main card", "weight_class": wc, "fighter_1": a, "fighter_2": b,
                          "notes": notes} for a, b, wc, notes, _ in CARD])
    monkeypatch.setattr(upcoming, "fetch_scheduled_events", lambda today=None: events.copy())
    monkeypatch.setattr(upcoming, "fetch_fight_card", lambda page: card.copy())

    def make() -> AppTest:
        at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
        assert not at.exception, at.exception
        at.button[[b.label for b in at.button].index("Load upcoming events")].click().run()
        assert not at.exception, at.exception
        return at
    return make


def _button(at, label):
    return next(b for b in at.button if b.label == label)


def open_bout(at, i):
    at.selectbox(key="card_bout").select_index(i).run()
    _button(at, "Open in Predict tab").click().run()
    assert not at.exception, at.exception
    return at


def keys(predictor, a, b):
    fa, fb = predictor.resolve(a), predictor.resolve(b)
    return f"m_wc_{fa}_{fb}", f"m_rd_{fa}_{fb}", f"m_title_{fa}_{fb}"


def controls(at, predictor, a, b):
    kw, kr, kt = keys(predictor, a, b)
    return (at.selectbox(key=kw).value, at.segmented_control(key=kr).value, at.checkbox(key=kt).value)


def metrics(at):
    return {m.label: m.value for m in at.metric if m.label.startswith("Ends by")}


def expected_method(predictor, a, b, ctx, prob=None):
    """Unrounded method/round prediction for a context (same maths the card and detail view use)."""
    fa, fb = predictor.resolve(a), predictor.resolve(b)
    wc, rounds, title = ctx
    return predictor.predict_ids(fa, fb, weight_class=wc, scheduled_rounds=rounds, is_title=title)


def open_name(i):
    a, b, *_ = CARD[i]
    return a, ("Kai Kamaka" if b == "Kai Kamaka III" else b)


# ------------------------------------------------------------------ context reaches the Predict tab
@pytest.mark.parametrize("i", range(len(CARD)))
def test_opened_bout_controls_match_scheduled_context(card_app, predictor, i):
    at = open_bout(card_app(), i)
    a, b = open_name(i)
    assert controls(at, predictor, a, b) == CARD[i][4]


def test_card_context_differs_from_hypothetical_defaults(predictor):
    """Guards the fixture: bouts 0, 1 and 3 are only distinguishable from a hypothetical
    matchup if the scheduled context really differs from what the Predict tab would infer."""
    for i in (0, 1, 3):
        a, b = open_name(i)
        fa, fb = predictor.resolve(a), predictor.resolve(b)
        default = predictor.bout_context(fa, fb)
        assert default["weight_class"] != CARD[i][4][0]


@pytest.mark.parametrize("i", range(len(CARD)))
def test_detail_prediction_matches_card_prediction(card_app, predictor, i):
    at = open_bout(card_app(), i)
    a, b = open_name(i)
    exp = expected_method(predictor, a, b, CARD[i][4])["method"]
    got = metrics(at)
    for meth, label in (("KO/TKO", "KO/TKO"), ("SUB", "Submission"), ("DEC", "Decision")):
        assert got[f"Ends by {label}"] == f"{exp['overall'][meth]:.1%}"
    assert len(exp["rounds"]["by_round"]) == CARD[i][4][1]


def test_card_row_and_detail_view_agree_on_displayed_method_split(card_app, predictor):
    at = open_bout(card_app(), 1)
    card_tables = [d.value for d in at.dataframe if "KO / Sub / Dec" in d.value.columns]
    row = pd.concat(card_tables).reset_index(drop=True).loc[1]
    exp = expected_method(predictor, "Islam Makhachev", "Charles Oliveira", CARD[1][4])["method"]
    assert row["KO / Sub / Dec"] == " / ".join(f"{exp['overall'][k]:.0%}" for k in ("KO/TKO", "SUB", "DEC"))
    assert row["Bout"] == "Lightweight · 5 rds · title"


# ------------------------------------------------------------------ numerical validation
@pytest.mark.parametrize("i", range(len(CARD)))
def test_unrounded_card_and_detail_predictions_are_identical(predictor, i):
    a, b = open_name(i)
    fa, fb = predictor.resolve(a), predictor.resolve(b)
    wc, rounds, title = CARD[i][4]
    card = predictor.predict_ids(fa, fb, weight_class=wc, scheduled_rounds=rounds, is_title=title)
    detail = predictor.predict_fight(a, b, weight_class=wc, scheduled_rounds=rounds, is_title=title)
    assert card["prob_a"] == pytest.approx(detail["prob_a"], abs=1e-12)
    assert card["prob_b"] == pytest.approx(detail["prob_b"], abs=1e-12)
    cm, dm = card["method"], detail["method"]
    assert cm["context"] == dm["context"]
    for m in ("KO/TKO", "SUB", "DEC"):
        assert cm["overall"][m] == pytest.approx(dm["overall"][m], abs=1e-12)
        assert cm["A"][m] == pytest.approx(dm["A"][m], abs=1e-12)
        assert cm["B"][m] == pytest.approx(dm["B"][m], abs=1e-12)
    assert cm["rounds"]["distance"] == pytest.approx(dm["rounds"]["distance"], abs=1e-12)
    np.testing.assert_allclose(cm["rounds"]["by_round"], dm["rounds"]["by_round"], atol=1e-12)
    # valid distributions
    assert sum(cm["A"].values()) + sum(cm["B"].values()) == pytest.approx(1.0, abs=1e-9)
    assert sum(cm["overall"].values()) == pytest.approx(1.0, abs=1e-9)
    assert sum(cm["rounds"]["by_round"]) + cm["rounds"]["distance"] == pytest.approx(1.0, abs=1e-9)
    assert len(cm["rounds"]["by_round"]) == rounds
    assert card["prob_a"] + card["prob_b"] == pytest.approx(1.0, abs=1e-12)


def test_default_predict_fight_context_is_unchanged(predictor):
    """Manual/hypothetical matchups keep today's defaults: 3 rounds, no title, inferred division."""
    d = predictor.predict_fight("Islam Makhachev", "Charles Oliveira")["method"]["context"]
    assert (d["scheduled_rounds"], d["is_title"]) == (3, False)
    assert d["weight_class"] == predictor.default_weight_class(predictor.resolve("Islam Makhachev"),
                                                               predictor.resolve("Charles Oliveira"))


def test_context_changes_method_and_rounds_but_not_win_probability(predictor):
    a, b = "Islam Makhachev", "Charles Oliveira"
    base = predictor.predict_fight(a, b, explain=False, weight_class="Lightweight", scheduled_rounds=3)
    five = predictor.predict_fight(a, b, explain=False, weight_class="Lightweight", scheduled_rounds=5,
                                   is_title=True)
    other = predictor.predict_fight(a, b, explain=False, weight_class="Catch Weight", scheduled_rounds=3)
    assert five["prob_a"] == base["prob_a"] == other["prob_a"]
    assert len(five["method"]["rounds"]["by_round"]) == 5 and len(base["method"]["rounds"]["by_round"]) == 3
    assert five["method"]["overall"] != base["method"]["overall"]
    assert other["method"]["overall"] != base["method"]["overall"]


# ------------------------------------------------------------------ session state behaviour
def test_reopening_same_matchup_resets_manual_changes(card_app, predictor):
    at = open_bout(card_app(), 1)
    a, b = open_name(1)
    kw, kr, kt = keys(predictor, a, b)
    at.selectbox(key=kw).select("Welterweight").run()
    at.segmented_control(key=kr).set_value(3).run()
    at.checkbox(key=kt).uncheck().run()
    assert controls(at, predictor, a, b) == ("Welterweight", 3, False)
    open_bout(at, 1)
    assert controls(at, predictor, a, b) == CARD[1][4]
    assert metrics(at) == {f"Ends by {k}": f"{expected_method(predictor, a, b, CARD[1][4])['method']['overall'][m]:.1%}"
                           for k, m in (("KO/TKO", "KO/TKO"), ("Submission", "SUB"), ("Decision", "DEC"))}


def test_switching_between_scheduled_bouts_uses_each_bouts_own_context(card_app, predictor):
    at = card_app()
    for i in (0, 1, 2, 3, 1, 0, 2):
        open_bout(at, i)
        a, b = open_name(i)
        assert controls(at, predictor, a, b) == CARD[i][4], f"bout {i}"
        assert at.session_state["fighter_a"] == predictor.profile(a)["display_name"]
    # a bout opened earlier keeps its own widget state untouched by later openings
    open_bout(at, 0)
    a, b = open_name(0)
    assert controls(at, predictor, a, b) == CARD[0][4]


def test_manual_adjustments_survive_ordinary_reruns(card_app, predictor):
    at = open_bout(card_app(), 1)
    a, b = open_name(1)
    kw, kr, kt = keys(predictor, a, b)
    at.segmented_control(key=kr).set_value(3).run()
    at.checkbox(key=kt).uncheck().run()
    at.selectbox(key=kw).select("Welterweight").run()
    before = metrics(at)
    at.run()
    at.run()
    # unrelated interactions: filter change and switching the card's bout picker without opening
    at.selectbox(key="card_bout").select_index(2).run()
    assert controls(at, predictor, a, b) == ("Welterweight", 3, False)
    assert metrics(at) == before
    exp = expected_method(predictor, a, b, ("Welterweight", 3, False))["method"]["overall"]
    assert before["Ends by KO/TKO"] == f"{exp['KO/TKO']:.1%}"


def test_manual_matchup_keeps_existing_defaults(card_app, predictor):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["fighter_a"], at.session_state["fighter_b"] = "Islam Makhachev", "Charles Oliveira"
    at.run()
    _button(at, "Predict Fight").click().run()
    assert not at.exception, at.exception
    a, b = "Islam Makhachev", "Charles Oliveira"
    default_wc = predictor.default_weight_class(predictor.resolve(a), predictor.resolve(b))
    assert controls(at, predictor, a, b) == (default_wc, 3, False)


def test_predict_button_after_opening_keeps_the_scheduled_context(card_app, predictor):
    at = open_bout(card_app(), 1)
    a, b = open_name(1)
    _button(at, "Predict Fight").click().run()
    assert not at.exception, at.exception
    assert controls(at, predictor, a, b) == CARD[1][4]


# ------------------------------------------------------------------ fighter reversal
def test_reversed_scheduled_bout_is_consistent(card_app, predictor):
    at = open_bout(card_app(), 1)
    forward = metrics(at)
    a, b = open_name(1)
    open_bout(at, 4)
    assert controls(at, predictor, b, a) == CARD[4][4]
    assert metrics(at) == forward
    f = predictor.predict_ids(predictor.resolve(a), predictor.resolve(b), "Lightweight", 5, True)
    r = predictor.predict_ids(predictor.resolve(b), predictor.resolve(a), "Lightweight", 5, True)
    assert f["prob_a"] == pytest.approx(r["prob_b"], abs=1e-9)
    for m in ("KO/TKO", "SUB", "DEC"):
        assert f["method"]["A"][m] == pytest.approx(r["method"]["B"][m], abs=1e-9)
        assert f["method"]["overall"][m] == pytest.approx(r["method"]["overall"][m], abs=1e-9)
    np.testing.assert_allclose(f["method"]["rounds"]["by_round"], r["method"]["rounds"]["by_round"], atol=1e-9)


# ------------------------------------------------------------------ optional method model missing
def test_opening_a_bout_without_the_method_model_degrades_gracefully(card_app, predictor, monkeypatch):
    import streamlit as st
    import src.predict as sp
    original = sp.Predictor.__init__

    def init_without_method_model(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.method_model = None

    st.cache_resource.clear()
    monkeypatch.setattr(sp.Predictor, "__init__", init_without_method_model)
    try:
        at = card_app()
        open_bout(at, 1)
        assert not at.exception, at.exception
        assert at.session_state["result"]["method"] is None
        assert not [s for s in at.subheader if s.value == "Method of victory"]
        assert not metrics(at)
        assert at.session_state["fighter_a"] == "Islam Makhachev"
    finally:
        st.cache_resource.clear()
