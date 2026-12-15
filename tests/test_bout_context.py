"""M1: the effective bout context (weight class, scheduled rounds, title) stays consistent across the
Upcoming Card, the Predict Fight button, the swap button, the method controls and reruns.

Drives the real app.py with Streamlit's AppTest, a local (offline) fight card and the shipped models.
Every check compares three things for the current selection: the method controls, the prediction
stored in session state, and the rendered metrics/charts -- against a fresh predictor call for the
same explicit context. No probability is hard-coded, so the tests survive retraining.
"""
import datetime as dt
import json
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 240
TOL = 1e-12          # same maths, same inputs: stored, rendered and recomputed values agree exactly
REVERSAL_TOL = 1e-9  # swapped orientation: symmetric model, float re-ordering only
METHODS = (("KO/TKO", "KO/TKO"), ("SUB", "Submission"), ("DEC", "Decision"))
SWAP = "⇄"

# A named division chosen at test time to differ from the predictor's inferred default, so the
# fixture does not depend on which division a fighter happens to have fought in most recently.
NOT_DEFAULT = "<named division other than the inferred default>"
PREFERRED_DIVISIONS = ("Lightweight", "Featherweight", "Welterweight", "Bantamweight")
CHAMPIONSHIP = "For the UFC Championship."

# (fighter_1, fighter_2, card weight class, notes, expected rounds, expected title)
CARD = [
    ("Ilia Topuria", "Max Holloway", NOT_DEFAULT, "", 5, False),            # 0: main event, 5-rd non-title
    ("Islam Makhachev", "Charles Oliveira", NOT_DEFAULT, CHAMPIONSHIP, 5, True),  # 1: 5-rd title
    ("Andre Fili", "Kai Kamaka III", "Featherweight", "", 3, False),        # 2: 3-rd regular
    ("Charles Oliveira", "Max Holloway", "Catch Weight", "", 3, False),     # 3: odd division
    ("Charles Oliveira", "Islam Makhachev", NOT_DEFAULT, CHAMPIONSHIP, 5, True),  # 4: reversal of 1
]
DATA_NAMES = {"Kai Kamaka III": "Kai Kamaka"}  # card spelling -> UFCStats name

Bout = namedtuple("Bout", "fighter_1 fighter_2 weight_class notes ctx")


def other_division(*exclude):
    return next(d for d in PREFERRED_DIVISIONS if d not in exclude)


@pytest.fixture(scope="session")
def card_spec(predictor):
    """CARD with NOT_DEFAULT resolved (identically for both orientations of a pair)."""
    chosen, bouts = {}, []
    for a, b, wc, notes, rounds, title in CARD:
        if wc == NOT_DEFAULT:
            pair = frozenset((a, b))
            if pair not in chosen:
                fa, fb = (predictor.resolve(DATA_NAMES.get(n, n)) for n in (a, b))
                chosen[pair] = other_division(predictor.default_weight_class(fa, fb))
            wc = chosen[pair]
        bouts.append(Bout(a, b, wc, notes, (wc, rounds, title)))
    return bouts


@pytest.fixture
def card_app(monkeypatch, card_spec):
    """Factory for an AppTest whose Wikipedia fetches are replaced by the card fixture (no network)."""
    import src.upcoming as upcoming
    events = pd.DataFrame({"event": ["UFC Fixture Night"], "page": ["UFC_Fixture"],
                           "date": [dt.date.today() + dt.timedelta(days=30)]})
    card = pd.DataFrame([{"segment": "Main card", "weight_class": s.weight_class, "fighter_1": s.fighter_1,
                          "fighter_2": s.fighter_2, "notes": s.notes} for s in card_spec])
    monkeypatch.setattr(upcoming, "fetch_scheduled_events", lambda today=None: events.copy())
    monkeypatch.setattr(upcoming, "fetch_fight_card", lambda page: card.copy())

    def make() -> AppTest:
        at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
        assert not at.exception, at.exception
        return click(at, "Load upcoming events")
    return make


# ------------------------------------------------------------------ helpers
def click(at, label):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception, at.exception
    return at


def open_bout(at, i):
    at.selectbox(key="card_bout").select_index(i).run()
    return click(at, "Open in Predict tab")


def selection(at):
    return at.session_state["fighter_a"], at.session_state["fighter_b"]


def keys(at, predictor):
    """Method-control widget keys for the current (ordered) selection."""
    fa, fb = (predictor.resolve(n) for n in selection(at))
    return f"m_wc_{fa}_{fb}", f"m_rd_{fa}_{fb}", f"m_title_{fa}_{fb}"


def controls(at, predictor):
    kw, kr, kt = keys(at, predictor)
    return at.selectbox(key=kw).value, at.segmented_control(key=kr).value, at.checkbox(key=kt).value


_UNSET = object()


def edit_controls(at, predictor, wc=_UNSET, rounds=_UNSET, title=_UNSET):
    kw, kr, kt = keys(at, predictor)
    if wc is not _UNSET:
        at.selectbox(key=kw).select(wc).run()
    if rounds is not _UNSET:
        at.segmented_control(key=kr).set_value(rounds).run()
    if title is not _UNSET:
        at.checkbox(key=kt).set_value(title).run()
    assert not at.exception, at.exception
    return at


def ctx_tuple(ctx):
    return ctx["weight_class"], ctx["scheduled_rounds"], ctx["is_title"]


def metrics(at):
    return {m.label: m.value for m in at.metric if m.label.startswith("Ends by ")}


def rendered(at, result):
    """Unrounded values of the Predict tab's win, six-way method and round charts, plus metric texts."""
    names = [result["fighter_a"]["name"], result["fighter_b"]["name"]]
    out = {"metrics": metrics(at)}
    for spec in (json.loads(c.proto.spec) for c in at.get("plotly_chart")):
        data, title = spec["data"], (spec["layout"].get("title") or {}).get("text") or ""
        if [t.get("orientation") for t in data] == ["h", "h"] and [t.get("name") for t in data] == names:
            out["win"] = [t["x"][0] for t in data]
        elif title.startswith("Probability of each outcome"):
            out["A"], out["B"] = data[0]["y"], data[1]["y"]
        elif len(data) == 1 and "Goes the distance" in (data[0].get("x") or []):
            out["rounds"] = data[0]["y"]
    return out


def card_rows(at):
    return pd.concat([d.value for d in at.dataframe if "KO / Sub / Dec" in d.value.columns]).reset_index(drop=True)


def expected(predictor, a, b, ctx):
    wc, rounds, title = ctx
    return predictor.predict_fight(a, b, explain=False, weight_class=wc, scheduled_rounds=rounds, is_title=title)


def assert_same_prediction(got, exp, tol=TOL):
    assert got["prob_a"] == pytest.approx(exp["prob_a"], abs=tol)
    assert got["prob_b"] == pytest.approx(exp["prob_b"], abs=tol)
    gm, em = got["method"], exp["method"]
    assert ctx_tuple(gm["context"]) == ctx_tuple(em["context"])
    for part in ("A", "B", "overall", "given_A_wins", "given_B_wins"):
        for m, _ in METHODS:
            assert gm[part][m] == pytest.approx(em[part][m], abs=tol), (part, m)
    assert gm["rounds"]["distance"] == pytest.approx(em["rounds"]["distance"], abs=tol)
    assert len(gm["rounds"]["by_round"]) == len(em["rounds"]["by_round"]) == em["method_rounds"] \
        if "method_rounds" in em else len(gm["rounds"]["by_round"]) == len(em["rounds"]["by_round"])
    np.testing.assert_allclose(gm["rounds"]["by_round"], em["rounds"]["by_round"], rtol=0, atol=tol)


def assert_reversed(rev, fwd, tol=REVERSAL_TOL):
    """`rev` is `fwd` with the fighters exchanged: winner and per-fighter probabilities swap sides,
    bout-level method/round probabilities and the context are unchanged."""
    assert rev["fighter_a"]["fighter_id"] == fwd["fighter_b"]["fighter_id"]
    assert rev["fighter_b"]["fighter_id"] == fwd["fighter_a"]["fighter_id"]
    assert rev["prob_a"] == pytest.approx(fwd["prob_b"], abs=tol)
    assert rev["prob_b"] == pytest.approx(fwd["prob_a"], abs=tol)
    if fwd["method"] is None:
        assert rev["method"] is None
        return
    rm, fm = rev["method"], fwd["method"]
    assert ctx_tuple(rm["context"]) == ctx_tuple(fm["context"])
    for m, _ in METHODS:
        assert rm["A"][m] == pytest.approx(fm["B"][m], abs=tol)
        assert rm["B"][m] == pytest.approx(fm["A"][m], abs=tol)
        assert rm["given_A_wins"][m] == pytest.approx(fm["given_B_wins"][m], abs=tol)
        assert rm["overall"][m] == pytest.approx(fm["overall"][m], abs=tol)
    assert rm["rounds"]["distance"] == pytest.approx(fm["rounds"]["distance"], abs=tol)
    np.testing.assert_allclose(rm["rounds"]["by_round"], fm["rounds"]["by_round"], rtol=0, atol=tol)


def assert_consistent(at, predictor, ctx):
    """Controls, stored prediction and rendered output all reflect `ctx` for the current selection."""
    assert not at.exception, at.exception
    res = at.session_state["result"]
    a, b = selection(at)
    assert (res["fighter_a"]["display_name"], res["fighter_b"]["display_name"]) == (a, b)
    assert controls(at, predictor) == ctx, "method controls"
    assert ctx_tuple(res["method"]["context"]) == ctx, "stored prediction context"
    assert_same_prediction(res, expected(predictor, a, b, ctx))
    shown = rendered(at, res)
    m = res["method"]
    assert shown["metrics"] == {f"Ends by {label}": f"{m['overall'][k]:.1%}" for k, label in METHODS}
    np.testing.assert_allclose(shown["win"], [res["prob_a"], res["prob_b"]], rtol=0, atol=TOL)
    np.testing.assert_allclose(shown["A"], [m["A"][k] for k, _ in METHODS], rtol=0, atol=TOL)
    np.testing.assert_allclose(shown["B"], [m["B"][k] for k, _ in METHODS], rtol=0, atol=TOL)
    np.testing.assert_allclose(shown["rounds"], m["rounds"]["by_round"] + [m["rounds"]["distance"]],
                               rtol=0, atol=TOL)
    assert len(m["rounds"]["by_round"]) == ctx[1]
    return res


def default_ctx(predictor, a, b):
    return predictor.default_weight_class(predictor.resolve(a), predictor.resolve(b)), 3, False


def bout_label(ctx):
    wc, rounds, title = ctx
    return f"{wc} · {rounds} rds" + (" · title" if title else "")


# ------------------------------------------------------------------ fixture guards / pure predictor checks
def test_card_context_differs_from_hypothetical_defaults(card_spec, predictor):
    """Bouts 0, 1, 3 and 4 only distinguish a carried context from a re-inferred one if the scheduled
    division really differs from what the Predict tab would infer for a hypothetical matchup."""
    for i in (0, 1, 3, 4):
        s = card_spec[i]
        a, b = (DATA_NAMES.get(n, n) for n in (s.fighter_1, s.fighter_2))
        assert s.ctx[0] != default_ctx(predictor, a, b)[0]
    assert card_spec[1].ctx == card_spec[4].ctx


@pytest.mark.parametrize("i", range(len(CARD)))
def test_unrounded_card_and_detail_predictions_are_identical(card_spec, predictor, i):
    s = card_spec[i]
    a, b = (DATA_NAMES.get(n, n) for n in (s.fighter_1, s.fighter_2))
    fa, fb = predictor.resolve(a), predictor.resolve(b)
    wc, rounds, title = s.ctx
    card = predictor.predict_ids(fa, fb, weight_class=wc, scheduled_rounds=rounds, is_title=title)
    detail = predictor.predict_fight(a, b, weight_class=wc, scheduled_rounds=rounds, is_title=title)
    assert_same_prediction(card, detail)
    cm = card["method"]
    # valid distributions
    assert sum(cm["A"].values()) + sum(cm["B"].values()) == pytest.approx(1.0, abs=1e-9)
    assert sum(cm["overall"].values()) == pytest.approx(1.0, abs=1e-9)
    assert sum(cm["rounds"]["by_round"]) + cm["rounds"]["distance"] == pytest.approx(1.0, abs=1e-9)
    assert len(cm["rounds"]["by_round"]) == rounds
    assert card["prob_a"] + card["prob_b"] == pytest.approx(1.0, abs=1e-12)


def test_default_predict_fight_context_is_unchanged(predictor):
    """Manual/hypothetical matchups keep today's defaults: 3 rounds, no title, inferred division."""
    a, b = "Islam Makhachev", "Charles Oliveira"
    d = predictor.predict_fight(a, b)["method"]["context"]
    assert ctx_tuple(d) == default_ctx(predictor, a, b)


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


def test_predictor_reversal_is_consistent_for_an_explicit_context(predictor):
    ctx = ("Lightweight", 5, True)
    assert_reversed(expected(predictor, "Charles Oliveira", "Islam Makhachev", ctx),
                    expected(predictor, "Islam Makhachev", "Charles Oliveira", ctx))


# ------------------------------------------------------------------ scheduled bout -> Predict tab -> Predict Fight
@pytest.mark.parametrize("i", range(len(CARD)))
def test_opened_bout_and_predict_button_keep_scheduled_context(card_app, card_spec, predictor, i):
    s = card_spec[i]
    at = open_bout(card_app(), i)
    opened = assert_consistent(at, predictor, s.ctx)
    row = card_rows(at).loc[i]
    assert row["Bout"] == bout_label(s.ctx)
    assert row["F1 win"] == pytest.approx(opened["prob_a"], abs=TOL)
    assert row["KO / Sub / Dec"] == " / ".join(f"{opened['method']['overall'][k]:.0%}" for k, _ in METHODS)

    click(at, "Predict Fight")
    pressed = assert_consistent(at, predictor, s.ctx)
    assert_same_prediction(pressed, opened)


def test_manual_context_edits_keep_stored_prediction_in_sync(card_app, card_spec, predictor):
    s = card_spec[1]
    at = open_bout(card_app(), 1)
    wc = other_division(s.ctx[0], default_ctx(predictor, *selection(at))[0])
    five_rd = assert_consistent(edit_controls(at, predictor, wc=wc), predictor, (wc, 5, True))
    # deselecting the active 5-round segment keeps 5 rounds (never leaves a blank control or drops to 3)
    edit_controls(at, predictor, rounds=None)
    assert_same_prediction(assert_consistent(at, predictor, (wc, 5, True)), five_rd)
    assert_consistent(edit_controls(at, predictor, rounds=3), predictor, (wc, 3, True))
    edited = assert_consistent(edit_controls(at, predictor, title=False), predictor, (wc, 3, False))

    # deselecting the active 3-round segment must not leave a blank control over a different prediction
    edit_controls(at, predictor, rounds=None)
    assert_same_prediction(assert_consistent(at, predictor, (wc, 3, False)), edited)

    # ordinary reruns and unrelated interactions keep the manual context
    at.run()
    at.run()
    at.selectbox(key="card_bout").select_index(2).run()
    assert_same_prediction(assert_consistent(at, predictor, (wc, 3, False)), edited)

    click(at, "Predict Fight")
    assert_same_prediction(assert_consistent(at, predictor, (wc, 3, False)), edited)


# ------------------------------------------------------------------ the actual swap button
def test_swap_button_preserves_scheduled_context(card_app, card_spec, predictor):
    s = card_spec[1]
    at = open_bout(card_app(), 1)
    fwd = assert_consistent(at, predictor, s.ctx)
    names = selection(at)

    click(at, SWAP)
    assert selection(at) == names[::-1]
    rev = assert_consistent(at, predictor, s.ctx)
    assert_reversed(rev, fwd)

    click(at, "Predict Fight")
    assert_same_prediction(assert_consistent(at, predictor, s.ctx), rev)

    click(at, SWAP)  # double swap returns to the original orientation and context
    assert selection(at) == names
    assert_same_prediction(assert_consistent(at, predictor, s.ctx), fwd)
    click(at, "Predict Fight")
    assert_same_prediction(assert_consistent(at, predictor, s.ctx), fwd)


def test_swap_carries_manual_context_over_stale_reversed_controls(card_app, card_spec, predictor):
    s = card_spec[1]
    at = card_app()
    open_bout(at, 4)  # the reversed pair's controls now hold the scheduled context ...
    open_bout(at, 1)
    wc = other_division(s.ctx[0], default_ctx(predictor, *selection(at))[0])
    manual = (wc, 5, False)  # ... which must not override this manual context after a swap
    fwd = assert_consistent(edit_controls(at, predictor, wc=wc, title=False), predictor, manual)

    click(at, SWAP)
    rev = assert_consistent(at, predictor, manual)
    assert_reversed(rev, fwd)
    click(at, "Predict Fight")
    assert_same_prediction(assert_consistent(at, predictor, manual), rev)

    # an edit made in the swapped orientation travels back too
    edited = assert_consistent(edit_controls(at, predictor, rounds=3), predictor, (wc, 3, False))
    click(at, SWAP)
    assert_reversed(assert_consistent(at, predictor, (wc, 3, False)), edited)


def test_swap_context_is_not_transferred_to_a_different_matchup(card_app, card_spec, predictor):
    at = card_app()
    open_bout(at, 3)  # seed Catch Weight controls for Oliveira vs Holloway ...
    open_bout(at, 1)
    click(at, SWAP)
    assert_consistent(at, predictor, card_spec[1].ctx)
    other = predictor.profile("Max Holloway")["display_name"]
    at.selectbox(key="fighter_b").select(other).run()
    assert not at.exception, at.exception
    assert not metrics(at) and "result" not in at.session_state  # stale prediction discarded
    click(at, "Predict Fight")  # fresh manual matchup gets defaults, not bout 1 or bout 3 context
    assert_consistent(at, predictor, default_ctx(predictor, *selection(at)))


def test_reopening_scheduled_matchup_resets_manual_and_swapped_context(card_app, card_spec, predictor):
    s = card_spec[1]
    at = open_bout(card_app(), 1)
    wc = other_division(s.ctx[0])
    assert_consistent(edit_controls(at, predictor, wc=wc, rounds=3, title=False), predictor, (wc, 3, False))
    open_bout(at, 1)
    assert_consistent(at, predictor, s.ctx)

    click(at, SWAP)
    assert_consistent(edit_controls(at, predictor, wc=wc, rounds=3, title=False), predictor, (wc, 3, False))
    open_bout(at, 1)
    fwd = assert_consistent(at, predictor, s.ctx)
    open_bout(at, 4)  # the reversed scheduled entry resets the swapped pair's manual edits as well
    assert_reversed(assert_consistent(at, predictor, card_spec[4].ctx), fwd)


def test_switching_between_scheduled_bouts_uses_each_bouts_own_context(card_app, card_spec, predictor):
    at = card_app()
    for i in (0, 1, 2, 3, 1, 0, 2):
        open_bout(at, i)
        assert_consistent(at, predictor, card_spec[i].ctx)
        expected_a = DATA_NAMES.get(card_spec[i].fighter_1, card_spec[i].fighter_1)
        assert selection(at)[0] == predictor.profile(expected_a)["display_name"], f"bout {i}"


# ------------------------------------------------------------------ hypothetical matchups
def test_manual_matchup_keeps_existing_defaults(predictor):
    a, b = "Islam Makhachev", "Charles Oliveira"
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["fighter_a"], at.session_state["fighter_b"] = a, b
    at.run()
    assert not at.exception, at.exception
    click(at, SWAP)  # with no prediction yet, swapping only exchanges the names
    assert selection(at) == (b, a) and "result" not in at.session_state
    click(at, SWAP)
    click(at, "Predict Fight")
    fwd = assert_consistent(at, predictor, default_ctx(predictor, a, b))
    assert_same_prediction(fwd, predictor.predict_fight(a, b, explain=False))  # implicit defaults
    click(at, SWAP)
    assert_reversed(assert_consistent(at, predictor, default_ctx(predictor, b, a)), fwd)


# ------------------------------------------------------------------ optional method model missing
def test_bout_context_paths_without_the_method_model_degrade_gracefully(card_app, monkeypatch):
    import streamlit as st
    import src.predict as sp
    original = sp.Predictor.__init__

    def init_without_method_model(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.method_model = None

    def assert_no_method_section(at):
        assert not at.exception, at.exception
        res = at.session_state["result"]
        assert (res["fighter_a"]["display_name"], res["fighter_b"]["display_name"]) == selection(at)
        assert res["method"] is None
        assert not [s for s in at.subheader if s.value == "Method of victory"]
        assert not metrics(at)
        return res

    st.cache_resource.clear()
    monkeypatch.setattr(sp.Predictor, "__init__", init_without_method_model)
    try:
        at = open_bout(card_app(), 1)
        assert selection(at)[0] == "Islam Makhachev"
        fwd = assert_no_method_section(at)
        assert_no_method_section(click(at, "Predict Fight"))
        rev = assert_no_method_section(click(at, SWAP))
        assert_reversed(rev, fwd)
        assert_reversed(assert_no_method_section(click(at, "Predict Fight")), fwd)
    finally:
        st.cache_resource.clear()
