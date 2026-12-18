"""Streamlit reruns over temporary ledgers only."""
import sqlite3
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from src import prospective_comparison_ui as ui, prospective_evaluation_ui as overview
from src.prospective_comparison import select_paired_forecasts as select_other
from test_prospective_comparison import A, B, C, LATEST, put
from test_prospective_comparison_metrics import cards
from test_prospective_evaluation import _isolate_ledger_env, _new_ledger
from test_prospective_evaluation_ui import _dashboard, _open_perf_tab, launch_perf_app


def open_view(path):
    app = AppTest.from_function(_dashboard, args=(str(path),), default_timeout=30).run()
    assert not app.exception
    assert app.radio(key="paired_view").value == "Performance overview"
    app.radio(key="paired_view").set_value("Compare models").run()
    assert not app.exception
    return app


def choose(app):
    app.selectbox(key="paired_reference").select(A)
    app.selectbox(key="paired_candidate").select(B).run()
    assert not app.exception
    return app


def table(app):
    return next(df.value for df in app.dataframe if "Improvement" in df.value)


def test_one_pending_release_and_empty(tmp_path, monkeypatch):
    ledger, _, path = _new_ledger(tmp_path)
    select = Mock(side_effect=AssertionError)
    monkeypatch.setattr(ui, "select_paired_forecasts", select)
    app = open_view(path)
    assert "No forecast" in app.info[0].value
    for i in range(13):
        put(ledger, A, fa_id=f"a_{i}", fa_prior=0 if i == 12 else 5)
    app.button(key="paired_refresh").click().run()
    assert "Another recorded model" in app.info[0].value
    assert app.dataframe[0].value["Revisions"].tolist() == [13]
    assert not select.called
    app.radio(key="paired_view").set_value("Performance overview").run()
    assert app.session_state["forecast_perf_state"]["qualifying_in_scope"] == 12
    assert app.session_state["forecast_perf_state"]["evaluated_count"] == 0


def test_lazy_single_snapshot_audit_swap_reset(tmp_path, monkeypatch):
    path = cards(tmp_path, [[(.8, .6), (.4, .7), (.5, .9)]] * 4)
    before = path.read_bytes()
    spies = []
    for module, func in [(overview, "evaluate_prospective_ledger"), (overview, "evaluate_uncertainty"),
                         (ui, "discover_catalog"), (ui, "select_paired_forecasts"),
                         (ui, "evaluate_paired_comparison")]:
        spy = Mock(wraps=getattr(module, func))
        monkeypatch.setattr(module, func, spy)
        spies.append(spy)
    app = open_view(path)
    assert [s.call_count for s in spies] == [1, 1, 1, 0, 0]
    app.selectbox(key="paired_reference").select(A)
    app.selectbox(key="paired_candidate").select(A).run()
    assert app.warning and spies[-2].call_count == 0
    choose(app)
    assert [s.call_count for s in spies] == [1, 1, 3, 1, 1]
    assert spies[-1].call_args.args[0].config == spies[-2].call_args.args[1]
    assert spies[-2].call_args.args[1].max_gap_seconds is None
    initial = table(app)
    assert initial.Improvement.tolist()[:2] == ["+50.0 pp", "+0.130"]
    app.selectbox(key="paired_page").select(2).run()
    app.text_input(key="paired_search").set_value("a_0_1").run()
    assert table(app).equals(initial)
    app.selectbox(key="paired_status").select("Pending").run()
    assert table(app).equals(initial) and app.info
    app.button(key="paired_swap").click().run()
    assert table(app).Reference.equals(initial.Candidate)
    assert table(app).Improvement[0] == "-50.0 pp"
    app.button(key="paired_reset").click().run()
    assert not app.exception and not app.metric
    assert app.selectbox(key="paired_reference").value is None
    assert path.read_bytes() == before


def test_zero_gap_policy_and_filters(tmp_path, monkeypatch):
    ledger, clock, path = _new_ledger(tmp_path)
    put(ledger, A, fa_prior=0)
    clock.advance(seconds=1)
    rec = put(ledger, B, fa_prior=0)
    select = Mock(wraps=ui.select_paired_forecasts)
    monkeypatch.setattr(ui, "select_paired_forecasts", select)
    app = choose(open_view(path))
    app.selectbox(key="paired_policy").select(LATEST.value)
    app.selectbox(key="paired_cohort").select("known_zero_history")
    app.selectbox(key="paired_event").select(rec.event_id).run()
    assert "pending settlement" in app.info[0].value
    app.number_input(key="paired_gap").set_value(0.0).run()
    cfg = select.call_args.args[1]
    assert (cfg.max_gap_seconds, cfg.event_ids, cfg.policy) == (0, (rec.event_id,), LATEST)
    assert [m.value for m in app.metric][-4:] == ["1", "0", "0", "0"]


def test_stale_release_and_failed_refresh(tmp_path, monkeypatch):
    path = cards(tmp_path, [[(.8, .2)]])
    app = choose(open_view(path))
    assert app.metric
    original = ui.discover_catalog
    ledger, _, other = _new_ledger(tmp_path, name="other.sqlite3")
    put(ledger, A)
    put(ledger, C)
    monkeypatch.setattr(ui, "discover_catalog", lambda _: original(other))
    app.button(key="paired_refresh").click().run()
    assert app.warning and not app.metric
    assert app.selectbox(key="paired_candidate").value is None
    monkeypatch.setattr(ui, "discover_catalog", original)
    app.button(key="paired_refresh").click().run()
    choose(app)
    assert app.metric
    monkeypatch.setattr(ui, "evaluate_paired_comparison", Mock(side_effect=ValueError("secret SQL")))
    app.button(key="paired_refresh").click().run()
    assert not app.exception and not app.metric and "secret" not in app.error[0].value
    monkeypatch.setattr(ui, "discover_catalog", Mock(side_effect=sqlite3.OperationalError("database is locked")))
    app.button(key="paired_refresh").click().run()
    assert "locked" in app.warning[0].value and not app.metric


def test_read_only_no_inference_and_cleanup(tmp_path, monkeypatch):
    from src.predict import Predictor

    path = cards(tmp_path, [[(.5, .5)]])
    init = Mock(side_effect=AssertionError)
    monkeypatch.setattr(Predictor, "__init__", init)
    connect = Mock(wraps=sqlite3.connect)
    monkeypatch.setattr(sqlite3, "connect", connect)
    app = choose(open_view(path))
    assert table(app).Observations.tolist() == [0, 1, 1, 1]
    assert all("mode=ro" in call.args[0] and call.kwargs["uri"] for call in connect.call_args_list)
    assert not init.called
    state = {w.key: w.value for w in [*app.radio, *app.selectbox, *app.number_input, *app.text_input]}
    state["unrelated"] = True
    overview.clear_forecast_performance_session_state(state)
    assert "paired_view" not in state and state["unrelated"]
    assert not any(k.startswith("paired_") for k in state)


def test_change_between_catalog_and_selection(tmp_path, monkeypatch):
    path = cards(tmp_path, [[(.2, .8)]])
    ledger, _, other = _new_ledger(tmp_path, name="changed.sqlite3")
    put(ledger, A)
    monkeypatch.setattr(ui, "select_paired_forecasts",
                        lambda _, cfg: select_other(other, cfg))
    evaluate = Mock(side_effect=AssertionError)
    monkeypatch.setattr(ui, "evaluate_paired_comparison", evaluate)
    app = choose(open_view(path))
    assert "changed" in app.warning[0].value and not app.metric and not evaluate.called


@pytest.mark.parametrize("condition", ["missing", "uninitialized", "schema", "invalid"])
def test_bad_storage(tmp_path, condition):
    path = tmp_path / "private-name.sqlite3"
    if condition == "uninitialized":
        path.touch()
    if condition == "schema":
        from contextlib import closing
        with closing(sqlite3.connect(path)) as conn:
            conn.execute("PRAGMA user_version=99")
    if condition == "invalid":
        path.write_bytes(b"invalid database")
    app = open_view(path)
    messages = app.info or app.error
    assert messages and "private-name" not in messages[0].value
    assert not app.metric and path.exists() == (condition != "missing")


def test_app_disabling_ledger_discards_comparison(launch_perf_app, tmp_path, monkeypatch):
    from src.local_ledger import LOCAL_LEDGER_ENABLE_ENV

    path = cards(tmp_path, [[(.8, .6)]])
    app = launch_perf_app(db_path=path)
    app.radio(key="paired_view").set_value("Compare models")
    _open_perf_tab(app)
    app.selectbox(key="paired_reference").select(A)
    app.selectbox(key="paired_candidate").select(B)
    _open_perf_tab(app)
    assert table(app).Observations.tolist() == [1] * 4
    monkeypatch.delenv(LOCAL_LEDGER_ENABLE_ENV)
    app.run()
    assert not app.exception and len(app.tabs) == 5
    assert "paired_view" not in app.session_state and "paired_candidate" not in app.session_state
    monkeypatch.setenv(LOCAL_LEDGER_ENABLE_ENV, "1")
    app.run()
    _open_perf_tab(app)
    assert app.radio(key="paired_view").value == "Performance overview"


def test_small_audit_improvements(tmp_path):
    app = choose(open_view(cards(tmp_path, [[(.6, .600001)]])))
    for sign in ("+", "-"):
        caption = next(c.value for c in app.caption if c.value.startswith("Improvements"))
        for name in ("Brier", "Log loss", "Skill"):
            assert f"{name} {sign}" in caption
        details = next(df.value for df in app.dataframe if "Field" in df.value).set_index("Field")
        for name in ("Binary Brier", "Natural log loss"):
            assert details.loc[name, "Reference"] != details.loc[name, "Candidate"]
        if sign == "+":
            app.button(key="paired_swap").click().run()
            assert not app.exception


def test_evidence_caption_by_metric(tmp_path):
    path = cards(tmp_path, [[(.5, .6)]] + [[(.2 if i % 2 else .8, .65)] for i in range(19)])
    app = choose(open_view(path))
    summary = next(c.value for c in app.caption if "Limited event coverage" in c.value)
    assert summary.count("Limited event coverage") == 1
    assert "Directional accuracy" in summary and "insufficient contributing events" in summary.lower()
    details = next(df.value for df in app.dataframe if "Evidence" in df.value)
    assert all("Limited event coverage" in text for text in details.Evidence)
    assert ["Insufficient contributing events" in text for text in details.Evidence] == [
        True, False, False, False]
