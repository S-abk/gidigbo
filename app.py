"""Streamlit UI for the fight win-probability model.

Run:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import MODELS_DIR

RED, GOLD, STEEL, GRID = "#d7263d", "#f2b134", "#8a8f98", "#2a2d33"
DISCLAIMER = "These probabilities are statistical model estimates, not guarantees."
DEFAULT_A, DEFAULT_B = "Islam Makhachev", "Ilia Topuria"
_LOCAL_LEDGER_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def _is_local_ledger_flag_enabled() -> bool:
    """Explicit opt-in check via GIDIGBO_ENABLE_LOCAL_LEDGER without touching SQLite or disk."""
    raw = os.environ.get("GIDIGBO_ENABLE_LOCAL_LEDGER", "")
    return isinstance(raw, str) and raw.strip().lower() in _LOCAL_LEDGER_TRUE_VALUES


LOCAL_LEDGER_ENABLED = _is_local_ledger_flag_enabled()
LOCAL_LEDGER_CONFIG = None
if LOCAL_LEDGER_ENABLED:
    from src.local_ledger import resolve_local_ledger_config

    LOCAL_LEDGER_CONFIG = resolve_local_ledger_config()
    _prev_cfg_key = st.session_state.get("ledger_config_key")
    if _prev_cfg_key is not None and _prev_cfg_key != LOCAL_LEDGER_CONFIG.config_key:
        if st.session_state.pop("ledger_pending_preview", None) is not None:
            _lvl = "error" if st.session_state.get("ledger_confirm_btn") else "warning"
            st.session_state["ledger_notice"] = (
                _lvl,
                "Pending forecast preview was invalidated because local ledger configuration changed. "
                "No forecasts were recorded. Please review a refreshed preview.",
            )
        st.session_state.pop("ledger_last_result", None)
        st.session_state.pop("ledger_history_state", None)
        from src.outcome_settlement_ui import clear_settlement_session_state
        from src.prospective_evaluation_ui import clear_forecast_performance_session_state

        clear_settlement_session_state(st.session_state, config_changed=True)
        clear_forecast_performance_session_state(st.session_state)
    st.session_state["ledger_config_key"] = LOCAL_LEDGER_CONFIG.config_key
else:
    for _lk in (
        "ledger_config_key",
        "ledger_pending_preview",
        "ledger_last_result",
        "ledger_notice",
        "ledger_ui_state",
        "ledger_history_state",
        "ledger_settlement_state",
        "settlement_pending_preview",
        "settlement_last_result",
        "settlement_notice",
        "settlement_correction_matchup_id",
        "settlement_form_context",
        "settlement_prev_status",
        "settlement_inputs_digest",
        "settlement_verified_digest",
        "settlement_reset_form_on_next_run",
        "settle_event",
        "settle_filter",
        "settle_matchup_page_size",
        "settle_matchup_page",
        "settle_matchup",
        "settle_hist_matchup_id",
        "settle_hist_page_size",
        "settle_hist_page",
        "settle_status",
        "settle_winner",
        "settle_method",
        "settle_end_round",
        "settle_replacement_matchup",
        "settle_source_ref",
        "settle_notes",
        "settle_correction_reason",
        "settle_verified",
        "forecast_perf_state",
        "perf_policy",
        "perf_cohort",
        "perf_event",
        "perf_model_version",
        "perf_model_fp",
        "perf_scope_signature",
        "perf_event_page_size",
        "perf_event_page",
        "perf_audit_status",
        "perf_audit_search",
        "perf_audit_page_size",
        "perf_audit_page",
        "perf_audit_matchup",
        "perf_audit_filter_signature",
    ):
        st.session_state.pop(_lk, None)
    if st.session_state.get("main_tabs") in ("Forecast History", "Outcome Settlement", "Forecast Performance"):
        st.session_state.pop("main_tabs", None)

st.set_page_config(page_title="Fight Predictor", page_icon="🥊", layout="wide")

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Oswald:wght@500;700&display=swap');
.stApp {{ background: radial-gradient(circle at 50% -20%, #2a1216 0%, #121316 55%); }}
h1, h2, h3, h4, .fp-name {{ font-family: 'Oswald', 'Arial Narrow', sans-serif !important;
    text-transform: uppercase; letter-spacing: .04em; }}
.fp-title {{ font-family: 'Oswald', sans-serif; font-size: 2.6rem; font-weight: 700; line-height: 1;
    text-transform: uppercase; letter-spacing: .05em; margin: 0; }}
.fp-title span {{ color: {RED}; }}
.fp-sub {{ color: {STEEL}; margin: .3rem 0 1rem 0; }}
.fp-card {{ background: #1d1f24; border: 1px solid {GRID}; border-radius: 10px; padding: 1.1rem 1.3rem; }}
.fp-card.a {{ border-top: 4px solid {RED}; }}
.fp-card.b {{ border-top: 4px solid {GOLD}; }}
.fp-name {{ font-size: 1.6rem; font-weight: 700; margin: 0; }}
.fp-prob {{ font-family: 'Oswald', sans-serif; font-size: 3.4rem; font-weight: 700; line-height: 1.05; }}
.fp-label {{ color: {STEEL}; font-size: .8rem; text-transform: uppercase; letter-spacing: .08em; }}
.fp-vs {{ font-family: 'Oswald', sans-serif; font-size: 2rem; color: {STEEL}; text-align: center; padding-top: 2.6rem; }}
.fp-factor {{ margin: .15rem 0; }}
.fp-disclaimer {{ color: {STEEL}; font-style: italic; font-size: .9rem; }}
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Preparing fight data (first start downloads it, ~30 s)…")
def prepare_data(commit: str | None) -> str | None:
    """Download + build the dataset if missing or built from a different upstream commit
    than the shipped model (a fresh clone, e.g. a cloud deploy, has no data/ folder)."""
    from src.fetch_data import ensure_data
    return ensure_data(commit)


@st.cache_resource(show_spinner="Loading model and fighter histories…")
def load_predictor(data_commit: str | None, artifacts: str):
    # Keyed on the data commit and the CONTENT of every model artifact (see artifacts_key), so
    # a redeploy that changes any model file reloads it. A key on one file's mtime once let a
    # live deploy serve new code with a stale cached method model.
    from src.predict import Predictor
    return Predictor()


@st.cache_data
def load_json(name: str, mtime: float) -> dict:
    return json.loads((MODELS_DIR / name).read_text())


def model_json(name: str) -> dict:
    return load_json(name, (MODELS_DIR / name).stat().st_mtime)


st.markdown('<p class="fp-title">Fight <span>Predictor</span></p>'
            '<p class="fp-sub">MMA win-probability model built on historical UFCStats fight data</p>',
            unsafe_allow_html=True)

if not (MODELS_DIR / "model.joblib").exists():
    st.error("No trained model found. Run `python -m src.train` first, then restart the app.")
    st.stop()

evaluation = model_json("evaluation.json")
metadata = model_json("model_metadata.json")
try:
    data_commit = prepare_data((metadata.get("data_source") or {}).get("commit"))
except Exception as exc:  # network down on first start, upstream moved, ...
    st.error(f"Could not prepare the fight data: {exc}. Check the network connection and reload, or "
             "run `python -m src.fetch_data` then `python -m src.build_dataset` locally.")
    st.stop()
ARTIFACTS = ("model.joblib", "method_model.joblib", "round_split.json", "model_metadata.json")


def artifacts_key() -> str:
    h = hashlib.sha256()
    for name in ARTIFACTS:
        path = MODELS_DIR / name
        h.update(name.encode() + (path.read_bytes() if path.exists() else b"missing"))
    return h.hexdigest()[:16]


MODEL_KEY = (data_commit, artifacts_key())
try:
    predictor = load_predictor(*MODEL_KEY)
except Exception as exc:
    from src.predict import ModelCodeMismatch
    if not isinstance(exc, ModelCodeMismatch):
        raise
    # Possibly caught mid-update (code and model files swapped at different moments):
    # drop the cached objects and reload once from what is on disk now.
    load_predictor.clear()
    MODEL_KEY = (data_commit, artifacts_key())
    try:
        predictor = load_predictor(*MODEL_KEY)
    except ModelCodeMismatch as exc2:
        st.error(str(exc2))
        st.stop()
roster = predictor.roster


# --------------------------------------------------------------------------- formatting
def fmt_height(inches) -> str:
    if inches is None or pd.isna(inches):
        return "unknown"
    return f"{int(inches) // 12}'{int(inches) % 12}\""


def fmt_inches(x) -> str:
    return "unknown" if x is None or pd.isna(x) else f'{x:.0f}"'


def fmt_pct(x) -> str:
    return "—" if x is None or pd.isna(x) else f"{x:.0%}"


def fmt_num(x, digits=2) -> str:
    return "—" if x is None or pd.isna(x) else f"{x:.{digits}f}"


def fmt_glicko(feat: dict) -> str:
    """Glicko rating with its 95% range (rating ± 1.96 x RD); the range is wide for
    debutants and grows during layoffs."""
    return f"{feat['glicko_rating']:.0f} ± {1.96 * feat['glicko_rd']:.0f}"


def record(p: dict) -> str:
    r = p["record"]
    s = f"{r['wins']}-{r['losses']}"
    return s + (f"-{r['draws_nc']} (D/NC)" if r["draws_nc"] else "")


def layout(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#ecebe8"),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right"),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


# --------------------------------------------------------------------------- fighter index
DIVISIONS = ["Strawweight", "Flyweight", "Bantamweight", "Featherweight", "Lightweight",
             "Welterweight", "Middleweight", "Light Heavyweight", "Heavyweight"]
WOMEN_DIVISIONS = ["Strawweight", "Flyweight", "Bantamweight", "Featherweight"]
ACTIVE_DAYS = 730  # "active" = fought within the last two years of data


@st.cache_resource(show_spinner=False)
def fighter_index(data_commit: str | None, artifacts: str) -> pd.DataFrame:
    """Roster plus gender, divisions, record and activity, for filtering and labels.
    Same cache key as load_predictor, so a redeploy with new data rebuilds it too."""
    p = load_predictor(data_commit, artifacts)
    app = p.appearances.sort_values("event_date")
    app = app.assign(female=app["weight_class"].str.startswith("Women's"),
                     division=app["weight_class"].str.removeprefix("Women's "))
    named = app[app["division"].isin(DIVISIONS)]  # skip catch / open weight bouts
    idx = roster.set_index("fighter_id").join(pd.DataFrame({
        "female": app.groupby("fighter_id")["female"].any(),
        "division": named.groupby("fighter_id")["division"].last(),
        "divisions": named.groupby("fighter_id")["division"].agg(frozenset),
    }))
    idx = idx.join(p.profiles[["wins", "losses", "draws_nc", "stance"]])
    idx["divisions"] = idx["divisions"].apply(lambda d: d if isinstance(d, frozenset) else frozenset())
    idx["active"] = (p.as_of - idx["last_fight"]).dt.days <= ACTIVE_DAYS
    return idx.reset_index()


def division_label(row) -> str:
    if pd.isna(row["division"]):
        return "Catch/Open weight"
    return ("Women's " if row["female"] else "") + row["division"]


def record_short(row) -> str:
    s = f"{int(row['wins'])}-{int(row['losses'])}"
    return s + (f"-{int(row['draws_nc'])}" if row["draws_nc"] else "")


fx = fighter_index(*MODEL_KEY)
fx_by_name = fx.set_index("display_name")
LABELS = {r.display_name: f"{r.display_name}  ·  {division_label(fx_by_name.loc[r.display_name])}  ·  "
                          f"{record_short(fx_by_name.loc[r.display_name])}  ·  last fought {r.last_fight:%b %Y}"
          for r in fx.itertuples()}


# --------------------------------------------------------------------------- filters
FILTER_DEFAULTS = {"flt_gender": "All", "flt_status": "Active (last 2 yrs)", "flt_min_fights": 1,
                   "flt_divisions": [], "flt_any_division": False}
for _k, _v in FILTER_DEFAULTS.items():  # defaults live in session state so code can reset them
    st.session_state.setdefault(_k, _v)

with st.expander("Filter fighters", expanded=True, icon=":material/filter_list:"):
    f1, f2, f3 = st.columns([2, 3, 3])
    with f1:
        gender = st.segmented_control("Gender", ["All", "Men", "Women"], key="flt_gender") or "All"
    with f2:
        status = st.segmented_control("Status", ["Active (last 2 yrs)", "All-time"], key="flt_status") or "All-time"
    with f3:
        min_fights = st.slider("Minimum UFC fights", 1, 15, key="flt_min_fights")
    div_options = WOMEN_DIVISIONS if gender == "Women" else DIVISIONS
    divisions = st.pills("Weight class (none selected = all)", div_options, selection_mode="multi",
                         key="flt_divisions")
    any_division = st.checkbox("Also include fighters who previously fought in these weight classes",
                               key="flt_any_division")

mask = fx["n_fights"] >= min_fights
if gender != "All":
    mask &= fx["female"] == (gender == "Women")
if status != "All-time":
    mask &= fx["active"]
if divisions:
    chosen = set(divisions)
    if any_division:
        mask &= fx["divisions"].apply(lambda d: bool(d & chosen))
    else:
        mask &= fx["division"].isin(chosen)
options = fx.loc[mask].sort_values("display_name")["display_name"].tolist()

st.caption(f"{len(options):,} fighters match the filters · type in a box to search by name")
if len(options) < 2:
    st.warning("Fewer than two fighters match these filters. Widen the filters to pick a matchup.")
    st.stop()


# --------------------------------------------------------------------------- fighter pickers
def _sync_selection() -> list[str]:
    """Keep both selections valid for the current filters; return Fighter B's options."""
    state = st.session_state
    if state.get("fighter_a") not in options:
        state["fighter_a"] = DEFAULT_A if DEFAULT_A in options else options[0]
    opts_b = [n for n in options if n != state["fighter_a"]]
    if state.get("fighter_b") not in opts_b:
        same_div = [n for n in opts_b
                    if fx_by_name.loc[n, "division"] == fx_by_name.loc[state["fighter_a"], "division"]]
        state["fighter_b"] = DEFAULT_B if DEFAULT_B in opts_b else (same_div or opts_b)[0]
    return opts_b


def _method_keys(fid_a: str, fid_b: str) -> tuple[str, str, str]:
    return f"m_wc_{fid_a}_{fid_b}", f"m_rd_{fid_a}_{fid_b}", f"m_title_{fid_a}_{fid_b}"


def _matches_selection(result: dict | None, fighter_a: str | None, fighter_b: str | None) -> bool:
    return bool(result and (result["fighter_a"]["display_name"], result["fighter_b"]["display_name"])
                == (fighter_a, fighter_b))


def _sync_method_controls(result: dict) -> None:
    """Write a prediction's bout context into its pair's method-control widget keys."""
    m = result.get("method")
    if not m:
        return
    fid_a, fid_b = result["fighter_a"]["fighter_id"], result["fighter_b"]["fighter_id"]
    k_wc, k_rd, k_title = _method_keys(fid_a, fid_b)
    ctx = m["context"]
    st.session_state[k_wc] = ctx["weight_class"]
    st.session_state[k_rd] = ctx["scheduled_rounds"]
    st.session_state[k_title] = ctx["is_title"]


def _active_bout_context(result: dict | None) -> dict:
    """Effective bout-context kwargs for an active prediction, preferring live widget values."""
    if not result or not result.get("method"):
        return {}
    fid_a, fid_b = result["fighter_a"]["fighter_id"], result["fighter_b"]["fighter_id"]
    ctx = result["method"]["context"]
    k_wc, k_rd, k_title = _method_keys(fid_a, fid_b)
    wc = st.session_state.get(k_wc) or ctx["weight_class"]
    rd = st.session_state.get(k_rd)
    rounds = rd if rd in (3, 5) else (ctx["scheduled_rounds"] if ctx["scheduled_rounds"] in (3, 5) else 3)
    title = ctx["is_title"] if k_title not in st.session_state else bool(st.session_state[k_title])
    return {"weight_class": wc, "scheduled_rounds": int(rounds), "is_title": bool(title)}


def _swap():
    old_a, old_b = st.session_state["fighter_a"], st.session_state["fighter_b"]
    st.session_state["fighter_a"], st.session_state["fighter_b"] = old_b, old_a
    current = st.session_state.get("result")
    if _matches_selection(current, old_a, old_b) and old_a != old_b:
        swapped = predictor.predict_fight(old_b, old_a, **_active_bout_context(current))
        st.session_state["result"] = swapped
        _sync_method_controls(swapped)
    elif current is not None:
        st.session_state.pop("result", None)


def _random_matchup(pool: list[str]):
    """Two random fighters from the filtered pool, from the same division when possible."""
    rng = pd.Series(pool).sample(frac=1)
    a = rng.iloc[0]
    same = [n for n in rng.iloc[1:] if fx_by_name.loc[n, "division"] == fx_by_name.loc[a, "division"]]
    st.session_state["fighter_a"] = a
    st.session_state["fighter_b"] = same[0] if same else rng.iloc[1]


def fighter_summary(name: str) -> str:
    r = fx_by_name.loc[name]
    stance = r["stance"] if r["stance"] != "Unknown" else "stance unknown"
    return (f"{division_label(r)} · record {record_short(r)} · {int(r['n_fights'])} UFC fights · "
            f"{stance} · last fought {r['last_fight']:%d %b %Y}")


options_b = _sync_selection()
pick_a, pick_swap, pick_b = st.columns([10, 1, 10], vertical_alignment="center")
with pick_a:
    fighter_a = st.selectbox("Fighter A", options, key="fighter_a", format_func=LABELS.get)
    st.caption(fighter_summary(fighter_a))
with pick_swap:
    st.button("⇄", on_click=_swap, help="Swap fighters", width="stretch")
with pick_b:
    fighter_b = st.selectbox("Fighter B", options_b, key="fighter_b", format_func=LABELS.get)
    st.caption(fighter_summary(fighter_b))

btn_predict, btn_random, _ = st.columns([2, 2, 6])
with btn_predict:
    clicked = st.button("Predict Fight", type="primary", width="stretch")
with btn_random:
    st.button("Random matchup", on_click=_random_matchup, args=(options,), width="stretch",
              icon=":material/casino:", help="Pick two fighters from the filtered list (same division when possible)")

result = st.session_state.get("result")
# Discard a stale prediction if the selection changed since it was made.
if result and not _matches_selection(result, fighter_a, fighter_b):
    st.session_state.pop("result", None)
    result = None

if clicked:
    if fighter_a == fighter_b:
        st.error("Choose two different fighters.")
    else:
        try:
            result = predictor.predict_fight(fighter_a, fighter_b, **_active_bout_context(result))
            st.session_state["result"] = result
            _sync_method_controls(result)
        except (ValueError, KeyError) as exc:
            st.error(str(exc))

if LOCAL_LEDGER_ENABLED:
    (
        tab_predict,
        tab_card,
        tab_history,
        tab_settlement,
        tab_forecast_perf,
        tab_compare,
        tab_perf,
        tab_insights,
    ) = st.tabs(
        [
            "Predict",
            "Upcoming Card",
            "Forecast History",
            "Outcome Settlement",
            "Forecast Performance",
            "Fighter Comparison",
            "Model Performance",
            "Model Insights",
        ],
        key="main_tabs", on_change="rerun",
    )
else:
    tab_history = None
    tab_settlement = None
    tab_forecast_perf = None
    tab_predict, tab_card, tab_compare, tab_perf, tab_insights = st.tabs(
        ["Predict", "Upcoming Card", "Fighter Comparison", "Model Performance", "Model Insights"],
        key="main_tabs", on_change="rerun",
    )


# --------------------------------------------------------------------------- tab 1: predict
def factor_text(group: str) -> str:
    return group[0].upper() + group[1:]


METHOD_LABELS = {"KO/TKO": "KO/TKO", "SUB": "Submission", "DEC": "Decision"}
WEIGHT_CLASS_CHOICES = ([d for d in DIVISIONS] + [f"Women's {d}" for d in WOMEN_DIVISIONS] + ["Catch Weight"])


def method_section(result: dict):
    """Method-of-victory breakdown with bout-context controls (they don't change the win probability)."""
    pa, pb = result["fighter_a"], result["fighter_b"]
    fid_a, fid_b = pa["fighter_id"], pb["fighter_id"]
    ctx = result["method"]["context"]
    st.subheader("Method of victory")
    c_wc, c_rd, c_title = st.columns([4, 2, 2], vertical_alignment="bottom")
    choices = WEIGHT_CLASS_CHOICES if ctx["weight_class"] in WEIGHT_CLASS_CHOICES else \
        WEIGHT_CLASS_CHOICES + [ctx["weight_class"]]
    # Seed widget state once per pair (manual edits persist across reruns; opening a scheduled
    # bout, swapping, or starting a fresh prediction overwrites these keys). Also restore the
    # active rounds value if the user deselected the segmented control so a blank widget never
    # sits over an active prediction.
    k_wc, k_rd, k_title = _method_keys(fid_a, fid_b)
    if not st.session_state.get(k_wc):
        st.session_state[k_wc] = ctx["weight_class"]
    if st.session_state.get(k_rd) not in (3, 5):
        st.session_state[k_rd] = ctx["scheduled_rounds"] if ctx["scheduled_rounds"] in (3, 5) else 3
    st.session_state.setdefault(k_title, ctx["is_title"])
    if st.session_state[k_wc] not in choices:
        choices = choices + [st.session_state[k_wc]]
    with c_wc:
        wc = st.selectbox("Bout weight class", choices, key=k_wc,
                          help="Defaults to the fighters' shared division, or the heavier one.")
    with c_rd:
        rounds = st.segmented_control("Rounds", [3, 5], key=k_rd) or 3
    with c_title:
        title = st.checkbox("Title fight", key=k_title)
    if (wc, int(rounds), bool(title)) == (ctx["weight_class"], ctx["scheduled_rounds"], ctx["is_title"]):
        m = result["method"]
    else:
        m = predictor.predict_method(fid_a, fid_b, result["prob_a"],
                                     predictor.bout_context(fid_a, fid_b, wc, rounds, title))
        result["method"] = m
        st.session_state["result"] = result

    ml = m["most_likely"]
    who = pa["name"] if ml["winner"] == "A" else pb["name"]
    st.markdown(f"Most likely single outcome: **{who} by {METHOD_LABELS[ml['method']]}** "
                f"({ml['prob']:.1%})")

    k1, k2, k3 = st.columns(3)
    for col, meth in zip((k1, k2, k3), METHOD_LABELS):
        col.metric(f"Ends by {METHOD_LABELS[meth]}", f"{m['overall'][meth]:.1%}")

    labels = list(METHOD_LABELS.values())
    fig = go.Figure()
    for side, p, colour in [("A", pa, RED), ("B", pb, GOLD)]:
        vals = [m[side][k] for k in METHOD_LABELS]
        fig.add_bar(x=labels, y=vals, name=p["name"], marker_color=colour,
                    text=[f"{v:.1%}" for v in vals], textposition="outside")
    fig.update_layout(barmode="group", yaxis=dict(tickformat=".0%", rangemode="tozero"),
                      title=dict(text="Probability of each outcome (all six sum to 100%)", font=dict(size=14)))
    st.plotly_chart(layout(fig, 330), width="stretch")
    for side, p in [("A", pa), ("B", pb)]:
        g = m[f"given_{side}_wins"]
        st.caption(f"If {p['name']} wins: " + " · ".join(f"{METHOD_LABELS[k]} {g[k]:.0%}" for k in METHOD_LABELS))
    rounds = m.get("rounds")
    if rounds:
        st.markdown("**When it ends**")
        labels_r = [f"Round {i + 1}" for i in range(len(rounds["by_round"]))] + ["Goes the distance"]
        vals_r = rounds["by_round"] + [rounds["distance"]]
        fig_r = go.Figure(go.Bar(x=labels_r, y=vals_r, marker_color=[STEEL] * len(rounds["by_round"]) + [GOLD],
                                 text=[f"{v:.0%}" for v in vals_r], textposition="outside"))
        fig_r.update_layout(yaxis=dict(tickformat=".0%", rangemode="tozero"), showlegend=False)
        st.plotly_chart(layout(fig_r, 260), width="stretch")
        st.caption("Chance it goes the distance comes from the model above; the chance of ending early is spread "
                   "over rounds by the historical share of finishes in each round for 3- or 5-round bouts.")
    st.caption("Weight class, rounds and title only affect the method breakdown, not the win probability. "
               "DQs and other rare outcomes (under 1% of fights) are not modelled.")


with tab_predict:
    if result is None:
        st.info("Pick two fighters and press **Predict Fight**.")
    else:
        pa, pb = result["fighter_a"], result["fighter_b"]
        ca, cvs, cb = st.columns([5, 1, 5])
        for col, p, prob, cls, colour in [(ca, pa, result["prob_a"], "a", RED), (cb, pb, result["prob_b"], "b", GOLD)]:
            col.markdown(
                f'<div class="fp-card {cls}"><p class="fp-name">{p["name"]}</p>'
                f'<div class="fp-label">Win probability</div>'
                f'<div class="fp-prob" style="color:{colour}">{prob:.1%}</div>'
                f'<div class="fp-label">Prior UFC fights: {p["n_fights"]} &nbsp;·&nbsp; Record {record(p)}</div></div>',
                unsafe_allow_html=True)
        cvs.markdown('<div class="fp-vs">VS</div>', unsafe_allow_html=True)

        fig = go.Figure()
        fig.add_bar(y=[""], x=[result["prob_a"]], orientation="h", marker_color=RED, name=pa["name"],
                    text=f"{result['prob_a']:.1%}", textposition="inside", insidetextanchor="start")
        fig.add_bar(y=[""], x=[result["prob_b"]], orientation="h", marker_color=GOLD, name=pb["name"],
                    text=f"{result['prob_b']:.1%}", textposition="inside", insidetextanchor="end")
        fig.add_vline(x=0.5, line_dash="dot", line_color="#ecebe8")
        fig.update_layout(barmode="stack", bargap=0.35, xaxis=dict(range=[0, 1], tickformat=".0%"))
        fig = layout(fig, 150)
        fig.update_layout(legend=dict(traceorder="normal", x=0, xanchor="left"))
        st.plotly_chart(fig, width="stretch")

        st.markdown(f'<p class="fp-disclaimer">{DISCLAIMER} Fighter profiles are as of '
                    f'{result["as_of"]} and include every UFC fight in the data before that date. Model: {result["model_type"].replace("_", " ")}.</p>',
                    unsafe_allow_html=True)
        for w in result["warnings"]:
            st.warning(w)

        if result.get("method"):
            method_section(result)

        st.subheader("Model factors")
        st.caption("How much each group of matchup differences moved this model's estimate "
                   "(probability points, measured by neutralising that group). These are statistical "
                   "associations the model uses, not causes of a result.")
        factors = [f for f in result["factors"] if abs(f["impact"]) >= 0.005]
        fa, fb = st.columns(2)
        for col, side, p in [(fa, "A", pa), (fb, "B", pb)]:
            items = [f for f in factors if f["favors"] == side]
            col.markdown(f"**Factors favouring {p['name']}:**")
            if not items:
                col.markdown("_none of note_")
            for f in items:
                col.markdown(f'<p class="fp-factor">+ {factor_text(f["group"])} '
                             f'<span style="color:{STEEL}">({abs(f["impact"]) * 100:.1f} pts)</span></p>',
                             unsafe_allow_html=True)

        st.subheader("Tale of the tape")
        fa_, fb_ = pa["features"], pb["features"]
        tape = pd.DataFrame({
            "": ["Age", "Height", "Reach", "Stance", "UFC record", "Prior UFC fights",
                 "Wins in last 5", "Sig. strikes landed / min", "Sig. strikes absorbed / min",
                 "Takedowns / 15 min", "Takedown defence", "Days since last fight",
                 "Opponent-strength rating (Glicko)"],
            pa["display_name"]: [fmt_num(pa["age"], 1) if pa["age"] else "unknown", fmt_height(pa["height_in"]),
                         fmt_inches(pa["reach_in"]), pa["stance"], record(pa), pa["n_fights"],
                         int(fa_["wins_last5"]), fmt_num(fa_["slpm"]), fmt_num(fa_["sapm"]),
                         fmt_num(fa_["td15"]), fmt_pct(fa_["td_def"]), pa["days_since_last"] or "—",
                         fmt_glicko(fa_)],
            pb["display_name"]: [fmt_num(pb["age"], 1) if pb["age"] else "unknown", fmt_height(pb["height_in"]),
                         fmt_inches(pb["reach_in"]), pb["stance"], record(pb), pb["n_fights"],
                         int(fb_["wins_last5"]), fmt_num(fb_["slpm"]), fmt_num(fb_["sapm"]),
                         fmt_num(fb_["td15"]), fmt_pct(fb_["td_def"]), pb["days_since_last"] or "—",
                         fmt_glicko(fb_)],
        }).astype(str)
        st.dataframe(tape, hide_index=True, width="stretch", height=35 * len(tape) + 38)


# --------------------------------------------------------------------------- tab: upcoming card
@st.cache_data(ttl=3600, show_spinner="Fetching scheduled events from Wikipedia…")
def cached_events() -> pd.DataFrame:
    from src.upcoming import fetch_scheduled_events
    return fetch_scheduled_events()


@st.cache_data(ttl=3600, show_spinner="Fetching the fight card…")
def cached_card(page: str) -> pd.DataFrame:
    from src.upcoming import fetch_fight_card
    return fetch_fight_card(page)


def _on_identity_select(slot_key: str, widget_key: str) -> None:
    """Persist or clear a manual fighter identity choice in scoped session state."""
    val = st.session_state.get(widget_key, "")
    overrides = st.session_state.setdefault("card_identity_overrides", {})
    if val:
        overrides[slot_key] = val
    else:
        overrides.pop(slot_key, None)


def _clear_identity_override(slot_key: str, widget_key: str) -> None:
    """Clear a manual fighter identity override and reset its selection widget."""
    st.session_state.setdefault("card_identity_overrides", {}).pop(slot_key, None)
    st.session_state[widget_key] = ""


def evaluate_card_predictions(
    card: pd.DataFrame,
    *,
    event_key: str = "",
    manual_overrides: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, list, list[str], list[dict | None]]:
    from src.identity import ResolutionStatus, resolve_card

    bouts, stale_keys = resolve_card(
        card, predictor.fighters, roster, event_key=event_key, manual_overrides=manual_overrides,
    )
    rows = []
    raw_predictions: list[dict | None] = []
    for r, bout in zip(card.itertuples(), bouts):
        res_1, res_2 = bout.res_1, bout.res_2
        notes = []
        for raw_name, res in ((r.fighter_1, res_1), (r.fighter_2, res_2)):
            shown_name = str(raw_name).strip() if raw_name is not None and not pd.isna(raw_name) else ""
            label_name = shown_name or "(missing name)"
            if res.is_unannounced_placeholder:
                notes.append(f"{label_name}: opponent not yet announced")
            elif res.status is ResolutionStatus.INVALID:
                notes.append(f"{label_name}: invalid fighter name")
            elif res.status is ResolutionStatus.AMBIGUOUS:
                notes.append(f"{label_name}: multiple fighters match — select below")
            elif res.status is ResolutionStatus.UNKNOWN:
                notes.append(f"{label_name}: not in UFCStats data (neutral profile; limited data)")
            elif res.status is ResolutionStatus.INFERRED:
                cand = res.resolved_candidate
                target = cand.display_name if cand else res.fighter_id
                if res.match_route == "suffix":
                    notes.append(f"{label_name}: inferred via suffix ({target})")
                else:
                    notes.append(f"{label_name}: inferred ({target})")
            elif res.status is ResolutionStatus.MANUAL:
                cand = res.resolved_candidate
                target = cand.display_name if cand else res.fighter_id
                notes.append(f"{label_name}: selected manually ({target})")
            elif res.status is ResolutionStatus.ALIAS:
                cand = res.resolved_candidate
                target = cand.display_name if cand else res.fighter_id
                notes.append(f"{label_name}: matched via alias ({target})")

        is_title = "championship" in (str(r.notes or "")).lower()
        five = is_title or r.Index == 0  # main event (first bout listed) or title fight
        scheduled_rounds = 5 if five else 3

        if not bout.predictable:
            p = None
            prob_a = float("nan")
            prob_b = float("nan")
            method_overall = None
            ko_sub_dec = "—"
            if bout.block_reason and "same fighter" in bout.block_reason.lower():
                notes.append("Duplicate fighter assignment — prediction withheld")
                most_likely = "Invalid bout (same fighter)"
            elif res_1.is_unannounced_placeholder or res_2.is_unannounced_placeholder:
                most_likely = "Opponent not announced"
            elif res_1.is_invalid or res_2.is_invalid:
                most_likely = "Invalid bout"
            else:
                most_likely = "Select fighter to predict"
        else:
            pid_1, pid_2 = res_1.prediction_fighter_id, res_2.prediction_fighter_id
            p = predictor.predict_ids(pid_1, pid_2, weight_class=r.weight_class,
                                      scheduled_rounds=scheduled_rounds, is_title=is_title)
            prob_a, prob_b = p["prob_a"], p["prob_b"]
            m = p["method"]
            method_overall = dict(m["overall"]) if m else None
            for raw_name, res, n in ((r.fighter_1, res_1, p["a_prior_fights"]),
                                     (r.fighter_2, res_2, p["b_prior_fights"])):
                if res.is_unknown_external:
                    continue
                if n == 0:
                    notes.append(f"{raw_name}: known in UFCStats (0 prior UFC fights)")
                elif n < 3:
                    notes.append(f"{raw_name}: {n} UFC fight{'s' if n > 1 else ''}")
            most_likely = (f"{r.fighter_1 if m['most_likely']['winner'] == 'A' else r.fighter_2} by "
                           f"{METHOD_LABELS[m['most_likely']['method']]} ({m['most_likely']['prob']:.0%})"
                           if m else "—")
            ko_sub_dec = (" / ".join(f"{m['overall'][k]:.0%}" for k in METHOD_LABELS) if m else "—")

        raw_predictions.append(p)
        card_note = str(r.notes).strip() if r.notes is not None and not pd.isna(r.notes) else ""
        rows.append({
            "segment": r.segment, "Weight class": r.weight_class,
            "Fighter 1": r.fighter_1, "F1 win": prob_a, "F2 win": prob_b, "Fighter 2": r.fighter_2,
            "Most likely result": most_likely,
            "KO / Sub / Dec": ko_sub_dec,
            "Bout": f"{r.weight_class} · {scheduled_rounds} rds" + (" · title" if is_title else ""),
            # structured bout context, kept for the Open-in-Predict callback (never parsed from "Bout")
            "scheduled_rounds": scheduled_rounds, "is_title": is_title,
            "Notes": "; ".join(notes + ([card_note] if card_note else [])) or "—",
            "id_1": res_1.prediction_fighter_id, "id_2": res_2.prediction_fighter_id,
            "display_1": res_1.display_name, "display_2": res_2.display_name,
            "status_1": res_1.status.value, "status_2": res_2.status.value,
            "reason_1": res_1.reason, "reason_2": res_2.reason,
            "slot_key_1": bout.slot_key_1, "slot_key_2": bout.slot_key_2,
            "predictable": bout.predictable, "block_reason": bout.block_reason,
            "method_overall": method_overall,
        })
    return pd.DataFrame(rows), bouts, stale_keys, raw_predictions


def card_predictions(
    card: pd.DataFrame,
    *,
    event_key: str = "",
    manual_overrides: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, list, list[str]]:
    preds, bouts, stale_keys, _ = evaluate_card_predictions(
        card, event_key=event_key, manual_overrides=manual_overrides,
    )
    return preds, bouts, stale_keys


def _open_bout(display_a: str, display_b: str, weight_class: str, scheduled_rounds: int, is_title: bool):
    """Send a card bout to the Predict tab: clear filters, select both fighters, predict with the
    scheduled bout context, and (re)set the method-section widgets to that context."""
    result = predictor.predict_fight(display_a, display_b, weight_class=weight_class or None,
                                     scheduled_rounds=scheduled_rounds, is_title=is_title)
    st.session_state.update({
        **FILTER_DEFAULTS, "flt_status": "All-time",
        "fighter_a": display_a, "fighter_b": display_b, "main_tabs": "Predict",
        "result": result,
    })
    _sync_method_controls(result)


def _bout_open_label(row: pd.Series) -> str:
    f1 = row["display_1"] if row["status_1"] in ("inferred", "manual") and row["display_1"] else row["Fighter 1"]
    f2 = row["display_2"] if row["status_2"] in ("inferred", "manual") and row["display_2"] else row["Fighter 2"]
    return f"{f1} vs. {f2}"


def _ledger_select_all(slot_keys: tuple[str, ...]) -> None:
    """Select all non-conflicting recordable bouts by stable slot key (never commits to DB)."""
    for sk in slot_keys:
        st.session_state[f"ledger_sel_{sk}"] = True
    st.session_state.pop("ledger_pending_preview", None)


def _ledger_clear_selection(slot_keys: tuple[str, ...]) -> None:
    """Clear all bout recording selections on the current card (never commits to DB)."""
    for sk in slot_keys:
        st.session_state[f"ledger_sel_{sk}"] = False
    st.session_state.pop("ledger_pending_preview", None)


def _fmt_method_summary(method_overall: dict[str, float] | None) -> str:
    if method_overall is None:
        return "— (not modelled)"
    return " / ".join(f"{method_overall[k]:.1%}" for k in METHOD_LABELS)


def _render_ledger_notice() -> None:
    notice = st.session_state.get("ledger_notice")
    if not notice:
        return
    level, message = notice
    if level == "error":
        st.error(message)
    elif level == "warning":
        st.warning(message)
    elif level == "success":
        st.success(message)
    else:
        st.info(message)


def _render_ledger_lifecycle_banner(ledger_cfg, *, key_prefix: str):
    """Inspect local ledger status without creating a DB; render explicit init/migration/error controls.

    Returns ``(ledger, status)`` when the ledger path is configured, or ``(None, None)`` on config error.
    """
    import sqlite3
    from src.forecast_ledger import LedgerError
    from src.local_ledger import open_local_ledger

    st.caption(
        "Local-only SQLite forecast ledger (opt-in on this machine). Recording timestamps come from the "
        "local system clock and are not intended for ephemeral hosted deployments."
    )
    if ledger_cfg.config_error:
        st.error(ledger_cfg.config_error)
        return None, None

    path_label = f"`{ledger_cfg.db_path}`" + (" (configured via server environment)" if ledger_cfg.using_custom_path else " (default local path)")
    st.caption(f"Ledger location (read-only): {path_label}")

    ledger = open_local_ledger(ledger_cfg)
    status = ledger.inspect_status()

    if status.can_initialize:
        st.info(
            f"{status.message} Gidigbo never creates a forecast database automatically during startup, "
            "navigation, or reruns."
        )
        if st.button(
            "Initialize local forecast ledger",
            key=f"ledger_init_{key_prefix}_btn",
            type="primary",
        ):
            try:
                version = ledger.initialize()
            except (LedgerError, sqlite3.Error, OSError) as exc:
                st.error(f"Could not initialize local forecast ledger: {exc}")
            else:
                st.session_state["ledger_notice"] = (
                    "success",
                    f"Initialized local forecast ledger (schema v{version}) at {ledger.db_path}.",
                )
                st.rerun()
        return ledger, status

    if status.can_migrate:
        st.warning(
            f"{status.message} Existing historical records are immutable and will be validated before "
            "upgrading; if any record fails validation, migration rolls back without modifying the database."
        )
        if st.button(
            f"Migrate local forecast ledger (v{status.schema_version} → v{status.target_schema_version})",
            key=f"ledger_migrate_{key_prefix}_btn",
            type="primary",
        ):
            try:
                version = ledger.initialize()
            except (LedgerError, sqlite3.Error, OSError) as exc:
                st.error(f"Local forecast ledger migration failed (database preserved unchanged): {exc}")
            else:
                st.session_state["ledger_notice"] = (
                    "success",
                    f"Migrated local forecast ledger to schema v{version}.",
                )
                st.rerun()
        return ledger, status

    if not status.is_ready:
        st.error(
            f"{status.message} Gidigbo never silently recreates, resets, or deletes an existing ledger database."
        )
        return ledger, status

    return ledger, status


def _render_local_ledger_card_section(
    ledger_cfg,
    *,
    card_snapshot,
    unavailable_reason: str | None = None,
) -> None:
    """Render local forecast recording controls inside the Upcoming Card tab."""
    import sqlite3
    from src.forecast_ledger import (
        EligibilityStatus,
        ForecastValidationError,
        LedgerError,
        MatchupCohort,
        ModelProvenanceError,
        StaleRevisionConflictError,
        format_exclusion_reasons,
    )
    from src.local_ledger import (
        StalePreviewError,
        build_recording_preview,
        commit_recording_preview,
        format_cohort_label,
        validate_pending_preview,
    )

    st.divider()
    st.markdown("##### Local forecast recording")

    if card_snapshot is None and st.session_state.get("ledger_pending_preview") is not None:
        st.session_state.pop("ledger_pending_preview", None)
        reason_text = unavailable_reason or "the fight card is not currently loaded"
        msg = (
            f"Pending forecast preview was invalidated because {reason_text}. "
            "No forecasts were recorded. Load a valid fight card and review a fresh preview."
        )
        if st.session_state.get("ledger_confirm_btn"):
            st.error(msg)
        else:
            st.warning(msg)

    _render_ledger_notice()
    ledger, status = _render_ledger_lifecycle_banner(ledger_cfg, key_prefix="card")

    if ledger is None or status is None or not status.is_ready:
        if st.session_state.pop("ledger_pending_preview", None) is not None:
            st.warning("Pending forecast preview was cleared because the local ledger is not ready.")
        st.session_state["ledger_ui_state"] = {
            "enabled": True,
            "state": None if status is None else status.state.value,
            "is_ready": False,
            "has_pending_preview": False,
            "snapshot_digest": None,
        }
        return

    if card_snapshot is None:
        st.caption("Load an upcoming event card above to select and record pre-event forecasts.")
        st.session_state["ledger_ui_state"] = {
            "enabled": True,
            "state": status.state.value,
            "is_ready": True,
            "has_pending_preview": False,
            "snapshot_digest": None,
        }
        return

    # Distinction between predictable, recordable, expected prospectively eligible (if new), cohort, and blocked.
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Predictable", len(card_snapshot.predictable_bouts))
    m2.metric("Recordable", len(card_snapshot.recordable_bouts))
    m3.metric("Expected eligible (if new)", card_snapshot.expected_prospective_eligible_count)
    m4.metric("Unknown-external cohort", card_snapshot.unknown_external_count)
    m5.metric("Blocked", len(card_snapshot.blocked_bouts))

    if card_snapshot.provenance_error:
        st.error(
            f"Loaded predictor provenance is invalid or unavailable ({card_snapshot.provenance_error}). "
            "Forecast recording is disabled until a valid model and dataset are loaded."
        )

    recordable_bouts = card_snapshot.recordable_bouts
    if recordable_bouts:
        c_all, c_clr, _ = st.columns([2, 2, 6])
        with c_all:
            st.button(
                "Select all recordable",
                key="ledger_select_all_btn",
                width="stretch",
                disabled=len(card_snapshot.non_conflicting_recordable_slot_keys) == 0,
                on_click=_ledger_select_all,
                args=(card_snapshot.non_conflicting_recordable_slot_keys,),
            )
        with c_clr:
            st.button(
                "Clear selection",
                key="ledger_clear_sel_btn",
                width="stretch",
                on_click=_ledger_clear_selection,
                args=(tuple(b.slot_key for b in recordable_bouts),),
            )

        if card_snapshot.conflicting_matchup_ids:
            st.warning(
                "This card contains multiple rows for the same matchup with conflicting details or corner "
                "orientation. Select at most one row per matchup (excluded from 'Select all recordable')."
            )

        st.caption(
            "Checkbox eligibility tags show expected status if recorded as a new forecast now; "
            "existing identical duplicates preserve their original persisted eligibility and timestamp in the preview."
        )
        for bout in recordable_bouts:
            assert bout.preview is not None
            tags: list[str] = []
            if bout.preview.matchup_cohort is MatchupCohort.UNKNOWN_EXTERNAL:
                tags.append("Unknown-external cohort — separate from primary")
            elif bout.preview.matchup_cohort is MatchupCohort.KNOWN_ZERO_HISTORY:
                tags.append("Known UFCStats (0 prior fights)")
            if bout.preview.expected_eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE:
                tags.append("If recorded as new: expected eligible (existing duplicates keep preserved eligibility)")
            else:
                tags.append("If recorded as new: expected excluded (existing duplicates keep preserved eligibility)")
            if bout.has_conflicting_duplicate:
                tags.append("Conflicting duplicate matchup on card")

            chk_label = (
                f"#{bout.card_position} · {bout.matchup_label} ({bout.context_label}) · "
                f"{bout.preview.prob_a:.1%} / {bout.preview.prob_b:.1%} · "
                + " · ".join(tags)
            )
            st.checkbox(chk_label, key=f"ledger_sel_{bout.slot_key}")
    else:
        st.info("No bouts on this card are currently recordable.")

    selected_slot_keys = [
        b.slot_key for b in recordable_bouts if bool(st.session_state.get(f"ledger_sel_{b.slot_key}", False))
    ]

    if card_snapshot.blocked_bouts:
        st.markdown("**Blocked bouts (cannot be recorded)**")
        blocked_df = pd.DataFrame([
            {
                "#": b.card_position,
                "Matchup": b.matchup_label,
                "Predictable": "Yes" if b.predictable else "No",
                "Recordable": "Blocked",
                "Explanation": b.block_reason or "Not recordable",
            }
            for b in card_snapshot.blocked_bouts
        ])
        st.dataframe(blocked_df, hide_index=True, width="stretch")

    # Validate any existing pending preview against the CURRENT live card, selection, and config
    # BEFORE allowing confirmation.
    pending = st.session_state.get("ledger_pending_preview")
    if pending is not None:
        is_valid, stale_reasons = validate_pending_preview(
            pending,
            current_config=ledger_cfg,
            current_snapshot=card_snapshot,
            current_selected_slot_keys=selected_slot_keys,
        )
        if not is_valid:
            st.session_state.pop("ledger_pending_preview", None)
            pending = None
            reason_summary = " ".join(stale_reasons)
            msg = (
                f"Pending forecast preview was invalidated ({reason_summary}) "
                "No forecasts were recorded. Please review a refreshed preview."
            )
            if st.session_state.get("ledger_confirm_btn"):
                st.error(msg)
            else:
                st.warning(msg)

    preview_clicked = st.button(
        "Preview forecast recording",
        key="ledger_preview_btn",
        type="primary",
        disabled=(len(selected_slot_keys) == 0 or card_snapshot.provenance is None),
    )
    if preview_clicked:
        st.session_state.pop("ledger_notice", None)
        st.session_state.pop("ledger_last_result", None)
        try:
            pending = build_recording_preview(
                snapshot=card_snapshot,
                selected_slot_keys=selected_slot_keys,
                ledger=ledger,
                ledger_config=ledger_cfg,
                predictor=predictor,
            )
        except (ForecastValidationError, ModelProvenanceError, LedgerError, sqlite3.Error, OSError) as exc:
            st.session_state.pop("ledger_pending_preview", None)
            pending = None
            st.error(f"Could not prepare forecast recording preview: {exc}")
        else:
            st.session_state["ledger_pending_preview"] = pending

    if pending is not None:
        st.markdown("###### Forecast recording preview (confirmation required — nothing written yet)")
        st.info(
            f"Preview evaluated at `{pending.preview_generated_at_utc}`. Preview eligibility is **not "
            "authoritative** — final UTC recording timestamps and prospective eligibility are determined "
            "by the ledger inside the SQLite write transaction when you confirm."
        )
        st.caption(
            f"Event: **{pending.event_name}** ({pending.scheduled_date}, source: `{pending.event_source_ref or 'name'}`, "
            f"event_id: `{pending.event_id}`) · "
            f"Model: `{pending.provenance.model_type}` v{pending.provenance.model_version} "
            f"(fingerprint `{pending.provenance.model_artifact_fingerprint[:16]}…`) · "
            f"Dataset: `{pending.provenance.data_source_commit[:12]}` "
            f"(fights ≤ {pending.provenance.latest_historical_fight_date}, as_of {pending.provenance.predictor_as_of_date}) · "
            f"Snapshot: `{pending.card_snapshot_digest[:12]}`"
        )
        st.caption(
            f"Planned batch ({len(pending.items)} selected): "
            f"{pending.expected_new_count} new · {pending.expected_revision_count} revision(s) · "
            f"{pending.expected_duplicate_count} duplicate(s) · "
            f"{pending.expected_prospective_eligible_count} expected eligible · "
            f"{pending.expected_excluded_count} expected excluded · "
            f"{pending.unknown_external_count} unknown-external cohort"
        )

        if pending.expected_new_or_revised_excluded_count > 0:
            excl_lines = [
                f"- **{item.matchup_label}**: {format_exclusion_reasons(item.effective_exclusion_reasons)}"
                for item in pending.items
                if (not item.is_duplicate)
                and item.effective_eligibility_status is EligibilityStatus.EXCLUDED
            ]
            st.warning(
                f"{pending.expected_new_or_revised_excluded_count} selected new/revised forecast(s) are "
                "expected to be stored as **excluded from prospective evaluation** "
                "(valid snapshot stored with exclusion status):\n"
                + "\n".join(excl_lines)
            )

        if pending.existing_excluded_duplicate_count > 0:
            dup_excl_lines = [
                f"- **{item.matchup_label}** (rev {item.existing_head_revision}, recorded `{item.existing_head_recorded_at_utc}`): "
                f"{format_exclusion_reasons(item.effective_exclusion_reasons)}"
                for item in pending.items
                if item.is_duplicate
                and item.effective_eligibility_status is EligibilityStatus.EXCLUDED
            ]
            st.info(
                f"{pending.existing_excluded_duplicate_count} selected duplicate forecast(s) match an "
                "already-excluded head revision (no new revision will be created; original excluded record preserved):\n"
                + "\n".join(dup_excl_lines)
            )

        if pending.unknown_external_count > 0:
            st.info(
                f"{pending.unknown_external_count} selected forecast(s) include fighter(s) absent from "
                "UFCStats and will be recorded in the **unknown_external** cohort (kept separate from the "
                "primary evaluation cohort)."
            )

        preview_rows = []
        for item in pending.items:
            pv = item.preview
            ctx_txt = f"{pv.weight_class} · {pv.scheduled_rounds} rds" + (" · title" if pv.is_title else "")
            if item.is_duplicate:
                elig_display = (
                    f"{item.effective_eligibility_status.value} "
                    f"(existing rev {item.existing_head_revision} preserved)"
                )
                orig_ts_display = item.existing_head_recorded_at_utc or "—"
            else:
                elig_display = f"{item.effective_eligibility_status.value} (provisional)"
                orig_ts_display = "— (stamped on commit)"
            preview_rows.append({
                "Matchup": item.matchup_label,
                "Fighter matching": f"A: {item.fighter_a_resolution_note} | B: {item.fighter_b_resolution_note}",
                "Context": ctx_txt,
                "Win probs (A / B)": f"{pv.prob_a:.1%} / {pv.prob_b:.1%}",
                "Method (KO / Sub / Dec)": _fmt_method_summary(pv.method_overall),
                "Cohort": format_cohort_label(pv.matchup_cohort),
                "Cutoff (UTC)": f"{pv.eligibility_cutoff_utc} ({pv.eligibility_cutoff_source.value})",
                "Expected eligibility (preview)": elig_display,
                "Original recorded (UTC)": orig_ts_display,
                "Exclusion / warning": format_exclusion_reasons(item.effective_exclusion_reasons) or "—",
                "Expected ledger action": item.expected_action_label,
            })
        st.dataframe(pd.DataFrame(preview_rows), hide_index=True, width="stretch")

        c_conf, c_canc, _ = st.columns([3, 2, 5])
        with c_conf:
            confirm_clicked = st.button(
                "Confirm & record forecasts",
                key="ledger_confirm_btn",
                type="primary",
                width="stretch",
            )
        with c_canc:
            cancel_clicked = st.button(
                "Cancel preview",
                key="ledger_cancel_btn",
                width="stretch",
            )

        if cancel_clicked:
            st.session_state.pop("ledger_pending_preview", None)
            st.session_state["ledger_notice"] = (
                "info",
                "Forecast recording cancelled. No records were written to the local ledger.",
            )
            st.rerun()

        if confirm_clicked:
            try:
                summary = commit_recording_preview(
                    pending,
                    current_config=ledger_cfg,
                    current_snapshot=card_snapshot,
                    current_selected_slot_keys=selected_slot_keys,
                    ledger=ledger,
                    predictor=predictor,
                )
            except (StalePreviewError, StaleRevisionConflictError, ModelProvenanceError) as exc:
                st.session_state.pop("ledger_pending_preview", None)
                st.session_state["ledger_notice"] = (
                    "error",
                    f"Forecast recording rejected (no rows written): {exc}",
                )
                st.rerun()
            except (LedgerError, sqlite3.Error, OSError) as exc:
                st.session_state.pop("ledger_pending_preview", None)
                st.session_state["ledger_notice"] = (
                    "error",
                    f"Forecast recording failed and rolled back cleanly (no rows written): {exc}",
                )
                st.rerun()
            else:
                st.session_state.pop("ledger_pending_preview", None)
                st.session_state.pop("ledger_notice", None)
                st.session_state["ledger_last_result"] = summary
                st.rerun()

    last_result = st.session_state.get("ledger_last_result")
    if last_result is not None and last_result.ledger_config_key == ledger_cfg.config_key:
        st.markdown("###### Last recorded batch (persisted)")
        ts_note = f" at `{last_result.batch_recorded_at_utc}`" if last_result.batch_recorded_at_utc else " (all deduplicated)"
        st.success(
            f"Recorded for **{last_result.event_name}** ({last_result.scheduled_date}){ts_note}: "
            f"**{last_result.new_forecast_count}** new · "
            f"**{last_result.revision_count}** revision(s) · "
            f"**{last_result.deduplicated_count}** deduplicated · "
            f"**{last_result.prospective_eligible_count}** prospectively eligible · "
            f"**{last_result.excluded_count}** excluded · "
            f"**{last_result.unknown_external_count}** unknown-external cohort · "
            f"**{last_result.blocked_count}** blocked · "
            f"**{last_result.unselected_recordable_count}** unselected."
        )
        if last_result.eligibility_changes:
            st.warning(
                "Final persisted eligibility differed from preview:\n"
                + "\n".join(f"- {msg}" for msg in last_result.eligibility_changes)
            )
        persisted_rows = []
        for out in last_result.outcomes:
            wr = out.write_result
            rec = wr.record
            if wr.deduplicated:
                action_str = f"Deduplicated (rev {rec.revision_number})"
            elif rec.revision_number == 1:
                action_str = "New (rev 1)"
            else:
                action_str = f"Revision (rev {rec.revision_number})"
            persisted_rows.append({
                "Recorded (UTC)": rec.recorded_at_utc,
                "Matchup": f"{rec.fighter_a_name} vs. {rec.fighter_b_name}",
                "Result": action_str,
                "Eligibility": rec.eligibility_status.value,
                "Exclusion explanation": format_exclusion_reasons(rec.exclusion_reasons) or "—",
                "Cohort": format_cohort_label(rec.matchup_cohort),
                "Forecast ID": rec.forecast_id,
                "Matchup ID": rec.matchup_id,
            })
        st.dataframe(pd.DataFrame(persisted_rows), hide_index=True, width="stretch")

    st.session_state["ledger_ui_state"] = {
        "enabled": True,
        "state": status.state.value,
        "is_ready": True,
        "has_pending_preview": pending is not None,
        "snapshot_digest": card_snapshot.snapshot_digest,
        "recordable_slot_keys": [b.slot_key for b in recordable_bouts],
        "blocked_count": len(card_snapshot.blocked_bouts),
        "selected_slot_keys": list(selected_slot_keys),
    }


def _render_local_ledger_history_tab(ledger_cfg) -> None:
    """Render the local-only, read-only Forecast History tab."""
    import math
    import sqlite3
    from src.forecast_ledger import (
        EligibilityStatus,
        LedgerError,
        MatchupCohort,
        format_exclusion_reasons,
    )
    from src.local_ledger import format_cohort_label

    st.markdown("#### Forecast history (local read-only)")
    ledger, status = _render_ledger_lifecycle_banner(ledger_cfg, key_prefix="hist")

    if ledger is None or status is None or not status.is_ready:
        st.session_state["ledger_history_state"] = {
            "is_ready": False,
            "total_ledger_forecasts": 0,
            "total_matching": 0,
            "visible_forecast_ids": [],
        }
        return

    try:
        events_list = ledger.list_events()
    except (LedgerError, sqlite3.Error, OSError) as exc:
        st.error(f"Could not read local forecast history: {exc}")
        return

    event_options = ["__all__"] + [ev.event_id for ev in events_list]
    event_labels = {
        "__all__": "All events",
        **{ev.event_id: f"{ev.event_name} · {ev.scheduled_date}" for ev in events_list},
    }
    if st.session_state.get("hist_event") not in event_options:
        st.session_state["hist_event"] = "__all__"

    c1, c2, c3 = st.columns([3, 3, 2])
    with c1:
        sel_event = st.selectbox("Filter by event", event_options, key="hist_event", format_func=event_labels.get)
    with c2:
        fighter_q = st.text_input(
            "Filter by fighter",
            key="hist_fighter",
            placeholder="Fighter name or ID",
        )
    with c3:
        elig_labels = {
            "all": "All eligibility",
            EligibilityStatus.PROSPECTIVE_ELIGIBLE.value: "Prospectively eligible",
            EligibilityStatus.EXCLUDED.value: "Excluded",
        }
        sel_elig = st.selectbox("Eligibility", list(elig_labels), key="hist_eligibility", format_func=elig_labels.get)

    c4, c5, c6, c7 = st.columns([3, 3, 2, 2])
    with c4:
        cohort_labels = {
            "all": "All cohorts",
            MatchupCohort.KNOWN_WITH_HISTORY.value: format_cohort_label(MatchupCohort.KNOWN_WITH_HISTORY),
            MatchupCohort.KNOWN_ZERO_HISTORY.value: format_cohort_label(MatchupCohort.KNOWN_ZERO_HISTORY),
            MatchupCohort.UNKNOWN_EXTERNAL.value: format_cohort_label(MatchupCohort.UNKNOWN_EXTERNAL),
        }
        sel_cohort = st.selectbox("Cohort", list(cohort_labels), key="hist_cohort", format_func=cohort_labels.get)
    with c5:
        rev_labels = {
            "all": "All revisions (full history)",
            "current": "Current revisions only",
            "superseded": "Superseded revisions only",
        }
        sel_rev_scope = st.selectbox("Revisions", list(rev_labels), key="hist_revision_scope", format_func=rev_labels.get)
    with c6:
        page_size = st.selectbox("Rows per page", [25, 50, 100], key="hist_page_size")

    current_only = True if sel_rev_scope == "current" else (False if sel_rev_scope == "superseded" else None)
    ev_filter = None if sel_event == "__all__" else sel_event
    elig_filter = None if sel_elig == "all" else sel_elig
    cohort_filter = None if sel_cohort == "all" else sel_cohort

    requested_page = int(st.session_state.get("hist_page") or 1)
    if requested_page < 1:
        requested_page = 1

    try:
        page = ledger.query_forecast_history(
            event_id=ev_filter,
            fighter_query=fighter_q or None,
            eligibility_status=elig_filter,
            matchup_cohort=cohort_filter,
            current_only=current_only,
            limit=int(page_size),
            offset=(requested_page - 1) * int(page_size),
        )
        total_pages = max(1, math.ceil(page.total_count / int(page_size))) if page.total_count else 1
        if requested_page > total_pages:
            requested_page = 1
            st.session_state["hist_page"] = 1
            page = ledger.query_forecast_history(
                event_id=ev_filter,
                fighter_query=fighter_q or None,
                eligibility_status=elig_filter,
                matchup_cohort=cohort_filter,
                current_only=current_only,
                limit=int(page_size),
                offset=0,
            )
    except (LedgerError, sqlite3.Error, OSError) as exc:
        st.error(f"Could not query local forecast history: {exc}")
        return

    with c7:
        page_choices = list(range(1, total_pages + 1))
        if st.session_state.get("hist_page") not in page_choices:
            st.session_state["hist_page"] = 1
        cur_page = st.selectbox("Page", page_choices, key="hist_page", format_func=lambda p: f"Page {p} of {total_pages}")

    if cur_page != requested_page:
        page = ledger.query_forecast_history(
            event_id=ev_filter,
            fighter_query=fighter_q or None,
            eligibility_status=elig_filter,
            matchup_cohort=cohort_filter,
            current_only=current_only,
            limit=int(page_size),
            offset=(int(cur_page) - 1) * int(page_size),
        )

    st.session_state["ledger_history_state"] = {
        "is_ready": True,
        "total_ledger_forecasts": page.total_ledger_forecasts,
        "total_matching": page.total_count,
        "page": int(cur_page),
        "total_pages": total_pages,
        "visible_forecast_ids": [e.record.forecast_id for e in page.entries],
        "visible_revisions": [
            {
                "forecast_id": e.record.forecast_id,
                "matchup_id": e.record.matchup_id,
                "revision_number": e.record.revision_number,
                "is_current_revision": e.is_current_revision,
                "latest_revision_number": e.latest_revision_number,
                "recorded_at_utc": e.record.recorded_at_utc,
                "eligibility_status": e.record.eligibility_status.value,
                "matchup_cohort": e.record.matchup_cohort.value,
            }
            for e in page.entries
        ],
    }

    if page.total_ledger_forecasts == 0:
        st.info(
            "No forecasts have been recorded in this local ledger yet. "
            "Use the **Upcoming Card** tab to preview and record forecasts."
        )
        return

    if page.total_count == 0:
        st.info(f"No forecast records match the current filters ({page.total_ledger_forecasts} total in ledger).")
        return

    start_idx = page.offset + 1
    end_idx = page.offset + len(page.entries)
    st.caption(
        f"Showing {start_idx}–{end_idx} of {page.total_count} matching forecast record(s) "
        f"({page.total_ledger_forecasts} total in ledger) · read-only historical snapshots preserved verbatim."
    )

    hist_rows = []
    for entry in page.entries:
        rec = entry.record
        rev_status = (
            f"rev {rec.revision_number} · Current"
            if entry.is_current_revision
            else f"rev {rec.revision_number} · Superseded (latest rev {entry.latest_revision_number})"
        )
        ctx_txt = f"{rec.weight_class} · {rec.scheduled_rounds} rds" + (" · title" if rec.is_title else "")
        hist_rows.append({
            "Recorded (UTC)": rec.recorded_at_utc,
            "Event": rec.event_name,
            "Scheduled date": rec.scheduled_date,
            "Matchup": f"{rec.fighter_a_name} vs. {rec.fighter_b_name}",
            "Orientation": rec.original_orientation.value,
            "Revision": rev_status,
            "P(A)": f"{rec.prob_a:.1%}",
            "P(B)": f"{rec.prob_b:.1%}",
            "Method (KO/Sub/Dec)": _fmt_method_summary(rec.method_overall),
            "Context": ctx_txt,
            "Cohort": format_cohort_label(rec.matchup_cohort),
            "Eligibility": rec.eligibility_status.value,
            "Exclusion explanation": format_exclusion_reasons(rec.exclusion_reasons) or "—",
            "Model": f"{rec.model_type} · {rec.model_artifact_fingerprint[:12]}",
            "Dataset": f"{rec.data_source_commit[:10]} (≤ {rec.latest_historical_fight_date})",
            "Forecast ID": rec.forecast_id,
        })
    st.dataframe(pd.DataFrame(hist_rows), hide_index=True, width="stretch")

    # Read-only detailed snapshot and revision-chain inspector for one visible record.
    inspect_ids = [e.record.forecast_id for e in page.entries]
    inspect_map = {e.record.forecast_id: e for e in page.entries}
    if st.session_state.get("hist_inspect_forecast") not in inspect_map:
        st.session_state["hist_inspect_forecast"] = inspect_ids[0]

    def _inspect_label(fid: str) -> str:
        e = inspect_map[fid]
        r = e.record
        state_lbl = "Current" if e.is_current_revision else "Superseded"
        return f"{r.fighter_a_name} vs. {r.fighter_b_name} · rev {r.revision_number} ({state_lbl}) · {r.recorded_at_utc}"

    selected_fid = st.selectbox(
        "Inspect stored forecast snapshot",
        inspect_ids,
        key="hist_inspect_forecast",
        format_func=_inspect_label,
    )
    sel_entry = inspect_map[selected_fid]
    rec = sel_entry.record

    st.markdown(
        f"**Snapshot `{rec.forecast_id}`** · Matchup `{rec.matchup_id}` · "
        f"Revision **{rec.revision_number}** ({'Current' if sel_entry.is_current_revision else 'Superseded'}) · "
        f"Recorded `{rec.recorded_at_utc}`"
    )
    st.caption(
        f"Event `{rec.event_id}` ({rec.event_name}, {rec.scheduled_date}, source `{rec.event_source_ref or 'name'}`) · "
        f"Orientation `{rec.original_orientation.value}` · "
        f"Fighter A: `{rec.fighter_a_id}` ({rec.fighter_a_resolution_status.value}, {rec.fighter_a_prior_fights} prior fights, {rec.fighter_a_history_cohort.value}) · "
        f"Fighter B: `{rec.fighter_b_id}` ({rec.fighter_b_resolution_status.value}, {rec.fighter_b_prior_fights} prior fights, {rec.fighter_b_history_cohort.value})"
    )
    st.caption(
        f"Exact stored probabilities: P(A)={rec.prob_a!r}, P(B)={rec.prob_b!r} · "
        f"Method overall={rec.method_overall!r} · "
        f"Rounds distance={rec.round_distance_prob!r}, by_round={rec.round_probs!r}"
    )
    st.caption(
        f"Provenance: model `{rec.model_type}` v{rec.model_version}, "
        f"fingerprint `{rec.model_artifact_fingerprint}`, "
        f"dataset commit `{rec.data_source_commit}`, "
        f"latest historical fight `{rec.latest_historical_fight_date}`, "
        f"predictor as-of `{rec.predictor_as_of_date}`, "
        f"trained_at_utc `{rec.model_trained_at_utc}`, "
        f"app_git_revision `{rec.app_git_revision}`"
    )
    st.caption(
        f"Eligibility: `{rec.eligibility_status.value}` · "
        f"cutoff `{rec.eligibility_cutoff_utc}` ({rec.eligibility_cutoff_source.value}) · "
        f"historical_replay={rec.is_historical_replay} · "
        f"exclusion={format_exclusion_reasons(rec.exclusion_reasons) or 'none'}"
    )

    if st.session_state.get("hist_chain_matchup_id") != rec.matchup_id:
        st.session_state["hist_chain_matchup_id"] = rec.matchup_id
        st.session_state["hist_chain_page"] = 1

    if sel_entry.latest_revision_number > 1:
        st.markdown("**Matchup revision history (paginated)**")
        rc1, rc2, _ = st.columns([2, 2, 6])
        with rc1:
            chain_page_size = st.selectbox(
                "Revisions per page",
                [10, 25, 50],
                index=1,
                key="hist_chain_page_size",
            )
        req_chain_page = int(st.session_state.get("hist_chain_page") or 1)
        if req_chain_page < 1:
            req_chain_page = 1
        try:
            chain_page = ledger.query_forecast_history(
                matchup_id=rec.matchup_id,
                limit=int(chain_page_size),
                offset=(req_chain_page - 1) * int(chain_page_size),
            )
            chain_total_pages = max(1, math.ceil(chain_page.total_count / int(chain_page_size))) if chain_page.total_count else 1
            if req_chain_page > chain_total_pages:
                req_chain_page = 1
                st.session_state["hist_chain_page"] = 1
                chain_page = ledger.query_forecast_history(
                    matchup_id=rec.matchup_id,
                    limit=int(chain_page_size),
                    offset=0,
                )
        except (LedgerError, sqlite3.Error, OSError) as exc:
            st.error(f"Could not query matchup revision history: {exc}")
            return

        with rc2:
            chain_page_choices = list(range(1, chain_total_pages + 1))
            if st.session_state.get("hist_chain_page") not in chain_page_choices:
                st.session_state["hist_chain_page"] = 1
            cur_chain_page = st.selectbox(
                "Revision page",
                chain_page_choices,
                key="hist_chain_page",
                format_func=lambda p: f"Page {p} of {chain_total_pages}",
            )

        if cur_chain_page != req_chain_page:
            chain_page = ledger.query_forecast_history(
                matchup_id=rec.matchup_id,
                limit=int(chain_page_size),
                offset=(int(cur_chain_page) - 1) * int(chain_page_size),
            )

        c_start = chain_page.offset + 1 if chain_page.entries else 0
        c_end = chain_page.offset + len(chain_page.entries)
        st.caption(
            f"Showing revisions {c_start}–{c_end} of {chain_page.total_count} for matchup `{rec.matchup_id}` "
            f"(newest revision first; current head is rev {sel_entry.latest_revision_number})."
        )
        chain_df = pd.DataFrame([
            {
                "Revision": (
                    f"rev {ce.record.revision_number} (Current)"
                    if ce.is_current_revision
                    else f"rev {ce.record.revision_number} (Superseded; latest rev {ce.latest_revision_number})"
                ),
                "Recorded (UTC)": ce.record.recorded_at_utc,
                "Matchup": f"{ce.record.fighter_a_name} vs. {ce.record.fighter_b_name}",
                "Orientation": ce.record.original_orientation.value,
                "Context": f"{ce.record.weight_class} · {ce.record.scheduled_rounds} rds" + (" · title" if ce.record.is_title else ""),
                "P(A) / P(B)": f"{ce.record.prob_a:.6f} / {ce.record.prob_b:.6f}",
                "Eligibility": ce.record.eligibility_status.value,
                "Supersedes": ce.record.supersedes_forecast_id or "— (root)",
                "Forecast ID": ce.record.forecast_id,
            }
            for ce in chain_page.entries
        ])
        st.dataframe(chain_df, hide_index=True, width="stretch")

        st.session_state["ledger_history_state"]["revision_chain"] = {
            "matchup_id": rec.matchup_id,
            "total_revisions": chain_page.total_count,
            "page": int(cur_chain_page),
            "total_pages": chain_total_pages,
            "page_size": int(chain_page_size),
            "latest_revision_number": sel_entry.latest_revision_number,
            "visible_revision_numbers": [ce.record.revision_number for ce in chain_page.entries],
            "visible_forecast_ids": [ce.record.forecast_id for ce in chain_page.entries],
            "current_flags": [ce.is_current_revision for ce in chain_page.entries],
        }
    else:
        st.session_state["ledger_history_state"]["revision_chain"] = None


with tab_card:
    st.markdown("#### Upcoming card")
    st.caption("Scheduled events and bouts come from Wikipedia, fetched only when you ask, and cached "
               "for an hour. Cards change often, so check official sources before relying on them.")
    _card_snapshot = None
    _card_unavailable_reason: str | None = None
    if not st.session_state.get("upcoming_on"):
        _card_unavailable_reason = "upcoming events have not been loaded"
        st.button("Load upcoming events", icon=":material/event:", type="primary",
                  on_click=lambda: st.session_state.update(upcoming_on=True))
    else:
        try:
            events = cached_events()
        except Exception as exc:  # network down, API change, ...
            events = None
            _card_unavailable_reason = f"scheduled events failed to load ({exc})"
            st.error(f"Could not fetch scheduled events from Wikipedia ({exc}).")
        if events is not None and events.empty:
            _card_unavailable_reason = "no scheduled events were returned"
            st.info("No scheduled events found.")
        elif events is not None:
            if st.session_state.get("card_event") not in range(len(events)):
                st.session_state.pop("card_event", None)
            c_ev, c_refresh = st.columns([5, 1], vertical_alignment="bottom")
            with c_ev:
                ev_i = st.selectbox("Event", range(len(events)), key="card_event",
                                    format_func=lambda i: f"{events.event[i]}  ·  {events.date[i]:%a %d %b %Y}")
            with c_refresh:
                if st.button("Refresh", icon=":material/refresh:", width="stretch"):
                    cached_events.clear()
                    cached_card.clear()
                    if st.session_state.pop("ledger_pending_preview", None) is not None:
                        st.session_state["ledger_notice"] = (
                            "warning",
                            "Pending forecast preview was cleared because the fight card was refreshed. "
                            "Review a refreshed preview before recording.",
                        )
                    st.rerun()
            event = events.iloc[ev_i]
            try:
                card = cached_card(event.page)
            except Exception as exc:
                card = None
                _card_unavailable_reason = f"the fight card for {event.event} failed to load ({exc})"
                st.error(f"Could not fetch the fight card for {event.event} ({exc}).")
            if card is not None and card.empty:
                _card_unavailable_reason = f"no bouts are currently listed for {event.event}"
                st.info("No bouts announced on Wikipedia for this event yet.")
            elif card is not None:
                from src.identity import ResolutionStatus, make_event_key

                event_key = make_event_key(event.page, event.event, event.date)
                overrides = st.session_state.setdefault("card_identity_overrides", {})
                preds, bouts, stale_keys, raw_predictions = evaluate_card_predictions(
                    card, event_key=event_key, manual_overrides=overrides,
                )
                for sk in stale_keys:
                    overrides.pop(sk, None)
                    st.session_state[f"id_pick_{sk}"] = ""

                if LOCAL_LEDGER_ENABLED and LOCAL_LEDGER_CONFIG is not None:
                    from src.local_ledger import build_card_forecast_snapshot, build_event_ref

                    _card_snapshot = build_card_forecast_snapshot(
                        event_key=event_key,
                        event_ref=build_event_ref(event.event, event.date, event.page),
                        preds_df=preds,
                        bouts=bouts,
                        raw_predictions=raw_predictions,
                        predictor=predictor,
                    )

                st.session_state["card_state"] = {
                    "event_key": event_key,
                    "event": event.event,
                    "stale_keys_cleared": list(stale_keys),
                    "bouts": [
                        {
                            "bout_index": int(idx),
                            "weight_class": row["Weight class"],
                            "fighter_1": row["Fighter 1"],
                            "fighter_2": row["Fighter 2"],
                            "slot_key_1": bout.slot_key_1,
                            "slot_key_2": bout.slot_key_2,
                            "id_1": bout.res_1.prediction_fighter_id,
                            "id_2": bout.res_2.prediction_fighter_id,
                            "display_1": bout.res_1.display_name,
                            "display_2": bout.res_2.display_name,
                            "status_1": bout.res_1.status.value,
                            "status_2": bout.res_2.status.value,
                            "predictable": bool(bout.predictable),
                            "block_reason": bout.block_reason,
                            "prob_a": None if pd.isna(row["F1 win"]) else float(row["F1 win"]),
                            "prob_b": None if pd.isna(row["F2 win"]) else float(row["F2 win"]),
                            "method_overall": row["method_overall"],
                            "scheduled_rounds": int(row["scheduled_rounds"]),
                            "is_title": bool(row["is_title"]),
                        }
                        for (idx, row), bout in zip(preds.iterrows(), bouts)
                    ],
                }

                days = (event.date - pd.Timestamp.today().date()).days
                when = "today" if days == 0 else f"in {days} day{'s' if days != 1 else ''}"
                st.markdown(f"**{event.event}** · {event.date:%A %d %B %Y} ({when}) · {len(preds)} bouts")

                n_ambig = sum(1 for b in bouts if b.res_1.is_ambiguous or b.res_2.is_ambiguous)
                n_unannounced = sum(
                    1 for b in bouts
                    if b.res_1.is_unannounced_placeholder or b.res_2.is_unannounced_placeholder
                )
                n_invalid = sum(
                    1 for b in bouts
                    if (not b.predictable)
                    and not (b.res_1.is_ambiguous or b.res_2.is_ambiguous)
                    and not (b.res_1.is_unannounced_placeholder or b.res_2.is_unannounced_placeholder)
                )
                inferred_msgs = []
                for idx, b in enumerate(bouts):
                    bout_title = f"{preds.at[idx, 'Fighter 1']} vs. {preds.at[idx, 'Fighter 2']}"
                    for res in (b.res_1, b.res_2):
                        if res.status is ResolutionStatus.INFERRED:
                            inferred_msgs.append(f"{res.input_name} ({bout_title}): {res.reason}")
                if n_ambig:
                    st.warning(
                        f"{n_ambig} bout{'s have' if n_ambig != 1 else ' has'} ambiguous fighter "
                        "identities. Predictions are withheld until you select the intended fighter below."
                    )
                if n_unannounced:
                    st.info(
                        f"{n_unannounced} bout{'s were' if n_unannounced != 1 else ' was'} withheld because "
                        "an opponent has not been announced yet."
                    )
                if n_invalid:
                    st.error(
                        f"{n_invalid} bout{'s were' if n_invalid != 1 else ' was'} withheld because of a "
                        "missing/unusable fighter name or duplicate fighter assignment."
                    )
                if inferred_msgs:
                    st.info("Inferred fighter identities: " + " · ".join(inferred_msgs))

                show_cols = ["Bout", "Fighter 1", "F1 win", "F2 win", "Fighter 2", "Most likely result",
                             "KO / Sub / Dec", "Notes"]
                pct = dict(format="percent", min_value=0.0, max_value=1.0)
                for segment, part in preds.groupby("segment", sort=False):
                    if segment:
                        st.markdown(f"<span class='fp-label'>{segment}</span>", unsafe_allow_html=True)
                    st.dataframe(
                        part[show_cols], hide_index=True, width="stretch",
                        height=35 * (len(part) + 1) + 3,  # show every bout, no inner scrolling
                        column_config={
                            "Bout": st.column_config.TextColumn(width="medium"),
                            "F1 win": st.column_config.ProgressColumn("F1 win", color=RED, width="small", **pct),
                            "F2 win": st.column_config.ProgressColumn("F2 win", color=GOLD, width="small", **pct),
                            "KO / Sub / Dec": st.column_config.TextColumn(width=125),
                            "Notes": st.column_config.TextColumn(width="medium"),
                        })

                resolution_slots = []
                for idx, b in enumerate(bouts):
                    bout_title = f"{preds.at[idx, 'Fighter 1']} vs. {preds.at[idx, 'Fighter 2']} ({preds.at[idx, 'Weight class']})"
                    dup_err = (not b.predictable and b.block_reason and "same fighter" in b.block_reason.lower())
                    corners = []
                    for side_num, raw_name, sk, auto_res, eff_res in (
                        (1, preds.at[idx, "Fighter 1"], b.slot_key_1, b.auto_1, b.res_1),
                        (2, preds.at[idx, "Fighter 2"], b.slot_key_2, b.auto_2, b.res_2),
                    ):
                        if auto_res.has_alternatives:
                            corners.append((side_num, raw_name, sk, auto_res, eff_res))
                    if corners or dup_err:
                        resolution_slots.append((bout_title, b, dup_err, corners))

                if resolution_slots:
                    st.markdown("##### Fighter identity resolution")
                    for bout_title, b, dup_err, corners in resolution_slots:
                        if dup_err:
                            st.error(f"**{bout_title}**: {b.block_reason} Choose a different candidate or clear a selection.")
                        for side_num, raw_name, sk, auto_res, eff_res in corners:
                            wkey = f"id_pick_{sk}"
                            st.session_state[wkey] = overrides.get(sk, "")
                            opts = [""] + [c.fighter_id for c in auto_res.candidates]
                            if auto_res.is_ambiguous:
                                default_lbl = "— Select fighter —"
                                prompt = f"Resolve {raw_name} ({bout_title}, corner {side_num})"
                            else:
                                auto_cand = auto_res.resolved_candidate
                                auto_lbl = auto_cand.label if auto_cand else str(auto_res.fighter_id)
                                default_lbl = f"Auto (inferred): {auto_lbl}"
                                prompt = f"Override inferred {raw_name} ({bout_title}, corner {side_num})"
                            opt_labels = {"": default_lbl, **{c.fighter_id: c.label for c in auto_res.candidates}}
                            c_pick, c_clr = st.columns([5, 1], vertical_alignment="bottom")
                            with c_pick:
                                st.selectbox(
                                    prompt, opts, key=wkey, format_func=opt_labels.get,
                                    on_change=_on_identity_select, args=(sk, wkey),
                                )
                            with c_clr:
                                st.button(
                                    "Clear", key=f"id_clear_{sk}", width="stretch",
                                    disabled=sk not in overrides,
                                    on_click=_clear_identity_override, args=(sk, wkey),
                                )
                            st.caption(eff_res.reason)

                openable = preds[
                    preds["predictable"]
                    & preds["display_1"].notna()
                    & preds["display_2"].notna()
                    & (preds["id_1"] != preds["id_2"])
                ]
                if len(openable):
                    if st.session_state.get("card_bout") not in openable.index:
                        st.session_state.pop("card_bout", None)
                    c_bout, c_open = st.columns([5, 2], vertical_alignment="bottom")
                    with c_bout:
                        b_i = st.selectbox("Full breakdown for a bout", openable.index, key="card_bout",
                                           format_func=lambda i: _bout_open_label(preds.loc[i]))
                    with c_open:
                        st.button("Open in Predict tab", icon=":material/open_in_new:", width="stretch",
                                  on_click=_open_bout,
                                  args=(openable.at[b_i, "display_1"], openable.at[b_i, "display_2"],
                                        openable.at[b_i, "Weight class"], int(openable.at[b_i, "scheduled_rounds"]),
                                        bool(openable.at[b_i, "is_title"])))
                st.markdown(f'<p class="fp-disclaimer">{DISCLAIMER} Fighters not found in UFCStats are '
                            "scored with neutral (league-average) profiles due to limited UFC data — they are not "
                            "necessarily confirmed UFC debutants. Bouts with ambiguous or invalid identities are "
                            "held until resolved.</p>",
                            unsafe_allow_html=True)

    if LOCAL_LEDGER_ENABLED and LOCAL_LEDGER_CONFIG is not None:
        _render_local_ledger_card_section(
            LOCAL_LEDGER_CONFIG,
            card_snapshot=_card_snapshot,
            unavailable_reason=_card_unavailable_reason,
        )


if LOCAL_LEDGER_ENABLED and tab_history is not None and LOCAL_LEDGER_CONFIG is not None:
    with tab_history:
        _render_local_ledger_history_tab(LOCAL_LEDGER_CONFIG)


if LOCAL_LEDGER_ENABLED and tab_settlement is not None and LOCAL_LEDGER_CONFIG is not None:
    with tab_settlement:
        if tab_settlement.open:
            from src.outcome_settlement_ui import render_outcome_settlement_tab

            render_outcome_settlement_tab(LOCAL_LEDGER_CONFIG)


if LOCAL_LEDGER_ENABLED and tab_forecast_perf is not None and LOCAL_LEDGER_CONFIG is not None:
    with tab_forecast_perf:
        if tab_forecast_perf.open:
            from src.prospective_evaluation_ui import render_forecast_performance_tab

            render_forecast_performance_tab(LOCAL_LEDGER_CONFIG)


# --------------------------------------------------------------------------- tab 2: comparison
with tab_compare:
    pa, pb = predictor.profile(fighter_a), predictor.profile(fighter_b)
    fa_, fb_ = pa["features"], pb["features"]
    st.caption("Career-to-date figures use only completed UFC fights in the dataset. Rates are lightly "
               "shrunk toward league averages for fighters with little history.")
    rows = [
        ("Physical", "Age", fmt_num(pa["age"], 1) if pa["age"] else "unknown",
         fmt_num(pb["age"], 1) if pb["age"] else "unknown"),
        ("Physical", "Height", fmt_height(pa["height_in"]), fmt_height(pb["height_in"])),
        ("Physical", "Reach", fmt_inches(pa["reach_in"]), fmt_inches(pb["reach_in"])),
        ("Physical", "Stance", pa["stance"], pb["stance"]),
        ("Record", "UFC record (W-L)", record(pa), record(pb)),
        ("Record", "Prior UFC fights", pa["n_fights"], pb["n_fights"]),
        ("Record", "Wins in last 5", int(fa_["wins_last5"]), int(fb_["wins_last5"])),
        ("Record", "Recent win rate (last 5, shrunk)", fmt_pct(fa_["win_pct_last5"]), fmt_pct(fb_["win_pct_last5"])),
        ("Record", "Current streak", f"{fa_['streak']:+.0f}", f"{fb_['streak']:+.0f}"),
        ("Record", "Opponent-strength rating (Glicko, ± 95% range)", fmt_glicko(fa_), fmt_glicko(fb_)),
        ("Striking", "Sig. strikes landed / min", fmt_num(fa_["slpm"]), fmt_num(fb_["slpm"])),
        ("Striking", "Sig. strikes absorbed / min", fmt_num(fa_["sapm"]), fmt_num(fb_["sapm"])),
        ("Striking", "Sig. strike differential / min", fmt_num(fa_["sig_diff_pm"]), fmt_num(fb_["sig_diff_pm"])),
        ("Striking", "Sig. strike accuracy", fmt_pct(fa_["sig_acc"]), fmt_pct(fb_["sig_acc"])),
        ("Striking", "Sig. strike defence", fmt_pct(fa_["sig_def"]), fmt_pct(fb_["sig_def"])),
        ("Grappling", "Takedowns / 15 min", fmt_num(fa_["td15"]), fmt_num(fb_["td15"])),
        ("Grappling", "Takedown accuracy", fmt_pct(fa_["td_acc"]), fmt_pct(fb_["td_acc"])),
        ("Grappling", "Takedown defence", fmt_pct(fa_["td_def"]), fmt_pct(fb_["td_def"])),
        ("Grappling", "Submission attempts / 15 min", fmt_num(fa_["sub15"]), fmt_num(fb_["sub15"])),
        ("Grappling", "Control time share", fmt_pct(fa_["ctrl_pct"]), fmt_pct(fb_["ctrl_pct"])),
        ("Activity", "Days since last fight", pa["days_since_last"] or "—", pb["days_since_last"] or "—"),
    ]
    # Column keys must be unique even when two different fighters share a real name
    # (e.g. two "Bruno Silva"s) -- display_name is disambiguated, name is not.
    comp = pd.DataFrame(rows, columns=["Category", "Statistic", pa["display_name"], pb["display_name"]]).astype(str)
    st.dataframe(comp, hide_index=True, width="stretch", height=35 * len(comp) + 38)

    chart_stats = [("Strikes landed/min", "slpm"), ("Strikes absorbed/min", "sapm"),
                   ("Takedowns/15", "td15"), ("Sub att/15", "sub15")]
    chart_pcts = [("Strike acc.", "sig_acc"), ("Strike def.", "sig_def"),
                  ("TD acc.", "td_acc"), ("TD def.", "td_def"), ("Control", "ctrl_pct")]
    c1, c2 = st.columns(2)
    for col, stats, title, fmt in [(c1, chart_stats, "Rates", ".2f"), (c2, chart_pcts, "Percentages", ".0%")]:
        fig = go.Figure()
        for p, f, colour in [(pa, fa_, RED), (pb, fb_, GOLD)]:
            fig.add_bar(x=[s[0] for s in stats], y=[f[s[1]] for s in stats], name=p["name"],
                        marker_color=colour, texttemplate=f"%{{y:{fmt}}}", textposition="outside")
        fig.update_layout(title=title, barmode="group")
        if fmt == ".0%":
            fig.update_yaxes(tickformat=".0%", range=[0, 1.1])
        col.plotly_chart(layout(fig, 340), width="stretch")

    r1, r2 = st.columns(2)
    for col, p in [(r1, pa), (r2, pb)]:
        col.markdown(f"**Recent UFC fights — {p['name']}**")
        rf = predictor.recent_fights(p["fighter_id"], 5)
        if rf.empty:
            col.caption("No UFC fights on record.")
        else:
            col.dataframe(rf.drop(columns=["event"]).rename(columns={"sig_str": "sig. str (own / opp)"}).astype(str),
                          hide_index=True, width="stretch")


# --------------------------------------------------------------------------- tab 3: performance
with tab_perf:
    sel = evaluation["selected_model"]
    periods = metadata["periods"]
    tm = metadata["test_metrics"]
    st.markdown(f"**Selected model:** {sel.replace('_', ' ')} &nbsp;·&nbsp; "
                f"**Calibration:** {metadata['calibration_method']} &nbsp;·&nbsp; "
                f"**Trained:** {metadata['trained_at_utc'][:10]}")
    st.caption(evaluation["selection_rule"].capitalize() + ". The test period was used only once, "
               "after the model had been chosen.")

    pf = metadata.get("production_fit") or {}
    if pf.get("refit_on_all_data"):
        st.info(f"**Deployed model:** this configuration refit on all {pf['n_fights']:,} fights from "
                f"{pf['start']} to {pf['end']}, so it also learns from the most recent fights. The metrics "
                f"below come from the evaluation run: trained {periods['train']['start']} → "
                f"{periods['train']['end']}, chosen on {periods['validation']['start']} → "
                f"{periods['validation']['end']}, scored once on {periods['test']['start']} → "
                f"{periods['test']['end']} (`models/evaluated_model.joblib`).")

    policy = metadata.get("staleness_policy")
    if policy:
        # Age = time since the last fight the deployed weights were fit on, NOT since
        # train.py last ran: retraining on unchanged data makes nothing fresher.
        fit_end = pf.get("end") or periods["validation"]["end"]
        age_days = (datetime.now(timezone.utc).date() - datetime.fromisoformat(fit_end).date()).days
        profiles_through = result["as_of"] if result else metadata["data_source"]["latest_fight_date"]
        if pf.get("refit_on_all_data"):
            refresh = ("To refresh it, run `python -m src.fetch_data --latest` then `python -m src.train` "
                       "(the scheduled refresh workflow does this weekly).")
        else:
            refresh = ("To refresh it, move `VALIDATION_START` and `TEST_START` forward in `src/config.py`, "
                       "then run `python -m src.train`; retraining with unchanged split dates refits on the "
                       "same data.")
        if age_days >= policy["retrain_after_days"]:
            st.error(f"The model learned from fights up to {fit_end} ({age_days} days ago), past the "
                     f"{policy['retrain_after_days']}-day retrain guideline. Fighter profiles are current "
                     f"(through {profiles_through}), but the model's weights haven't learned from any fight "
                     f"since {fit_end}. {refresh}")
        elif age_days >= policy["recalibrate_after_days"]:
            st.warning(f"The model learned from fights up to {fit_end} ({age_days} days ago), past the "
                       f"{policy['recalibrate_after_days']}-day recalibration guideline (retrain guideline: "
                       f"{policy['retrain_after_days']} days). {refresh}")
        else:
            st.caption(f"The model learned from fights up to {fit_end} ({age_days} days ago), within the "
                       f"{policy['recalibrate_after_days']}-day recalibration guideline.")

    pcols = st.columns(3)
    for col, key, label in zip(pcols, ["train", "validation", "test"], ["Training", "Validation", "Test"]):
        p = periods[key]
        col.metric(f"{label} period", f"{p['n_fights']:,} fights")
        col.caption(f"{p['start']} → {p['end']}")

    m = st.columns(4)
    m[0].metric("Test accuracy", f"{tm['accuracy']:.1%}")
    m[1].metric("Test log loss", f"{tm['log_loss']:.4f}", help="0.6931 = always predicting 50%. Lower is better.")
    m[2].metric("Test Brier score", f"{tm['brier']:.4f}", help="0.25 = always predicting 50%. Lower is better.")
    m[3].metric("Test ROC-AUC", f"{tm['roc_auc']:.3f}")

    st.subheader("All models on the test period")
    res = pd.DataFrame(evaluation["test_results"])
    res["model"] = res["model"].str.replace("_", " ")
    st.dataframe(res.style.format({"accuracy": "{:.1%}", "log_loss": "{:.4f}", "brier": "{:.4f}",
                                   "roc_auc": "{:.3f}"}), hide_index=True, width="stretch")
    st.caption("Baselines: always 50%; logistic regression on win-rate difference; logistic regression "
               "on experience + win rate. Lower log loss / Brier is better.")

    diag = evaluation["test_diagnostics"][sel]
    g1, g2 = st.columns(2)
    cal = diag["calibration"]
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=STEEL), name="Perfect calibration")
    fig.add_scatter(x=cal["mean_predicted"], y=cal["fraction_positive"], mode="lines+markers",
                    line=dict(color=RED, width=3), name=sel.replace("_", " "))
    fig.update_layout(title="Calibration (test period)", xaxis_title="Predicted P(Fighter A wins)",
                      yaxis_title="Observed win rate")
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    g1.plotly_chart(layout(fig, 380), width="stretch")

    cm = diag["confusion_matrix"]
    fig = go.Figure(go.Heatmap(z=cm["matrix"], x=[f"Pred: {l}" for l in cm["labels"]],
                               y=[f"Actual: {l}" for l in cm["labels"]], colorscale=[[0, "#1d1f24"], [1, RED]],
                               text=cm["matrix"], texttemplate="%{text}", showscale=False))
    fig.update_layout(title="Confusion matrix (threshold 50%)")
    fig.update_yaxes(autorange="reversed")
    g2.plotly_chart(layout(fig, 380), width="stretch")

    h = diag["probability_histogram"]
    edges = h["bin_edges"]
    fig = go.Figure(go.Bar(x=[(edges[i] + edges[i + 1]) / 2 for i in range(len(h["counts"]))], y=h["counts"],
                           width=0.045, marker_color=GOLD))
    fig.update_layout(title="Distribution of predicted P(Fighter A wins), test period",
                      xaxis_title="Predicted probability", yaxis_title="Fights")
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    st.plotly_chart(layout(fig, 300), width="stretch")
    gap = diag.get("mean_abs_reversal_gap_before_symmetrisation")
    if gap is not None:
        st.caption(f"Before symmetric averaging, swapping fighters changed P(A) + P(B) away from 1 by "
                   f"{gap:.4f} on average; the app averages both orientations so the two always sum to 100%.")

    mm = evaluation.get("method_model")
    if mm:
        st.subheader("Method-of-victory model")
        st.caption(f"Multinomial logistic regression for KO/TKO vs submission vs decision, given who wins. "
                   f"Trained on {mm['n_train']:,} fights ({mm['min_train_date'][:4]}–2021, after the shift toward "
                   f"decisions had settled); same chronological split and the same pre-fight features. "
                   f"Regularisation chosen on {mm.get('c_selection', 'validation')}. "
                   f"Scored once on {mm['n_test']:,} test fights.")
        t = mm["test"]
        mt = pd.DataFrame({
            "Model": ["Method model", "Baseline: weight-class method rates", "Baseline: overall method rates"],
            "Log loss": [t["model"]["log_loss"], t["baseline_weight_class_rates"]["log_loss"],
                         t["baseline_overall_rates"]["log_loss"]],
            "Accuracy (top method)": [t["model"]["accuracy"], t["baseline_weight_class_rates"]["accuracy"],
                                      t["baseline_overall_rates"]["accuracy"]],
        })
        m1, m2 = st.columns([3, 2])
        m1.dataframe(mt.style.format({"Log loss": "{:.4f}", "Accuracy (top method)": "{:.1%}"}),
                     hide_index=True, width="stretch")
        shares = pd.DataFrame({"Predicted (avg)": mm["test_mean_predicted"], "Actual": mm["test_actual_share"]})
        shares.index = [METHOD_LABELS[k] for k in shares.index]
        m2.dataframe(shares.style.format("{:.1%}"), width="stretch")
        j = mm.get("test_joint_six_way")
        if j:
            st.caption(f"Full six-way outcome (winner × method) test log loss: {j['model_log_loss']:.3f}, versus "
                       f"{j['baseline_winner_model_x_method_rates_log_loss']:.3f} for the win model × average method "
                       f"rates and {j['baseline_uniform_log_loss']:.3f} for a uniform guess (lower is better).")
        rf = (mm.get("round_of_finish") or {}).get("test")
        if rf:
            st.caption(f"Round of finish (rounds 1–5 or the distance, {rf['n']:,} test fights): log loss "
                       f"{rf['model_log_loss']:.3f} versus {rf['naive_log_loss']:.3f} for historical round rates.")


# --------------------------------------------------------------------------- tab 4: insights
with tab_insights:
    imp = evaluation["importance"]
    perm = imp["group_permutation_log_loss_increase_validation"]
    i1, i2 = st.columns(2)
    pdf = pd.Series(perm).sort_values()
    fig = go.Figure(go.Bar(x=pdf.values, y=pdf.index, orientation="h",
                           marker_color=[RED if v > 0 else STEEL for v in pdf.values]))
    fig.update_layout(title="Feature-group importance (validation)",
                      xaxis_title="Increase in log loss when the group is shuffled")
    i1.plotly_chart(layout(fig, 520), width="stretch")

    coefs = pd.Series(imp["logistic_regression_standardized_coefficients"])
    top = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(15).iloc[::-1]
    fig = go.Figure(go.Bar(x=top.values, y=[c.removesuffix("_diff") + " (A−B)" for c in top.index], orientation="h",
                           marker_color=[RED if v > 0 else GOLD for v in top.values]))
    fig.update_layout(title="Logistic regression: top standardized coefficients",
                      xaxis_title="Log-odds change per 1 SD of the difference (+ favours A)")
    i2.plotly_chart(layout(fig, 520), width="stretch")
    st.caption("Importance reflects what the model relies on given correlated inputs, not causal effects. "
               "Correlated features (e.g. career vs. last-5 striking) share credit unpredictably.")

    st.subheader("How predictions are produced")
    st.markdown(
        """
1. **Pre-fight histories only.** For every historical fight, each fighter's profile is built from fights on
   *strictly earlier* dates: career-to-date, last-3 and last-5 windows for record, striking, grappling,
   finishing and activity. Age is computed on the fight date. For a new matchup, the same code builds each
   fighter's profile as of the day after the latest fight in the data.
2. **Matchup differences.** The model sees Fighter A minus Fighter B for each statistic (reach difference,
   striking-differential difference, …), so it learns about matchups rather than about column positions.
3. **Order-neutral training.** Training fights are randomly but deterministically oriented and also mirrored
   (B vs A), because the source lists the winner first about two-thirds of the time.
4. **Calibration and symmetry.** Raw probabilities are recalibrated on the validation period, then averaged
   over both orientations: P(A) = ½·[p(A,B) + 1 − p(B,A)], so P(A) + P(B) = 100% exactly.
5. **Chronological validation.** Models are trained on older fights, tuned and calibrated on 2022–2023, and
   scored once on 2024 onward, mimicking real forward-looking use.
"""
    )
    st.subheader("Limitations")
    st.markdown(
        """
- **UFC-only history.** UFCStats covers UFC (and a few related) bouts only. Regional, Bellator, PFL, ONE or
  amateur records are invisible, so newly signed fighters look like debutants regardless of experience.
- **Static physical data.** Height, reach, stance and date of birth come from a current snapshot of each
  fighter's profile, not values recorded at fight time.
- **Missing data is not random.** Fighters with short UFC careers are much more likely to have missing reach
  or date of birth. To avoid leaking that future information, missing values are filled with neutral values
  and the model never sees a missing-data flag. Those fighters' predictions are less informed.
- **Not modelled:** weight class, title fights, 5-round bouts, short-notice replacements, weight cuts,
  injuries, camp changes, judging, betting odds and opponent quality (no strength-of-schedule rating).
- **Name matching.** Fight records identify fighters by name; a few renamed or same-named fighters were
  resolved by hand-checked rules, and a handful without profiles have no physical data.
- **Modest accuracy.** MMA is noisy: expect roughly 60–65% winner accuracy, and treat probabilities as
  rough estimates, never as betting advice.
"""
    )
