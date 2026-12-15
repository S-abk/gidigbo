"""Streamlit UI for the fight win-probability model.

Run:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import MODELS_DIR

RED, GOLD, STEEL, GRID = "#d7263d", "#f2b134", "#8a8f98", "#2a2d33"
DISCLAIMER = "These probabilities are statistical model estimates, not guarantees."
DEFAULT_A, DEFAULT_B = "Islam Makhachev", "Ilia Topuria"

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

tab_predict, tab_card, tab_compare, tab_perf, tab_insights = st.tabs(
    ["Predict", "Upcoming Card", "Fighter Comparison", "Model Performance", "Model Insights"],
    key="main_tabs", on_change="rerun")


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


def card_predictions(
    card: pd.DataFrame,
    *,
    event_key: str = "",
    manual_overrides: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, list, list[str]]:
    from src.identity import ResolutionStatus, resolve_card

    bouts, stale_keys = resolve_card(
        card, predictor.fighters, roster, event_key=event_key, manual_overrides=manual_overrides,
    )
    rows = []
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
    return pd.DataFrame(rows), bouts, stale_keys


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


with tab_card:
    st.markdown("#### Upcoming card")
    st.caption("Scheduled events and bouts come from Wikipedia, fetched only when you ask, and cached "
               "for an hour. Cards change often, so check official sources before relying on them.")
    if not st.session_state.get("upcoming_on"):
        st.button("Load upcoming events", icon=":material/event:", type="primary",
                  on_click=lambda: st.session_state.update(upcoming_on=True))
    else:
        try:
            events = cached_events()
        except Exception as exc:  # network down, API change, ...
            events = None
            st.error(f"Could not fetch scheduled events from Wikipedia ({exc}).")
        if events is not None and events.empty:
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
                    st.rerun()
            event = events.iloc[ev_i]
            try:
                card = cached_card(event.page)
            except Exception as exc:
                card = None
                st.error(f"Could not fetch the fight card for {event.event} ({exc}).")
            if card is not None and card.empty:
                st.info("No bouts announced on Wikipedia for this event yet.")
            elif card is not None:
                from src.identity import ResolutionStatus, make_event_key

                event_key = make_event_key(event.page, event.event, event.date)
                overrides = st.session_state.setdefault("card_identity_overrides", {})
                preds, bouts, stale_keys = card_predictions(
                    card, event_key=event_key, manual_overrides=overrides,
                )
                for sk in stale_keys:
                    overrides.pop(sk, None)
                    st.session_state[f"id_pick_{sk}"] = ""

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
