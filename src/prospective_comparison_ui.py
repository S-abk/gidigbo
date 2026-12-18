"""Read-only paired model view inside Forecast Performance."""
from pathlib import Path

import streamlit as st

from .forecast_ledger import LedgerNotInitializedError, MatchupCohort, SchemaVersionError
from .prospective_comparison import ComparisonConfig, ComparisonReport, Disposition, select_paired_forecasts
from .prospective_comparison_catalog import Catalog, CatalogError, discover_catalog
from .prospective_comparison_metrics import PairedComparisonReport, evaluate_paired_comparison
from .prospective_comparison_view import (
    NOTES, agreement_rows, audit_details, audit_matches, evidence_caption, format_improvement,
    human, matchup_name, metrics_view,
    population_note, release_labels,
)
from .prospective_evaluation_view import (
    POLICY_LABELS, POLICY_OPTIONS, UNAVAILABLE_DISPLAY as DASH, _is_lock_or_busy_exception,
    format_metric_pct, paginate_sequence,
)


def clear_comparison_state(state, *, keep_view=False):
    """Only widget state is retained, so hiding the whole tab also drops these keys."""
    for key in list(state):
        if keep_view and key == "paired_view":
            continue
        if isinstance(key, str) and key.startswith("paired_"):
            state.pop(key, None)


def _swap():
    s = st.session_state
    s.paired_reference, s.paired_candidate = s.paired_candidate, s.paired_reference


def _controls(catalog: Catalog) -> ComparisonConfig | None:
    labels = release_labels(catalog)
    events = {"": "All recorded events", **dict(catalog.events)}
    for key, options in (("paired_reference", labels), ("paired_candidate", labels),
                         ("paired_event", events)):
        value = st.session_state.get(key)
        if value is not None and value not in options:
            st.warning("A selected release or event is no longer recorded. Choose the comparison again.")
            clear_comparison_state(st.session_state, keep_view=True)
            break
    if not labels:
        st.info("No forecast revisions recorded yet.")
        return None
    with st.expander("Recorded releases · full fingerprints and recording dates"):
        st.caption("All revisions, including exclusions. Recording a release does not establish eligibility.")
        st.dataframe([{
            "Versions": ", ".join(r.versions), "Revisions": r.revisions, "Matchups": r.matchups,
            "First recorded": r.first or DASH, "Last recorded": r.last or DASH,
            "SHA-256": r.fingerprint,
        } for r in catalog.releases], hide_index=True, width="stretch")
    if any(r.invalid_times for r in catalog.releases):
        st.warning("Invalid recording timestamps were omitted from catalog date ranges.")
    if len(labels) == 1:
        st.info("Only one model fingerprint is recorded. Another recorded model release is needed.")
        return None

    a, b, swap = st.columns([3, 3, 2], vertical_alignment="bottom")
    ref = a.selectbox("Reference model", list(labels), index=None, key="paired_reference",
                      format_func=labels.get)
    cand = b.selectbox("Candidate model", list(labels), index=None, key="paired_candidate",
                       format_func=labels.get)
    swap.button("Swap reference/candidate", key="paired_swap", on_click=_swap,
                disabled=not ref or not cand or ref == cand)
    p, c, e, g = st.columns([2, 2, 3, 2])
    policy = p.selectbox("Revision policy", POLICY_OPTIONS, format_func=POLICY_LABELS.get,
                         key="paired_policy")
    cohort = c.selectbox("Cohort", [v.value for v in MatchupCohort], format_func=human,
                         key="paired_cohort")
    event = e.selectbox("Event", list(events), format_func=events.get, key="paired_event")
    gap = g.number_input("Max gap (seconds)", value=None, min_value=0.0, format="%.6f",
                         placeholder="Unrestricted", key="paired_gap",
                         help="Leave blank for any gap. Zero requires identical recording times.")
    if not ref or not cand:
        st.info("Choose a reference and a candidate to compare.")
        return None
    if ref == cand:
        st.warning("Choose two distinct model fingerprints.")
        return None
    return ComparisonConfig(ref, cand, policy, cohort, (event,) if event else None, gap)


def _coverage(report: ComparisonReport):
    c = report.coverage
    st.markdown("##### Coverage")
    st.caption(
        f"Ledger-wide · {c.total_matchups} unique matchups · Recorded presence: "
        f"{c.reference_present} reference, {c.candidate_present} candidate. "
        "Qualification counts below precede event, cohort and compatibility checks."
    )
    for col, label, count in zip(st.columns(4),
                                 ("Reference only", "Candidate only", "Neither qualifies", "Both qualify"),
                                 (c.reference_only, c.candidate_only, c.neither, c.both)):
        col.metric(label, count)
    a, b, d = st.columns(3)
    a.metric("Compatible in scope", c.compatible_pairs)
    b.metric("Pending pairs", c.count(Disposition.PENDING))
    d.metric("Competitive pairs evaluated", c.count(Disposition.WIN))
    with st.expander("Reconciliation and final dispositions"):
        st.caption(
            f"Exactly one final disposition per matchup ({sum(n for _, n in c.dispositions)} total). "
            f"Separately, {c.excluded_revisions} revisions did not qualify across both releases, "
            f"with {c.invalid_candidate_timestamps} invalid timestamps."
        )
        st.dataframe([{"Disposition": human(d), "Matchups": n} for d, n in c.dispositions],
                     hide_index=True, width="stretch")
    if note := population_note(report):
        st.info(note)


def _performance(result: PairedComparisonReport):
    cfg = result.config
    rows, details = metrics_view(result)
    st.markdown("##### Paired performance")
    st.caption("Positive improvement favors the candidate. Accuracy changes use percentage points (pp). "
               "Event-clustered confidence intervals describe paired improvement only. "
               "A small improvement may have little practical importance.")
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(" ".join(NOTES[w] for w in result.warnings) +
               " Differences reflect recorded conditions as well as model choice.")
    if summary := evidence_caption(result):
        st.caption(summary)
    with st.expander("Interval evidence and methodology"):
        st.caption(f"{cfg.confidence:.0%} percentile bootstrap · {cfg.repetitions:,} requested repetitions "
                   f"· seed {cfg.seed} · minimum {cfg.minimum_events} contributing events per metric. "
                   "Whole events are resampled. Each contributing matchup has equal weight. "
                   "Zero valid and invalid counts indicate skipped resampling.")
        st.dataframe(details, hide_index=True, width="stretch")
    g = result.agreement
    with st.expander("Directional agreement"):
        st.caption(f"Shared directional denominator {g.both_directional} · "
                   f"{g.directional_disagreement} disagreements ({format_metric_pct(g.disagreement_rate)}). "
                   "An exact tie by either model excludes the pair from both accuracy denominators. "
                   "All competitive pairs remain in probabilistic metrics.")
        st.dataframe(agreement_rows(result), hide_index=True, width="stretch")


def _audit(report: ComparisonReport, result: PairedComparisonReport):
    with st.expander("Matchup audit"):
        a, b, c = st.columns([2, 4, 1])
        status = a.selectbox("Status", ["All", "Competitive", "Pending", "Excluded"], key="paired_status")
        query = b.text_input("Search fighters, IDs or reasons", key="paired_search")
        matches = [m for m in report.matchups if audit_matches(m, status, query)]
        if not matches:
            st.info("No matchups match these audit filters.")
            return
        pages = paginate_sequence(matches, page=1, page_size=10).total_pages
        if st.session_state.get("paired_page", 1) > pages:
            st.session_state.paired_page = 1
        page = c.selectbox("Page", range(1, pages + 1), key="paired_page")
        items = paginate_sequence(matches, page=page, page_size=10).items
        st.caption(f"{len(matches)} matchups · page {page} of {pages}")
        st.dataframe([{"Matchup": matchup_name(m), "Disposition": human(m.disposition),
                       "Reference revision": str(m.reference.selected_revision or DASH),
                       "Candidate revision": str(m.candidate.selected_revision or DASH),
                       "Gap (s)": DASH if m.gap_seconds is None else str(m.gap_seconds)}
                      for m in items], hide_index=True, width="stretch")
        visible = {m.matchup_id: m for m in items}
        if st.session_state.get("paired_matchup") not in visible:
            st.session_state.paired_matchup = next(iter(visible))
        mid = st.selectbox("Inspect matchup", list(visible), key="paired_matchup",
                           format_func=lambda k: f"{matchup_name(visible[k])} · {k}")
        row = visible[mid]
        st.text(f"Event {row.event_id} · Matchup {mid}")
        st.caption(" · ".join(map(human, (row.disposition, *row.reasons))))
        if row.pair and row.pair.provenance_differences:
            st.caption("Provenance differences · " + ", ".join(map(human, row.pair.provenance_differences)))
        if out := row.outcome:
            st.text(f"Outcome revision {out.revision_number} · {human(out.outcome_status)} · "
                    f"Winner {out.winner_fighter_id or DASH}")
        obs = next((o for o in result.observations if o.matchup_id == mid), None)
        if obs:
            st.caption(f"Improvements · Accuracy {format_improvement(obs.accuracy_improvement, accuracy=True)} · "
                       f"Brier {format_improvement(obs.brier_improvement)} · "
                       f"Log loss {format_improvement(obs.log_loss_improvement)} · "
                       f"Skill {format_improvement(obs.brier_skill_improvement)}")
        st.dataframe(audit_details(row, obs), hide_index=True, width="stretch")


def render_comparison(path: Path):
    title, refresh, reset = st.columns([6, 1, 1])
    title.markdown("#### Compare recorded models")
    refresh.button("Refresh", key="paired_refresh")
    reset.button("Reset", key="paired_reset", on_click=clear_comparison_state,
                 args=(st.session_state,), kwargs={"keep_view": True})
    try:
        catalog = discover_catalog(path)
        config = _controls(catalog)
        if config is None:
            return
        report = select_paired_forecasts(path, config)
        if (not report.coverage.reference_present or not report.coverage.candidate_present
                or (config.event_ids and not any(m.event_id in config.event_ids for m in report.matchups))):
            st.warning("The ledger changed during selection. Refresh and verify both releases and event.")
            return
        result = evaluate_paired_comparison(report)
    except LedgerNotInitializedError:
        st.info("The ledger is missing or uninitialized. No database was created.")
        return
    except SchemaVersionError:
        st.error("Unsupported ledger schema. Comparison requires schema v2.")
        return
    except CatalogError:
        st.error("Malformed release or event metadata. Check the ledger before refreshing.")
        return
    except Exception as exc:
        if _is_lock_or_busy_exception(exc):
            st.warning("The ledger is locked. Refresh after the writer finishes.")
        else:
            st.error("Unable to read or validate the comparison. Check the ledger and refresh.")
        return
    _coverage(report)
    _performance(result)
    _audit(report, result)
