"""Streamlit UI for local-only Outcome Settlement and Corrections (M5A.2b).

This module contains only Streamlit rendering and session-state coordination; all
validation, temporal safeguards, concurrency checks, and persistence rules live in
``src.outcome_settlement`` and ``src.forecast_ledger``.
"""
from __future__ import annotations

import math
import sqlite3
from typing import Any

import pandas as pd
import streamlit as st

from src.forecast_ledger import (
    ALLOWED_METHODS_BY_OUTCOME_STATUS,
    COMPETITIVE_OUTCOME_STATUSES,
    LedgerError,
    MatchupNotFoundError,
    OutcomeStatus,
    OutcomeValidationError,
    StaleOutcomeConflictError,
)
from src.local_ledger import LocalLedgerConfig, open_local_ledger
from src.outcome_settlement import (
    OutcomeSettlementService,
    SettlementAction,
    SettlementCommitResult,
    SettlementDraft,
    SettlementPreview,
    StaleSettlementPreviewError,
    compute_verification_digest,
    format_fighter_identity,
    format_outcome_method_label,
    format_outcome_status_label,
    format_outcome_summary,
    format_replacement_candidate_label,
    format_settlement_category,
)

__all__ = [
    "SETTLEMENT_SESSION_KEYS",
    "clear_settlement_session_state",
    "render_outcome_settlement_tab",
]

SETTLEMENT_SESSION_KEYS: tuple[str, ...] = (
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
)

_FORM_WIDGET_DEFAULTS: dict[str, Any] = {
    "settle_status": "",
    "settle_winner": "",
    "settle_method": "",
    "settle_end_round": None,
    "settle_replacement_matchup": "",
    "settle_source_ref": "",
    "settle_notes": "",
    "settle_correction_reason": "",
    "settle_verified": False,
}


def clear_settlement_session_state(state: Any, *, config_changed: bool = False) -> None:
    """Clear Outcome Settlement session state (reporting an invalidation notice if a preview was pending)."""
    had_pending = state.pop("settlement_pending_preview", None) is not None
    for key in SETTLEMENT_SESSION_KEYS:
        if key == "settlement_notice":
            continue
        state.pop(key, None)
    if config_changed and had_pending:
        lvl = "error" if state.get("settle_confirm_btn") else "warning"
        state["settlement_notice"] = (
            lvl,
            "Pending outcome preview was invalidated because local ledger configuration changed. "
            "No outcome was recorded. Please review a refreshed preview.",
        )
    else:
        state.pop("settlement_notice", None)


def _reset_form_widgets() -> None:
    for key, default in _FORM_WIDGET_DEFAULTS.items():
        st.session_state[key] = default
    st.session_state["settlement_prev_status"] = ""
    st.session_state["settlement_inputs_digest"] = None
    st.session_state["settlement_verified_digest"] = None


def _render_notice() -> None:
    notice = st.session_state.get("settlement_notice")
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


def _invalidate_pending_preview(reason_message: str) -> None:
    if st.session_state.pop("settlement_pending_preview", None) is None:
        return
    msg = (
        f"Pending outcome preview was invalidated ({reason_message}) "
        "No outcome was recorded. Please review a refreshed preview."
    )
    if st.session_state.get("settle_confirm_btn"):
        st.error(msg)
    else:
        st.warning(msg)


def _revalidate_pending_preview(
    service: OutcomeSettlementService,
    pending: SettlementPreview,
    *,
    current_config_key: tuple[bool, str, str | None],
    current_draft: SettlementDraft | None,
    check_ledger_state: bool = True,
    fallback_reason: str | None = None,
) -> SettlementPreview | None:
    """Revalidate a pending preview against live inputs and ledger state, failing closed on read errors."""
    try:
        is_valid, stale_reasons = service.validate_pending_preview(
            pending,
            current_config_key=current_config_key,
            current_draft=current_draft,
            check_ledger_state=check_ledger_state,
        )
    except (LedgerError, sqlite3.Error, OSError) as exc:
        st.session_state.pop("settlement_pending_preview", None)
        st.error(
            "Pending outcome preview was invalidated because the local ledger could not be "
            f"revalidated ({exc}). No outcome was recorded. Once the database is available, "
            "prepare a fresh preview before confirming."
        )
        return None

    if not is_valid:
        detail_reason = (
            " ".join(stale_reasons)
            if stale_reasons
            else (fallback_reason or "preview is no longer valid")
        )
        _invalidate_pending_preview(detail_reason)
        return None
    return pending


def _render_last_commit_banner(ledger_cfg: LocalLedgerConfig) -> None:
    last_res: SettlementCommitResult | None = st.session_state.get("settlement_last_result")
    if last_res is None or last_res.ledger_config_key != ledger_cfg.config_key:
        return
    rec = last_res.write_result.record
    names = dict(last_res.fighter_names_by_id)
    summary = format_outcome_summary(rec, names, replacement_summary=last_res.replacement_summary)
    action_word = "Recorded outcome correction" if last_res.expected_action is SettlementAction.CORRECTION else "Recorded outcome"
    st.success(
        f"{action_word} for **{last_res.matchup_label}** ({last_res.event_name}, {last_res.scheduled_date}): "
        f"{summary} · rev {rec.revision_number} · recorded `{rec.recorded_at_utc}` · ID `{rec.outcome_id}`."
    )
    st.caption(
        "Backup reminder: after settling outcomes, create an online SQLite backup (`sqlite3.Connection.backup()` "
        "or `VACUUM INTO`) rather than copying the live `.sqlite3` file directly."
    )


def _render_preview_panel(preview: SettlementPreview) -> None:
    st.markdown("##### Outcome preview (confirmation required — nothing written yet)")
    st.info(
        f"Preview evaluated at `{preview.preview_generated_at_utc}`. Final UTC timestamp and temporal "
        "safeguards are enforced inside the SQLite write transaction when you confirm."
    )
    st.markdown(f"**Expected action:** {preview.expected_action_label}")

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Event & matchup**")
        st.markdown(
            f"- **Event:** {preview.event.event_name} (`{preview.event.scheduled_date}`)\n"
            f"- **Event timing:** "
            f"{f'`{preview.event.event_start_utc}`' if preview.event.event_start_utc else 'Date-only (UTC date-elapsed policy)'}\n"
            f"- **Matchup:** {preview.matchup_label} (`{preview.matchup.matchup_id}`)\n"
            f"- **Fighter A:** {format_fighter_identity(preview.fighter_a_name, preview.fighter_a_id)}\n"
            f"- **Fighter B:** {format_fighter_identity(preview.fighter_b_name, preview.fighter_b_id)}\n"
            f"- **Scheduled context:** {preview.context_label} ({preview.forecast_revision_count} forecast revision(s))"
        )
        st.markdown("**Current outcome**")
        if preview.current_outcome is None:
            st.caption("None — matchup is currently pending.")
        else:
            cur = preview.current_outcome
            cur_summary = format_outcome_summary(
                cur,
                preview.fighter_names_by_id,
                replacement_summary=preview.current_replacement_summary,
            )
            st.markdown(
                f"- **Current (rev {cur.revision_number}):** {cur_summary}\n"
                f"- **Recorded (UTC):** `{cur.recorded_at_utc}`\n"
                f"- **Source:** `{cur.source_ref}`\n"
                f"- **Notes:** {cur.notes or '—'}\n"
                f"- **Outcome ID:** `{cur.outcome_id}`"
            )

    with c_right:
        sub = preview.proposed_submission
        st.markdown("**Proposed outcome**")
        winner_line = (
            format_fighter_identity(preview.proposed_winner_name, sub.winner_fighter_id)
            if sub.winner_fighter_id and preview.proposed_winner_name
            else (sub.winner_fighter_id or "— (not applicable)")
        )
        lines = [
            f"- **Status:** {format_outcome_status_label(preview.proposed_status)}",
            f"- **Winner:** {winner_line}",
            f"- **Method:** {format_outcome_method_label(sub.outcome_method)}",
            f"- **End round:** {f'Round {sub.end_round}' if sub.end_round is not None else '— (not specified)'}",
        ]
        if preview.proposed_status is OutcomeStatus.OPPONENT_REPLACED:
            lines.append(
                f"- **Replacement matchup:** {preview.proposed_replacement_summary or 'None (not yet linked)'}"
            )
        lines.append(f"- **Source:** `{sub.source_ref}`")
        lines.append(f"- **Notes:** {sub.notes or '—'}")
        if preview.expected_action is SettlementAction.CORRECTION:
            lines.append(f"- **Correction reason:** {sub.correction_reason}")
        lines.append(f"- **Temporal policy:** `{preview.temporal_guard.policy.value}` — {preview.temporal_guard.reason}")
        st.markdown("\n".join(lines))


def render_outcome_settlement_tab(ledger_cfg: LocalLedgerConfig) -> None:
    """Render the local-only Outcome Settlement and Corrections tab."""
    st.markdown("#### Outcome settlement & corrections (local)")
    st.caption(
        "Local-only manual outcome recording and append-only corrections. Opening or navigating this view "
        "never creates or migrates a database, and never fetches results from external networks."
    )

    if ledger_cfg.config_error:
        _invalidate_pending_preview("local ledger configuration is invalid")
        st.error(ledger_cfg.config_error)
        st.session_state["ledger_settlement_state"] = {
            "is_ready": False,
            "state": "config_error",
            "has_pending_preview": False,
        }
        return

    path_label = f"`{ledger_cfg.db_path}`" + (
        " (configured via server environment)" if ledger_cfg.using_custom_path else " (default local path)"
    )
    st.caption(f"Ledger location (read-only): {path_label}")

    ledger = open_local_ledger(ledger_cfg)
    status = ledger.inspect_status()

    # Requirement: require an initialized, valid ledger; never create or migrate here.
    if not status.is_ready:
        _invalidate_pending_preview("local ledger is not initialized or valid")
        if status.can_initialize:
            st.info(
                f"{status.message} Outcome settlement requires an initialized local ledger with recorded "
                "forecasts. Initialize the ledger explicitly on the **Upcoming Card** or **Forecast History** "
                "tab first."
            )
        elif status.can_migrate:
            st.warning(
                f"{status.message} Outcome settlement requires schema v{status.target_schema_version}. "
                "Run explicit migration on the **Upcoming Card** or **Forecast History** tab first."
            )
        else:
            st.error(
                f"{status.message} Outcome settlement is disabled until a valid readable ledger database "
                "is available. Gidigbo never silently recreates, resets, or alters an invalid database."
            )
        st.session_state["ledger_settlement_state"] = {
            "is_ready": False,
            "state": status.state.value,
            "has_pending_preview": False,
        }
        return

    service = OutcomeSettlementService(ledger)
    _render_notice()
    _render_last_commit_banner(ledger_cfg)

    try:
        event_summaries = service.list_events()
    except (LedgerError, sqlite3.Error, OSError) as exc:
        _invalidate_pending_preview(f"could not read recorded events: {exc}")
        st.error(f"Could not read recorded events from local ledger: {exc}")
        st.session_state["ledger_settlement_state"] = {
            "is_ready": False,
            "state": "read_error",
            "has_pending_preview": False,
        }
        return

    if not event_summaries:
        _invalidate_pending_preview("no forecasts exist in this ledger")
        st.info(
            "No forecasts have been recorded in this local ledger yet. "
            "Record forecasts on the **Upcoming Card** tab before settling outcomes."
        )
        st.session_state["ledger_settlement_state"] = {
            "is_ready": True,
            "state": status.state.value,
            "event_count": 0,
            "has_pending_preview": False,
        }
        return

    # 1. Event selection & high-level counts
    event_ids = [item.event.event_id for item in event_summaries]
    event_map = {item.event.event_id: item for item in event_summaries}
    if st.session_state.get("settle_event") not in event_map:
        st.session_state["settle_event"] = event_ids[0]
        st.session_state.pop("settlement_correction_matchup_id", None)

    def _event_label(eid: str) -> str:
        s = event_map[eid]
        return (
            f"{s.event.event_name} · {s.event.scheduled_date} "
            f"({s.pending_count} pending / {s.settled_count} settled)"
        )

    c_ev, c_flt = st.columns([4, 2])
    with c_ev:
        selected_event_id = st.selectbox(
            "Recorded event",
            event_ids,
            key="settle_event",
            format_func=_event_label,
        )
    with c_flt:
        filter_labels = {
            "all": "All matchups",
            "pending": "Pending only",
            "settled": "Settled only",
        }
        if st.session_state.get("settle_filter") not in filter_labels:
            st.session_state["settle_filter"] = "all"
        status_filter = st.selectbox(
            "Matchup filter",
            list(filter_labels),
            key="settle_filter",
            format_func=filter_labels.get,
        )

    ev_summary = event_map[selected_event_id]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Recorded matchups", ev_summary.total_matchups)
    m2.metric("Pending", ev_summary.pending_count)
    m3.metric("Completed (Win / Draw / NC)", ev_summary.completed_count)
    m4.metric("Cancelled / Replaced", ev_summary.cancelled_count + ev_summary.replaced_count)

    # 2. Bounded matchup list for selected event & filter
    pc1, pc2, _ = st.columns([2, 2, 6])
    with pc1:
        if st.session_state.get("settle_matchup_page_size") not in (10, 25, 50):
            st.session_state["settle_matchup_page_size"] = 25
        mu_page_size = st.selectbox("Matchups per page", [10, 25, 50], key="settle_matchup_page_size")

    req_mu_page = int(st.session_state.get("settle_matchup_page") or 1)
    if req_mu_page < 1:
        req_mu_page = 1

    try:
        mu_page = service.list_event_matchups(
            selected_event_id,
            status_filter=status_filter,
            limit=int(mu_page_size),
            offset=(req_mu_page - 1) * int(mu_page_size),
        )
        mu_total_pages = max(1, math.ceil(mu_page.total_count / int(mu_page_size))) if mu_page.total_count else 1
        if req_mu_page > mu_total_pages:
            req_mu_page = 1
            st.session_state["settle_matchup_page"] = 1
            mu_page = service.list_event_matchups(
                selected_event_id,
                status_filter=status_filter,
                limit=int(mu_page_size),
                offset=0,
            )
    except (LedgerError, sqlite3.Error, OSError) as exc:
        _invalidate_pending_preview(f"could not query event matchups: {exc}")
        st.error(f"Could not query matchups for this event: {exc}")
        st.session_state["ledger_settlement_state"] = {
            "is_ready": False,
            "state": "read_error",
            "has_pending_preview": False,
        }
        return

    with pc2:
        mu_page_choices = list(range(1, mu_total_pages + 1))
        if st.session_state.get("settle_matchup_page") not in mu_page_choices:
            st.session_state["settle_matchup_page"] = 1
        cur_mu_page = st.selectbox(
            "Matchup page",
            mu_page_choices,
            key="settle_matchup_page",
            format_func=lambda p: f"Page {p} of {mu_total_pages}",
        )

    if cur_mu_page != req_mu_page:
        try:
            mu_page = service.list_event_matchups(
                selected_event_id,
                status_filter=status_filter,
                limit=int(mu_page_size),
                offset=(int(cur_mu_page) - 1) * int(mu_page_size),
            )
        except (LedgerError, sqlite3.Error, OSError) as exc:
            _invalidate_pending_preview(f"could not query event matchups: {exc}")
            st.error(f"Could not query matchups for this event: {exc}")
            st.session_state["ledger_settlement_state"] = {
                "is_ready": False,
                "state": "read_error",
                "has_pending_preview": False,
            }
            return

    if not mu_page.entries:
        pending_check: SettlementPreview | None = st.session_state.get("settlement_pending_preview")
        if pending_check is not None:
            still_valid = _revalidate_pending_preview(
                service,
                pending_check,
                current_config_key=ledger_cfg.config_key,
                current_draft=None,
                check_ledger_state=True,
                fallback_reason="selected matchup is no longer visible",
            )
            if still_valid is not None:
                _invalidate_pending_preview("selected matchup is no longer visible")
        if status_filter == "pending":
            st.info(
                "No pending matchups remain for this event — all recorded matchups are settled. "
                "Switch the filter to **Settled only** or **All matchups** to review outcomes or record a correction."
            )
        elif status_filter == "settled":
            st.info(
                "No matchups for this event have been settled yet. Switch the filter to **Pending only** "
                "or **All matchups** to record an outcome."
            )
        else:
            st.info("No matchups found for this event.")
        st.session_state["ledger_settlement_state"] = {
            "is_ready": True,
            "state": status.state.value,
            "selected_event_id": selected_event_id,
            "status_filter": status_filter,
            "visible_matchup_ids": [],
            "selected_matchup_id": None,
            "pending_count": mu_page.pending_count,
            "settled_count": mu_page.settled_count,
            "has_pending_preview": False,
        }
        return

    # Compact matchup overview table sized for 1366x768 readability
    table_rows = []
    for item in mu_page.entries:
        fc = item.latest_forecast
        oc = item.latest_outcome
        names = {fc.fighter_a_id: fc.fighter_a_name, fc.fighter_b_id: fc.fighter_b_name}
        ctx_txt = f"{fc.weight_class} · {fc.scheduled_rounds} rds" + (" · title" if fc.is_title else "")
        if oc is None:
            result_txt = "Pending"
            oc_rev_txt = "—"
        else:
            result_txt = format_outcome_summary(oc, names)
            oc_rev_txt = f"rev {oc.revision_number}"
        table_rows.append({
            "Matchup": f"{fc.fighter_a_name} vs. {fc.fighter_b_name}",
            "Context": ctx_txt,
            "Forecasts": f"{item.forecast_revision_count} rev{'s' if item.forecast_revision_count != 1 else ''}",
            "Status": format_settlement_category(oc),
            "Current outcome": result_txt,
            "Outcome rev": oc_rev_txt,
        })
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

    # 3. Matchup selection
    visible_mu_ids = [item.matchup.matchup_id for item in mu_page.entries]
    visible_mu_map = {item.matchup.matchup_id: item for item in mu_page.entries}
    if st.session_state.get("settle_matchup") not in visible_mu_map:
        st.session_state["settle_matchup"] = visible_mu_ids[0]

    def _matchup_option_label(mid: str) -> str:
        it = visible_mu_map[mid]
        fc = it.latest_forecast
        cat = format_settlement_category(it.latest_outcome)
        return f"{fc.fighter_a_name} vs. {fc.fighter_b_name} · {fc.weight_class} ({fc.scheduled_rounds} rds) · {cat}"

    selected_matchup_id = st.selectbox(
        "Select matchup to settle or review",
        visible_mu_ids,
        key="settle_matchup",
        format_func=_matchup_option_label,
    )

    try:
        detail = service.get_matchup_detail(selected_matchup_id)
    except (LedgerError, sqlite3.Error, OSError) as exc:
        _invalidate_pending_preview(f"could not load matchup details: {exc}")
        st.error(f"Could not load matchup details: {exc}")
        st.session_state["ledger_settlement_state"] = {
            "is_ready": False,
            "state": "read_error",
            "has_pending_preview": False,
        }
        return

    if detail is None:
        _invalidate_pending_preview("selected matchup is no longer available in the ledger")
        st.error(f"Matchup `{selected_matchup_id}` could not be found in the ledger.")
        st.session_state["ledger_settlement_state"] = {
            "is_ready": True,
            "state": status.state.value,
            "selected_event_id": selected_event_id,
            "status_filter": status_filter,
            "visible_matchup_ids": visible_mu_ids,
            "selected_matchup_id": None,
            "has_pending_preview": False,
        }
        return

    fc = detail.latest_forecast
    names_by_id = {fc.fighter_a_id: fc.fighter_a_name, fc.fighter_b_id: fc.fighter_b_name}
    current_outcome = detail.latest_outcome

    # Clear active correction mode if user switched to a different matchup or an unsettled matchup.
    if st.session_state.get("settlement_correction_matchup_id") != selected_matchup_id or current_outcome is None:
        if st.session_state.get("settlement_correction_matchup_id") is not None:
            st.session_state.pop("settlement_correction_matchup_id", None)
    correction_mode = (
        current_outcome is not None
        and st.session_state.get("settlement_correction_matchup_id") == selected_matchup_id
    )

    # Reset form inputs cleanly whenever (event, matchup, mode) changes or after commit; invalidate stale previews!
    form_context = (selected_event_id, selected_matchup_id, correction_mode)
    prev_form_context = st.session_state.get("settlement_form_context")
    needs_form_reset = bool(st.session_state.pop("settlement_reset_form_on_next_run", False))
    if prev_form_context != form_context:
        pending_existing: SettlementPreview | None = st.session_state.get("settlement_pending_preview")
        if pending_existing is not None:
            # Check live ledger state first to surface concurrent external changes accurately.
            still_valid = _revalidate_pending_preview(
                service,
                pending_existing,
                current_config_key=ledger_cfg.config_key,
                current_draft=SettlementDraft(
                    event_id=selected_event_id,
                    matchup_id=selected_matchup_id,
                    is_correction=correction_mode,
                    outcome_status=None,
                ),
                check_ledger_state=True,
                fallback_reason="selection changed",
            )
            if still_valid is not None:
                _invalidate_pending_preview("selection changed")
        needs_form_reset = True
        st.session_state["settlement_form_context"] = form_context
    if needs_form_reset:
        _reset_form_widgets()

    # 4. Matchup identity, bout context, and current outcome overview
    st.divider()
    info_l, info_r = st.columns(2)
    with info_l:
        st.markdown(f"**{fc.fighter_a_name} vs. {fc.fighter_b_name}**")
        st.markdown(
            f"- **Fighter A:** {format_fighter_identity(fc.fighter_a_name, fc.fighter_a_id)}\n"
            f"- **Fighter B:** {format_fighter_identity(fc.fighter_b_name, fc.fighter_b_id)}\n"
            f"- **Matchup ID:** `{detail.matchup.matchup_id}`\n"
            f"- **Scheduled bout context:** {fc.weight_class} · {fc.scheduled_rounds} rds"
            + (" · Title fight" if fc.is_title else "")
            + f"\n- **Forecast revisions:** {detail.forecast_revision_count} "
            "(outcomes apply across all revisions regardless of fighter order)"
        )
    with info_r:
        st.markdown("**Current settlement status**")
        if current_outcome is None:
            st.info("Pending — no outcome recorded for this matchup yet.")
        else:
            cur_summary = format_outcome_summary(
                current_outcome,
                names_by_id,
                replacement_summary=detail.current_replacement_summary,
            )
            st.markdown(
                f"- **Category:** {format_settlement_category(current_outcome)}\n"
                f"- **Current result (rev {current_outcome.revision_number}):** {cur_summary}\n"
                f"- **Recorded (UTC):** `{current_outcome.recorded_at_utc}`\n"
                f"- **Source:** `{current_outcome.source_ref}`\n"
                f"- **Notes:** {current_outcome.notes or '—'}"
            )
            if current_outcome.correction_reason:
                st.caption(f"Latest correction reason: {current_outcome.correction_reason}")

    with st.expander("Forecast & temporal safeguard details", expanded=False):
        st.caption(
            f"Event `{detail.event.event_id}` · scheduled `{detail.event.scheduled_date}` · "
            f"event_start_utc `{detail.event.event_start_utc or 'none (date-only)'}` · "
            f"latest forecast `{fc.forecast_id}` (rev {fc.revision_number}, recorded `{fc.recorded_at_utc}`, "
            f"eligibility `{fc.eligibility_status.value}`, cutoff `{fc.eligibility_cutoff_utc}`)"
        )
        if detail.has_mixed_orientation:
            st.caption(
                "Note: this matchup has forecast revisions recorded in both corner orientations. "
                "Winners are always resolved exclusively by stable fighter ID."
            )
        if detail.has_context_changes:
            st.caption(
                "Note: scheduled bout context varied across earlier forecast revisions; "
                f"scheduled round validation uses the latest revision ({fc.scheduled_rounds} rounds)."
            )
        comp_guard = service.evaluate_temporal_status(detail, OutcomeStatus.WIN)
        st.caption(
            f"Competitive outcome temporal guard (`{comp_guard.policy.value}`): {comp_guard.reason} "
            "(Forecast eligibility cutoffs are never used as event completion timestamps; "
            "sourced cancellations and opponent replacements are allowed before the event.)"
        )

    # 5. Bounded / paginated outcome & correction audit history
    visible_hist_outcome_ids: list[str] = []
    if detail.outcome_revision_count > 0:
        st.markdown("##### Outcome & correction history")
        if st.session_state.get("settle_hist_matchup_id") != selected_matchup_id:
            st.session_state["settle_hist_matchup_id"] = selected_matchup_id
            st.session_state["settle_hist_page"] = 1

        hc1, hc2, _ = st.columns([2, 2, 6])
        with hc1:
            if st.session_state.get("settle_hist_page_size") not in (10, 25):
                st.session_state["settle_hist_page_size"] = 10
            hist_page_size = st.selectbox("Outcome revisions per page", [10, 25], key="settle_hist_page_size")

        req_h_page = int(st.session_state.get("settle_hist_page") or 1)
        if req_h_page < 1:
            req_h_page = 1
        try:
            oc_hist_page = service.get_outcome_history(
                selected_matchup_id,
                limit=int(hist_page_size),
                offset=(req_h_page - 1) * int(hist_page_size),
            )
            h_total_pages = max(1, math.ceil(oc_hist_page.total_count / int(hist_page_size))) if oc_hist_page.total_count else 1
            if req_h_page > h_total_pages:
                req_h_page = 1
                st.session_state["settle_hist_page"] = 1
                oc_hist_page = service.get_outcome_history(
                    selected_matchup_id,
                    limit=int(hist_page_size),
                    offset=0,
                )
        except (LedgerError, sqlite3.Error, OSError) as exc:
            _invalidate_pending_preview(f"could not query outcome history: {exc}")
            st.error(f"Could not query outcome history: {exc}")
            st.session_state["ledger_settlement_state"] = {
                "is_ready": False,
                "state": "read_error",
                "has_pending_preview": False,
            }
            return

        with hc2:
            h_page_choices = list(range(1, h_total_pages + 1))
            if st.session_state.get("settle_hist_page") not in h_page_choices:
                st.session_state["settle_hist_page"] = 1
            cur_h_page = st.selectbox(
                "Outcome history page",
                h_page_choices,
                key="settle_hist_page",
                format_func=lambda p: f"Page {p} of {h_total_pages}",
            )

        if cur_h_page != req_h_page:
            try:
                oc_hist_page = service.get_outcome_history(
                    selected_matchup_id,
                    limit=int(hist_page_size),
                    offset=(int(cur_h_page) - 1) * int(hist_page_size),
                )
            except (LedgerError, sqlite3.Error, OSError) as exc:
                _invalidate_pending_preview(f"could not query outcome history: {exc}")
                st.error(f"Could not query outcome history: {exc}")
                st.session_state["ledger_settlement_state"] = {
                    "is_ready": False,
                    "state": "read_error",
                    "has_pending_preview": False,
                }
                return

        visible_hist_outcome_ids = [e.record.outcome_id for e in oc_hist_page.entries]
        h_start = oc_hist_page.offset + 1 if oc_hist_page.entries else 0
        h_end = oc_hist_page.offset + len(oc_hist_page.entries)
        st.caption(
            f"Showing outcome revisions {h_start}–{h_end} of {oc_hist_page.total_count} "
            "(newest revision first; earlier revisions remain permanently preserved)."
        )

        hist_rows = []
        for entry in oc_hist_page.entries:
            rec = entry.record
            winner_txt = (
                format_fighter_identity(names_by_id.get(rec.winner_fighter_id, rec.winner_fighter_id), rec.winner_fighter_id)
                if rec.winner_fighter_id
                else "—"
            )
            result_parts = [format_outcome_status_label(rec.outcome_status)]
            if rec.outcome_method:
                result_parts.append(rec.outcome_method)
            if rec.end_round is not None:
                result_parts.append(f"R{rec.end_round}")
            if rec.outcome_status is OutcomeStatus.OPPONENT_REPLACED:
                result_parts.append(
                    f"→ {entry.replacement_summary}" if entry.replacement_summary else "→ unlinked"
                )
            hist_rows.append({
                "Revision": f"rev {rec.revision_number} ({'Current' if entry.is_current_revision else 'Superseded'})",
                "Recorded (UTC)": rec.recorded_at_utc,
                "Result": " · ".join(result_parts),
                "Winner": winner_txt,
                "Source": rec.source_ref,
                "Correction reason": rec.correction_reason or "—",
                "Supersedes": rec.supersedes_outcome_id or "— (initial)",
            })
        st.dataframe(pd.DataFrame(hist_rows), hide_index=True, width="stretch")

        with st.expander("Outcome revision IDs and notes", expanded=False):
            for entry in oc_hist_page.entries:
                rec = entry.record
                st.caption(
                    f"rev {rec.revision_number} · `{rec.outcome_id}` · "
                    f"supersedes `{rec.supersedes_outcome_id or 'none'}` · "
                    f"notes: {rec.notes or '—'}"
                )

    # 6. Explicit initiation gate for corrections on already-settled matchups
    st.divider()
    if current_outcome is not None and not correction_mode:
        pending_leftover = st.session_state.get("settlement_pending_preview")
        if pending_leftover is not None:
            _invalidate_pending_preview(
                "matchup already has a settled outcome; initiate an explicit correction to supersede it"
            )
        st.info(
            f"This matchup is currently settled (rev {current_outcome.revision_number}). "
            "Outcomes are append-only and never overwritten. Start an explicit correction to append "
            "a superseding revision."
        )
        if st.button(
            "Start outcome correction",
            key="settle_start_correction_btn",
            type="secondary",
        ):
            st.session_state["settlement_correction_matchup_id"] = selected_matchup_id
            st.session_state.pop("settlement_notice", None)
            st.session_state.pop("settlement_pending_preview", None)
            _reset_form_widgets()
            st.session_state["settlement_form_context"] = (selected_event_id, selected_matchup_id, True)
            st.rerun()

        st.session_state["ledger_settlement_state"] = {
            "is_ready": True,
            "state": status.state.value,
            "selected_event_id": selected_event_id,
            "status_filter": status_filter,
            "visible_matchup_ids": visible_mu_ids,
            "selected_matchup_id": selected_matchup_id,
            "pending_count": mu_page.pending_count,
            "settled_count": mu_page.settled_count,
            "current_outcome_id": current_outcome.outcome_id,
            "current_outcome_revision": current_outcome.revision_number,
            "correction_mode": False,
            "has_pending_preview": False,
            "visible_history_outcome_ids": visible_hist_outcome_ids,
        }
        return

    # 7. Settlement or correction form
    if correction_mode:
        h_l, h_r = st.columns([5, 2], vertical_alignment="center")
        with h_l:
            st.markdown(f"##### Record outcome correction (supersedes rev {current_outcome.revision_number})")
        with h_r:
            if st.button("Cancel correction", key="settle_cancel_correction_btn", width="stretch"):
                st.session_state.pop("settlement_correction_matchup_id", None)
                st.session_state.pop("settlement_pending_preview", None)
                _reset_form_widgets()
                st.session_state["settlement_notice"] = (
                    "info",
                    "Outcome correction cancelled. Existing outcome history remains unchanged.",
                )
                st.rerun()
        st.warning(
            "Recording a correction appends a new outcome revision superseding the current outcome. "
            "All prior outcomes and forecasts remain permanently preserved."
        )
    else:
        st.markdown("##### Record outcome")

    status_options = [
        "",
        OutcomeStatus.WIN.value,
        OutcomeStatus.DRAW.value,
        OutcomeStatus.NO_CONTEST.value,
        OutcomeStatus.CANCELLED.value,
        OutcomeStatus.OPPONENT_REPLACED.value,
    ]
    status_display = {
        "": "— Select outcome status —",
        OutcomeStatus.WIN.value: format_outcome_status_label(OutcomeStatus.WIN),
        OutcomeStatus.DRAW.value: format_outcome_status_label(OutcomeStatus.DRAW),
        OutcomeStatus.NO_CONTEST.value: format_outcome_status_label(OutcomeStatus.NO_CONTEST),
        OutcomeStatus.CANCELLED.value: format_outcome_status_label(OutcomeStatus.CANCELLED),
        OutcomeStatus.OPPONENT_REPLACED.value: format_outcome_status_label(OutcomeStatus.OPPONENT_REPLACED),
    }
    if st.session_state.get("settle_status") not in status_options:
        st.session_state["settle_status"] = ""

    selected_status_str = st.selectbox(
        "Outcome status",
        status_options,
        key="settle_status",
        format_func=status_display.get,
    )

    # Clear dependent fields cleanly whenever outcome_status changes so stale values never carry over.
    if st.session_state.get("settlement_prev_status") != selected_status_str:
        st.session_state["settle_winner"] = ""
        st.session_state["settle_method"] = ""
        st.session_state["settle_end_round"] = None
        st.session_state["settle_replacement_matchup"] = ""
        st.session_state["settlement_prev_status"] = selected_status_str

    selected_status_enum: OutcomeStatus | None = (
        OutcomeStatus(selected_status_str) if selected_status_str else None
    )

    # Live temporal policy feedback for the chosen status
    if selected_status_enum is not None:
        live_guard = service.evaluate_temporal_status(detail, selected_status_enum)
        if not live_guard.allowed:
            st.warning(live_guard.reason)
        elif selected_status_enum in COMPETITIVE_OUTCOME_STATUSES:
            st.caption(f"Temporal check (`{live_guard.policy.value}`): {live_guard.reason}")
        else:
            st.caption(f"Temporal check: {live_guard.reason}")

    winner_val: str | None = None
    method_val: str | None = None
    round_val: int | None = None
    repl_val: str | None = None

    if selected_status_enum is OutcomeStatus.WIN:
        # Never preselect a winner; resolve strictly via stable fighter_id.
        winner_options = ["", fc.fighter_a_id, fc.fighter_b_id]
        winner_labels = {
            "": "— Select winner —",
            fc.fighter_a_id: format_fighter_identity(fc.fighter_a_name, fc.fighter_a_id),
            fc.fighter_b_id: format_fighter_identity(fc.fighter_b_name, fc.fighter_b_id),
        }
        if st.session_state.get("settle_winner") not in winner_options:
            st.session_state["settle_winner"] = ""
        winner_val = st.selectbox(
            "Winner (resolved by stable fighter ID)",
            winner_options,
            key="settle_winner",
            format_func=winner_labels.get,
        ) or None

    if selected_status_enum in COMPETITIVE_OUTCOME_STATUSES:
        allowed_methods = sorted(ALLOWED_METHODS_BY_OUTCOME_STATUS[selected_status_enum])
        method_options = [""] + allowed_methods
        method_labels = {
            "": "— Not specified —",
            **{m: format_outcome_method_label(m) for m in allowed_methods},
        }
        if st.session_state.get("settle_method") not in method_options:
            st.session_state["settle_method"] = ""

        round_options: list[int | None] = [None] + list(range(1, fc.scheduled_rounds + 1))
        if st.session_state.get("settle_end_round") not in round_options:
            st.session_state["settle_end_round"] = None

        def _round_label(r: int | None) -> str:
            if r is None:
                return "— Not specified —"
            if r == fc.scheduled_rounds:
                return f"Round {r} (final scheduled round)"
            return f"Round {r}"

        c_m, c_r = st.columns(2)
        with c_m:
            method_val = st.selectbox(
                "Outcome method (optional)",
                method_options,
                key="settle_method",
                format_func=method_labels.get,
            ) or None
        with c_r:
            round_val = st.selectbox(
                f"End round (1–{fc.scheduled_rounds}, optional)",
                round_options,
                key="settle_end_round",
                format_func=_round_label,
            )

    if selected_status_enum is OutcomeStatus.OPPONENT_REPLACED:
        repl_options = [""] + [cand.matchup.matchup_id for cand in detail.replacement_candidates]
        repl_labels = {
            "": "— None (replacement matchup not yet recorded or unlinked) —",
            **{
                cand.matchup.matchup_id: format_replacement_candidate_label(cand)
                for cand in detail.replacement_candidates
            },
        }
        if st.session_state.get("settle_replacement_matchup") not in repl_options:
            st.session_state["settle_replacement_matchup"] = ""
        repl_val = st.selectbox(
            "Replacement matchup (optional, same event with 1 shared fighter)",
            repl_options,
            key="settle_replacement_matchup",
            format_func=repl_labels.get,
        ) or None
        if not detail.replacement_candidates:
            st.caption(
                "No other recorded matchups on this event currently share exactly one fighter. "
                "You may still record `opponent_replaced` unlinked and later append a correction "
                "to link the replacement matchup once recorded."
            )

    source_ref_val = st.text_input(
        "Source reference (required)",
        key="settle_source_ref",
        placeholder="e.g. ufcstats:fight_id, official UFC/commission URL, or press release reference",
    )
    notes_val = st.text_input(
        "Notes (optional)",
        key="settle_notes",
        placeholder="Optional factual notes",
    )

    correction_reason_val: str | None = None
    if correction_mode:
        correction_reason_val = st.text_input(
            "Correction reason (required)",
            key="settle_correction_reason",
            placeholder="Explain why the prior outcome revision is being superseded",
        )

    substantive_draft = SettlementDraft(
        event_id=selected_event_id,
        matchup_id=selected_matchup_id,
        is_correction=correction_mode,
        outcome_status=selected_status_enum,
        winner_fighter_id=winner_val,
        outcome_method=method_val,
        end_round=round_val,
        replacement_matchup_id=repl_val,
        source_ref=source_ref_val,
        correction_reason=correction_reason_val if correction_mode else None,
        notes=notes_val or None,
        verified_occurred=False,
    )
    current_verification_digest = compute_verification_digest(substantive_draft)
    prev_inputs_digest = st.session_state.get("settlement_inputs_digest")
    verified_digest = st.session_state.get("settlement_verified_digest")
    verification_invalidated = False
    if (
        prev_inputs_digest != current_verification_digest
        or (verified_digest is not None and verified_digest != current_verification_digest)
    ):
        if st.session_state.get("settle_verified"):
            verification_invalidated = True
        st.session_state["settle_verified"] = False
        st.session_state["settlement_verified_digest"] = None
    st.session_state["settlement_inputs_digest"] = current_verification_digest

    if verification_invalidated:
        st.info(
            "Operator verification was cleared because settlement inputs changed. "
            "Review the updated details and check the verification box again before previewing."
        )

    verify_label = (
        "I confirm this cancellation or opponent replacement has been verified from the cited source."
        if selected_status_enum in (OutcomeStatus.CANCELLED, OutcomeStatus.OPPONENT_REPLACED)
        else "I confirm this bout has actually occurred and I have verified the official result from the cited source."
    )
    verified_val = st.checkbox(verify_label, key="settle_verified")
    if verified_val:
        st.session_state["settlement_verified_digest"] = current_verification_digest
    else:
        st.session_state["settlement_verified_digest"] = None

    verified_for_current_inputs = bool(
        verified_val and st.session_state.get("settlement_verified_digest") == current_verification_digest
    )
    current_draft = SettlementDraft(
        event_id=selected_event_id,
        matchup_id=selected_matchup_id,
        is_correction=correction_mode,
        outcome_status=selected_status_enum,
        winner_fighter_id=winner_val,
        outcome_method=method_val,
        end_round=round_val,
        replacement_matchup_id=repl_val,
        source_ref=source_ref_val,
        correction_reason=correction_reason_val if correction_mode else None,
        notes=notes_val or None,
        verified_occurred=verified_for_current_inputs,
    )

    # Validate any existing pending preview against CURRENT config, form inputs, and ledger heads
    # BEFORE allowing confirmation.
    pending: SettlementPreview | None = st.session_state.get("settlement_pending_preview")
    if pending is not None:
        pending = _revalidate_pending_preview(
            service,
            pending,
            current_config_key=ledger_cfg.config_key,
            current_draft=current_draft,
            check_ledger_state=True,
        )

    preview_btn_label = "Preview outcome correction" if correction_mode else "Preview outcome settlement"
    preview_clicked = st.button(
        preview_btn_label,
        key="settle_preview_btn",
        type="primary",
    )
    if preview_clicked:
        st.session_state.pop("settlement_notice", None)
        st.session_state.pop("settlement_last_result", None)
        try:
            pending = service.build_preview(
                draft=current_draft,
                ledger_config_key=ledger_cfg.config_key,
            )
        except (OutcomeValidationError, MatchupNotFoundError, LedgerError, sqlite3.Error, OSError) as exc:
            st.session_state.pop("settlement_pending_preview", None)
            pending = None
            st.error(f"Could not prepare outcome preview: {exc}")
        else:
            st.session_state["settlement_pending_preview"] = pending

    if pending is not None:
        st.divider()
        _render_preview_panel(pending)

        confirm_label = "Confirm & record correction" if correction_mode else "Confirm & record outcome"
        c_conf, c_canc, _ = st.columns([3, 2, 5])
        with c_conf:
            confirm_clicked = st.button(
                confirm_label,
                key="settle_confirm_btn",
                type="primary",
                width="stretch",
            )
        with c_canc:
            cancel_clicked = st.button(
                "Cancel preview",
                key="settle_cancel_btn",
                width="stretch",
            )

        if cancel_clicked:
            st.session_state.pop("settlement_pending_preview", None)
            st.session_state["settlement_notice"] = (
                "info",
                "Outcome preview cancelled. No records were written to the local ledger.",
            )
            st.rerun()

        if confirm_clicked:
            try:
                commit_res = service.commit_preview(
                    pending,
                    current_config_key=ledger_cfg.config_key,
                    current_draft=current_draft,
                )
            except (StaleSettlementPreviewError, StaleOutcomeConflictError) as exc:
                st.session_state.pop("settlement_pending_preview", None)
                st.session_state["settlement_notice"] = (
                    "error",
                    f"Outcome recording rejected due to concurrent change or stale preview (no rows written): {exc}",
                )
                st.rerun()
            except (OutcomeValidationError, MatchupNotFoundError, LedgerError, sqlite3.Error, OSError) as exc:
                st.session_state.pop("settlement_pending_preview", None)
                st.session_state["settlement_notice"] = (
                    "error",
                    f"Outcome recording failed and rolled back cleanly (no rows written): {exc}",
                )
                st.rerun()
            else:
                st.session_state.pop("settlement_pending_preview", None)
                st.session_state.pop("settlement_notice", None)
                st.session_state.pop("settlement_correction_matchup_id", None)
                st.session_state["settlement_reset_form_on_next_run"] = True
                st.session_state["settlement_form_context"] = (selected_event_id, selected_matchup_id, False)
                st.session_state["settlement_last_result"] = commit_res
                st.rerun()

    st.session_state["ledger_settlement_state"] = {
        "is_ready": True,
        "state": status.state.value,
        "selected_event_id": selected_event_id,
        "status_filter": status_filter,
        "visible_matchup_ids": visible_mu_ids,
        "selected_matchup_id": selected_matchup_id,
        "pending_count": mu_page.pending_count,
        "settled_count": mu_page.settled_count,
        "current_outcome_id": None if current_outcome is None else current_outcome.outcome_id,
        "current_outcome_revision": None if current_outcome is None else current_outcome.revision_number,
        "correction_mode": correction_mode,
        "has_pending_preview": pending is not None,
        "visible_history_outcome_ids": visible_hist_outcome_ids,
    }
