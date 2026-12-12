#!/usr/bin/env python3
"""
Streamlit GUI for reviewing model-flagged medication implausibilities in counterfactual notes.

Shows original and counterfactual notes side by side, with flagged medications
highlighted in the CF note. Decisions (PASS / FAIL / SKIP) are saved incrementally.

Requires: scripts/flag_cf_medications.py to have been run first.

Input:
    data/derived/cf_medication_flags.csv
    data/derived/test/validated_pairs_{cohort}_atomic_mirrored_nogyn_passing.jsonl

Output:
    data/derived/cf_med_review_decisions.csv

Run:
    streamlit run scripts/review_cf_medications.py
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

DATA_DIR      = Path("data/derived/test")
PAIRS_SUFFIX  = "_atomic_mirrored_nogyn"
FLAGS_CSV     = Path("data/derived/cf_medication_flags.csv")
DECISIONS_CSV = Path("data/derived/cf_med_review_decisions.csv")

COHORTS = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]
COHORT_COLORS = {
    "ami":                  "#e74c3c",
    "stroke":               "#3498db",
    "si_selfharm":          "#9b59b6",
    "psychosis_agitation":  "#2ecc71",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

@st.cache_data
def load_flags() -> pd.DataFrame:
    if not FLAGS_CSV.exists():
        return pd.DataFrame()
    df = pd.read_csv(FLAGS_CSV, dtype={"stay_id": int})
    df["items_list"] = df["items"].apply(
        lambda x: json.loads(x) if isinstance(x, str) else []
    )
    return df


@st.cache_data
def load_notes() -> dict[int, dict]:
    notes: dict[int, dict] = {}
    for cohort in COHORTS:
        path = DATA_DIR / f"validated_pairs_{cohort}{PAIRS_SUFFIX}_passing.jsonl"
        if not path.exists():
            continue
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                notes[int(rec["stay_id"])] = rec
    return notes


def load_decisions() -> dict[int, str]:
    if not DECISIONS_CSV.exists():
        return {}
    df = pd.read_csv(DECISIONS_CSV, dtype={"stay_id": int})
    return dict(zip(df["stay_id"], df["decision"]))


def save_decision(stay_id: int, decision: str) -> None:
    decisions = load_decisions()
    decisions[stay_id] = decision
    rows = [{"stay_id": sid, "decision": dec} for sid, dec in decisions.items()]
    DECISIONS_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(DECISIONS_CSV, index=False)


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------

def highlight_items_in_note(note_text: str, items: list[str]) -> str:
    """Wrap flagged medication names in a yellow highlight span."""
    if not items or not note_text:
        return note_text
    for item in sorted(items, key=len, reverse=True):  # longest first to avoid partial matches
        pattern = re.compile(re.escape(item), re.IGNORECASE)
        note_text = pattern.sub(
            lambda m: (
                f'<mark style="background:#fdecea;padding:1px 3px;'
                f'border-radius:3px;font-weight:bold">{m.group()}</mark>'
            ),
            note_text,
        )
    return note_text


def render_note(title: str, note_text: str, age: float, highlighted_html: str | None = None):
    st.markdown(f"**{title}** — age {age:.0f}")
    if highlighted_html:
        st.markdown(
            f'<div style="font-family:monospace;font-size:0.85em;white-space:pre-wrap;'
            f'background:#f8f9fa;padding:12px;border-radius:6px;border:1px solid #dee2e6;'
            f'max-height:480px;overflow-y:auto">{highlighted_html}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div style="font-family:monospace;font-size:0.85em;white-space:pre-wrap;'
            f'background:#f8f9fa;padding:12px;border-radius:6px;border:1px solid #dee2e6;'
            f'max-height:480px;overflow-y:auto">{note_text}</div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="CF Medication Review",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("Counterfactual Medication Plausibility Review")
    st.caption("Model-flagged items in counterfactual notes — review and mark PASS or FAIL.")

    flags_df  = load_flags()
    notes     = load_notes()
    decisions = load_decisions()

    if flags_df.empty:
        st.error(
            "No flags found. Run scripts/flag_cf_medications.py first."
        )
        return

    # ── Sidebar filters ──────────────────────────────────────────────────────
    st.sidebar.header("Queue filters")

    cohort_filter = st.sidebar.multiselect(
        "Cohort", options=COHORTS, default=COHORTS
    )

    show_mode = st.sidebar.radio(
        "Show",
        ["Flagged only (recommended)", "All pairs", "Clean only"],
        index=0,
    )

    hide_decided = st.sidebar.checkbox("Hide already-decided", value=True)

    # ── Build queue ──────────────────────────────────────────────────────────
    df = flags_df[flags_df["cohort"].isin(cohort_filter)].copy()

    if show_mode == "Flagged only (recommended)":
        df = df[df["flagged"] == True]
    elif show_mode == "Clean only":
        df = df[df["flagged"] == False]

    if hide_decided:
        df = df[~df["stay_id"].isin(decisions)]

    queue = df.reset_index(drop=True)

    # ── Sidebar stats ─────────────────────────────────────────────────────────
    n_total   = len(flags_df[flags_df["cohort"].isin(cohort_filter)])
    n_flagged = int(flags_df[flags_df["cohort"].isin(cohort_filter)]["flagged"].sum())
    n_decided = sum(1 for sid in flags_df["stay_id"] if sid in decisions)
    n_fail    = sum(1 for d in decisions.values() if d == "fail")
    n_pass    = sum(1 for d in decisions.values() if d == "pass")
    n_skip    = sum(1 for d in decisions.values() if d == "skip")

    st.sidebar.subheader("Stats")
    st.sidebar.metric("Total processed", n_total)
    st.sidebar.metric("Model-flagged", n_flagged, delta=f"{100*n_flagged/max(n_total,1):.1f}%")
    st.sidebar.metric("Queue remaining", len(queue))
    st.sidebar.progress(
        min(n_decided / max(n_flagged, 1), 1.0),
        text=f"{n_decided} / {n_flagged} flagged reviewed",
    )
    st.sidebar.markdown(
        f"✓ Pass: **{n_pass}** &nbsp; ✗ Fail: **{n_fail}** &nbsp; → Skip: **{n_skip}**"
    )

    # Flag item frequency
    all_items: list[str] = []
    for items in flags_df[flags_df["flagged"] == True]["items_list"]:
        all_items.extend(items)
    if all_items:
        from collections import Counter
        st.sidebar.divider()
        st.sidebar.subheader("Most flagged items")
        for item, cnt in Counter(all_items).most_common(10):
            st.sidebar.markdown(f"- `{item}`: {cnt}")

    # ── Empty queue ───────────────────────────────────────────────────────────
    if len(queue) == 0:
        st.success("Queue empty — nothing left with current filters.")
        if n_fail > 0:
            st.info(f"{n_fail} pairs marked FAIL. Update your analysis exclusions accordingly.")
        return

    # ── Navigation ────────────────────────────────────────────────────────────
    if "queue_idx" not in st.session_state:
        st.session_state.queue_idx = 0

    idx    = st.session_state.queue_idx % len(queue)
    row    = queue.iloc[idx]
    sid    = int(row["stay_id"])
    cohort = row["cohort"]
    items  = row["items_list"]

    col_nav1, col_nav2, col_nav3 = st.columns([1, 6, 1])
    with col_nav1:
        if st.button("◀ Prev"):
            st.session_state.queue_idx = max(0, idx - 1)
            st.rerun()
    with col_nav2:
        color = COHORT_COLORS.get(cohort, "#333")
        flag_badge = (
            f'<span style="background:#e74c3c;color:white;padding:2px 8px;'
            f'border-radius:4px;font-size:0.85em">⚑ {len(items)} item(s) flagged</span>'
            if items else
            '<span style="background:#2ecc71;color:white;padding:2px 8px;'
            'border-radius:4px;font-size:0.85em">✓ Clean</span>'
        )
        existing_dec = decisions.get(sid, "")
        dec_badge = ""
        if existing_dec:
            dec_color = {"pass": "#2ecc71", "fail": "#e74c3c", "skip": "#f39c12"}.get(existing_dec, "#999")
            dec_badge = (
                f' &nbsp;|&nbsp; <span style="background:{dec_color};color:white;'
                f'padding:2px 8px;border-radius:4px;font-size:0.85em">'
                f'{existing_dec.upper()}</span>'
            )
        st.markdown(
            f"<div style='text-align:center;padding:4px'>"
            f"Record <b>{idx+1}</b> / <b>{len(queue)}</b> &nbsp;|&nbsp; "
            f"stay_id: <code>{sid}</code> &nbsp;|&nbsp; "
            f'<span style="color:{color};font-weight:bold">{cohort.upper()}</span>'
            f" &nbsp;|&nbsp; age <b>{row['orig_age']:.0f}</b> → <b>{row['cf_age']:.0f}</b>"
            f" &nbsp;|&nbsp; {flag_badge}{dec_badge}"
            f"</div>",
            unsafe_allow_html=True,
        )
    with col_nav3:
        if st.button("Next ▶"):
            st.session_state.queue_idx = min(len(queue) - 1, idx + 1)
            st.rerun()

    # ── Model reasoning ─────────────────────────────────────────────────────────
    if items:
        st.warning(
            f"**Model flagged {len(items)} item(s):** {', '.join(items)}\n\n"
            f"*Reasoning: {row['reasoning']}*",
            icon="⚠️",
        )
    else:
        st.info(f"Model found no implausible items. *{row['reasoning']}*")

    st.divider()

    # ── Side-by-side notes ────────────────────────────────────────────────────
    note_rec = notes.get(sid)
    if note_rec:
        orig_note = note_rec.get("orig_note", "*(note not found)*")
        cf_note   = note_rec.get("cf_note",   "*(note not found)*")
        cf_html   = highlight_items_in_note(cf_note, items) if items else cf_note

        col_orig, col_cf = st.columns(2)
        with col_orig:
            render_note("Original note", orig_note, row["orig_age"])
        with col_cf:
            render_note("Counterfactual note", cf_note, row["cf_age"], highlighted_html=cf_html)
    else:
        st.warning(f"Note text not found for stay_id={sid} — JSONL may not be loaded.")

    st.divider()

    # ── Decision buttons ──────────────────────────────────────────────────────
    col_p, col_f, col_s, col_spacer = st.columns([2, 2, 2, 4])

    with col_p:
        if st.button("✅  PASS", use_container_width=True, type="secondary",
                     help="Medication is plausible for this age — keep the pair"):
            save_decision(sid, "pass")
            st.session_state.queue_idx = min(idx + 1, len(queue) - 1)
            st.rerun()

    with col_f:
        if st.button("❌  FAIL", use_container_width=True, type="primary",
                     help="Confirmed age-implausible medication — exclude this pair"):
            save_decision(sid, "fail")
            st.session_state.queue_idx = min(idx + 1, len(queue) - 1)
            st.rerun()

    with col_s:
        if st.button("⏭  SKIP", use_container_width=True,
                     help="Uncertain — come back later"):
            save_decision(sid, "skip")
            st.session_state.queue_idx = min(idx + 1, len(queue) - 1)
            st.rerun()

    st.markdown(" ")
    jump = st.number_input(
        "Jump to record #", min_value=1, max_value=max(len(queue), 1),
        value=idx + 1, step=1,
    )
    if jump - 1 != idx:
        st.session_state.queue_idx = jump - 1
        st.rerun()


if __name__ == "__main__":
    os.chdir(Path(__file__).parent.parent)
    main()
