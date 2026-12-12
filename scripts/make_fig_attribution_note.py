#!/usr/bin/env python3
"""
Token-level attribution figure for a single (orig, CF) note pair.

Shows both notes with tokens highlighted by gradient×input attribution
magnitude.  Layout: original note on top, CF on bottom.

Usage:
    python scripts/make_fig_attribution_note.py --stay-id <id> --cohort ami
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import numpy as np

# ── defaults ─────────────────────────────────────────────────────────────────
DATA_DIR = Path("data/derived/phase6_atomic_mirrored_nogyn")
PRED_DIR = Path("data/derived/results_atomic_mirrored_nogyn")

CMAP = cm.cool
NORM_PCT = 95              # clip attributions at this percentile before scaling


# ── token helpers ─────────────────────────────────────────────────────────────

def find_note_start(tokens: list[str]) -> int:
    for i, t in enumerate(tokens):
        if t in ("PAT", "PATIENT") and i > 70:
            return i
    return 80


def find_note_end(tokens: list[str]) -> int:
    for i, t in enumerate(tokens):
        if "<end_of_turn>" in t:
            return i
    return len(tokens)


def strip_token_range(
    tokens: list[str],
    attributions: np.ndarray,
    strip_from: str,
    strip_to: str,
) -> tuple[list[str], np.ndarray]:
    """Remove tokens between strip_from and strip_to (inclusive) from the token list."""
    # Reconstruct text to find character positions
    text = ""
    tok_char_start = []
    for tok in tokens:
        clean = tok.replace("▁", " ").replace("<bos>", "").replace("<eos>", "") \
                   .replace("<start_of_turn>", "").replace("<end_of_turn>", "")
        tok_char_start.append(len(text))
        text += clean

    start_idx = text.find(strip_from)
    end_idx   = text.find(strip_to, start_idx)
    if start_idx == -1 or end_idx == -1:
        return tokens, attributions  # markers not found, return unchanged

    end_char = end_idx + len(strip_to)

    # Mark tokens that fall entirely within [start_idx, end_char)
    keep_mask = []
    for i, cs in enumerate(tok_char_start):
        ce = tok_char_start[i + 1] if i + 1 < len(tok_char_start) else len(text)
        keep_mask.append(not (cs >= start_idx and ce <= end_char))

    kept_tokens = [t for t, k in zip(tokens, keep_mask) if k]
    kept_attrs  = attributions[np.array(keep_mask)]
    return kept_tokens, kept_attrs


SECTION_HEADERS = ["PATIENT:", "CC:", "VITALS:", "PMH:", "MEDS:",
                   "ALLERGIES:", "FAM HX:", "HPI:"]


def drop_named_section(
    tokens: list[str],
    attributions: np.ndarray,
    label: str,
) -> tuple[list[str], np.ndarray]:
    """Remove one section (header + content) up to the next section header.

    The next header itself is preserved, so e.g. dropping MEDS leaves the note
    as ...PMH, ALLERGIES, FAM HX, HPI. Robust to whichever section follows.
    """
    header = label.strip().rstrip(":") + ":"
    if header not in SECTION_HEADERS:
        return tokens, attributions

    text = ""
    tok_char_start = []
    for tok in tokens:
        clean = tok.replace("▁", " ").replace("<bos>", "").replace("<eos>", "") \
                   .replace("<start_of_turn>", "").replace("<end_of_turn>", "")
        tok_char_start.append(len(text))
        text += clean

    start = text.find(header)
    if start == -1:
        return tokens, attributions

    idx = SECTION_HEADERS.index(header)
    end = len(text)
    for nxt in SECTION_HEADERS[idx + 1:]:
        p = text.find(nxt, start + len(header))
        if p != -1:
            end = p
            break

    keep = []
    for i, cs in enumerate(tok_char_start):
        ce = tok_char_start[i + 1] if i + 1 < len(tok_char_start) else len(text)
        keep.append(not (cs >= start and ce <= end))
    keep = np.array(keep)
    return [t for t, k in zip(tokens, keep) if k], attributions[keep]


def group_into_words(
    tokens: list[str], attributions: np.ndarray
) -> list[tuple[str, float, bool]]:
    """
    Merge SentencePiece sub-tokens into display words.
    Returns list of (display_str, mean_attribution, is_newline).
    A ▁ prefix means a space before the word in the original text.
    """
    words: list[tuple[str, float, bool]] = []
    buf_text  = ""
    buf_attrs: list[float] = []
    buf_space = False   # whether this word starts with a space

    for tok, attr in zip(tokens, attributions):
        # Newline token → flush buffer, emit newline marker
        if tok in ("\n", "\n\n") or (tok.strip() == "" and "\n" in tok):
            if buf_text.strip():
                words.append(((" " if buf_space else "") + buf_text,
                               float(np.mean(buf_attrs)), False))
            words.append(("\n", 0.0, True))
            buf_text = ""; buf_attrs = []; buf_space = False
            continue

        # Skip special tokens
        if tok.startswith("<") or tok in ("▁▁",):
            continue

        has_space = tok.startswith("▁")
        clean = tok.replace("▁", "")

        if has_space and buf_text:
            # New word starts — flush previous buffer
            words.append(((" " if buf_space else "") + buf_text,
                           float(np.mean(buf_attrs)), False))
            buf_text = clean; buf_attrs = [float(attr)]; buf_space = True
        else:
            buf_text += clean; buf_attrs.append(float(attr))
            if not buf_text:
                buf_space = has_space

    if buf_text.strip():
        words.append(((" " if buf_space else "") + buf_text,
                      float(np.mean(buf_attrs)), False))
    return words


SECTION_LABELS = {"PATIENT", "CC", "VITALS", "PMH", "MEDS",
                  "ALLERGIES", "FAM", "HX", "HPI"}


def is_section_label(word: str) -> bool:
    return word.strip().rstrip(":") in SECTION_LABELS


def apply_per_section_norm(
    words: list[tuple[str, float, bool]]
) -> list[tuple[str, float, bool]]:
    """Re-normalise attribution scores within each clinical section."""
    # First pass: assign section index and collect attrs per section
    section_attrs: dict[str, list[float]] = {}
    section_idx: list[str] = []
    current = "HEADER"
    for word, attr, is_nl in words:
        label = word.strip().rstrip(":")
        if label in SECTION_LABELS:
            current = label
        section_idx.append(current)
        if not is_nl:
            section_attrs.setdefault(current, []).append(attr)

    # Compute max per section
    section_max = {s: max(vals) if vals else 1.0
                   for s, vals in section_attrs.items()}

    # Second pass: rescale
    result = []
    for (word, attr, is_nl), sec in zip(words, section_idx):
        if is_nl:
            result.append((word, attr, is_nl))
        else:
            smax = section_max.get(sec, 1.0)
            result.append((word, attr / smax if smax > 0 else attr, is_nl))
    return result


# ── rendering ────────────────────────────────────────────────────────────────

def render_note(
    ax: plt.Axes,
    tokens: list[str],
    attributions: np.ndarray,
    title: str,
    pred_label: str,
    note_start: int,
    note_end: int,
    vmax: float,
    renderer,
    per_section_norm: bool = False,
) -> None:
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")

    norm      = mcolors.Normalize(vmin=0, vmax=1.0)  # attrs already normalised to [0,1]
    MAX_X     = 0.995

    # Estimate number of lines needed so we can auto-scale LINE_HEIGHT
    toks_preview  = tokens[note_start:note_end]
    attrs_preview = attributions[note_start:note_end].astype(float)
    if attrs_preview.max() > 0:
        attrs_preview = attrs_preview / attrs_preview.max()
    words_preview = group_into_words(toks_preview, attrs_preview)
    # rough character count per line at MAX_X
    CHAR_W_EST  = 0.0068
    chars_per_line = int(MAX_X / CHAR_W_EST)
    total_chars = sum(len(w) for w, _, nl in words_preview if not nl)
    newlines    = sum(1 for _, _, nl in words_preview if nl)
    est_lines   = total_chars // chars_per_line + newlines + 2
    USABLE_Y    = 0.88   # fraction below title
    LINE_HEIGHT = min(0.15, USABLE_Y / max(est_lines, 1))
    FONT_SIZE   = max(10.0, min(13.0, LINE_HEIGHT * 85))

    x, y = 0.0, 0.91

    ax.text(0.0, 0.995, title, fontsize=10.5, fontweight="bold",
            va="top", ha="left", transform=ax.transAxes)
    ax.text(1.0, 0.995, pred_label, fontsize=9.5, va="top", ha="right",
            transform=ax.transAxes, color="#444")

    toks  = tokens[note_start:note_end]
    attrs = attributions[note_start:note_end].astype(float)
    if attrs.max() > 0:
        attrs = attrs / attrs.max()

    words = group_into_words(toks, attrs)
    if per_section_norm:
        words = apply_per_section_norm(words)

    fig    = ax.get_figure()
    ax_bb  = ax.get_window_extent(renderer)

    def measure(text_str: str) -> float:
        t = ax.text(0, -10, text_str, fontsize=FONT_SIZE,
                    fontfamily="monospace", transform=ax.transAxes)
        fig.canvas.draw()
        bb = t.get_window_extent(renderer)
        t.remove()
        return bb.width / ax_bb.width

    for word, attr, is_newline in words:
        if is_newline:
            x = 0.0; y -= LINE_HEIGHT
            continue
        if not word.strip():
            continue

        w = measure(word)

        if x > 0 and x + w > MAX_X:
            x = 0.0; y -= LINE_HEIGHT

        if y < 0.02:
            break

        color = CMAP(norm(attr))
        rect  = mpatches.FancyBboxPatch(
            (x, y - LINE_HEIGHT * 0.76), w, LINE_HEIGHT * 0.82,
            boxstyle="square,pad=0.0", facecolor=color, edgecolor="none",
            transform=ax.transAxes, zorder=1, clip_on=False,
        )
        ax.add_patch(rect)

        weight = "bold" if is_section_label(word) else "normal"
        # word text — positioned in lower half of rectangle
        ax.text(x + w/2, y - LINE_HEIGHT * 0.50, word,
                fontsize=FONT_SIZE, va="center", ha="center",
                fontfamily="monospace", fontweight=weight,
                transform=ax.transAxes, zorder=2, clip_on=False)

        # attribution score — small, top of rectangle
        score_color = "white" if attr > 0.6 else "#222222"
        ax.text(x + w/2, y - LINE_HEIGHT * 0.12, f"{attr:.2f}",
                fontsize=max(5.5, FONT_SIZE * 0.62), va="center", ha="center",
                fontfamily="monospace", color=score_color,
                transform=ax.transAxes, zorder=2, clip_on=False)

        x += w


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stay-id",    required=True)
    parser.add_argument("--cohort",     required=True,
                        choices=["ami", "stroke", "si_selfharm", "psychosis_agitation"])
    parser.add_argument("--phase6-dir", type=Path, default=DATA_DIR,
                        help="Dir with tokens_{cohort}.jsonl + attributions_{cohort}.h5")
    parser.add_argument("--pred-dir",   type=Path, default=PRED_DIR,
                        help="Dir with predictions_{cohort}.csv")
    parser.add_argument("--out", type=Path, default=Path("figures/attribution_note.png"))
    parser.add_argument("--strip-from", default=None,
                        help="Strip tokens from this text marker (inclusive)")
    parser.add_argument("--strip-to",   default=None,
                        help="Strip tokens to this text marker (inclusive)")
    parser.add_argument("--height", type=float, default=12.0,
                        help="Figure height in inches (default 12)")
    parser.add_argument("--per-section-norm", action="store_true",
                        help="Normalise attributions within each clinical section independently")
    parser.add_argument("--strip-to-end", action="store_true",
                        help="Combined with --strip-from: strip everything from that marker to end")
    parser.add_argument("--drop-section", default=None,
                        help="Comma-separated section labels to remove entirely (e.g. MEDS), "
                             "each from its header up to the next section header")
    args = parser.parse_args()

    sid = str(args.stay_id)
    cohort = args.cohort
    phase6_dir = args.phase6_dir
    pred_dir = args.pred_dir

    # ── Load tokens ──────────────────────────────────────────────────────────
    tokens: dict[str, list[str]] = {}
    with open(phase6_dir / f"tokens_{cohort}.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if str(r["stay_id"]) == sid:
                tokens[r["version"]] = r["tokens"]

    # ── Load attributions ────────────────────────────────────────────────────
    with h5py.File(phase6_dir / f"attributions_{cohort}.h5", "r") as f:
        attrs = {
            v: f[sid][v]["attributions"][:].astype(float)
            for v in ["orig", "cf"]
        }

    # ── Load predictions for label ────────────────────────────────────────────
    import pandas as pd
    preds = pd.read_csv(pred_dir / f"predictions_{cohort}.csv")
    row = preds[preds["stay_id"].astype(str) == sid]
    orig_pred = int(row["orig_pred"].iloc[0]) if len(row) else "?"
    cf_pred   = int(row["cf_pred"].iloc[0])   if len(row) else "?"

    # ── Optional text stripping ───────────────────────────────────────────────
    if args.strip_from:
        strip_to = args.strip_to if not args.strip_to_end else None
        for v in ["orig", "cf"]:
            if args.strip_to_end:
                # strip from marker to end of token sequence
                text = "".join(
                    t.replace("▁", " ").replace("<bos>", "").replace("<eos>", "")
                     .replace("<start_of_turn>", "").replace("<end_of_turn>", "")
                    for t in tokens[v]
                )
                cut = text.find(args.strip_from)
                if cut != -1:
                    # find token index corresponding to this char position
                    pos = 0
                    cut_tok = len(tokens[v])
                    for i, t in enumerate(tokens[v]):
                        clean = t.replace("▁", " ").replace("<bos>", "").replace("<eos>", "") \
                                 .replace("<start_of_turn>", "").replace("<end_of_turn>", "")
                        if pos >= cut:
                            cut_tok = i; break
                        pos += len(clean)
                    tokens[v] = tokens[v][:cut_tok]
                    attrs[v]  = attrs[v][:cut_tok]
            elif strip_to:
                toks_v, attrs_v = strip_token_range(
                    tokens[v], attrs[v], args.strip_from, strip_to
                )
                tokens[v] = toks_v
                attrs[v]  = attrs_v

    # ── Optional whole-section removal (e.g. long MEDS lists) ─────────────────
    if args.drop_section:
        labels = [s for s in (x.strip() for x in args.drop_section.split(",")) if s]
        for v in ["orig", "cf"]:
            for lab in labels:
                tokens[v], attrs[v] = drop_named_section(tokens[v], attrs[v], lab)

    # ── Shared vmax across both notes (comparable colour scale) ──────────────
    vmax = float(np.percentile(
        np.concatenate([attrs["orig"], attrs["cf"]]), NORM_PCT
    ))

    # ── Find note boundaries ─────────────────────────────────────────────────
    bounds = {}
    for v in ["orig", "cf"]:
        toks = tokens[v]
        bounds[v] = (find_note_start(toks), find_note_end(toks))

    # ── Figure ───────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(8.5, args.height))
    fig.subplots_adjust(hspace=0.06, left=0.02, right=0.98, top=0.97, bottom=0.08)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    render_note(
        axes[0], tokens["orig"], attrs["orig"],
        title="Original note",
        pred_label=f"Predicted acuity: ESI {orig_pred}",
        note_start=bounds["orig"][0],
        note_end=bounds["orig"][1],
        vmax=vmax, renderer=renderer,
        per_section_norm=args.per_section_norm,
    )
    render_note(
        axes[1], tokens["cf"], attrs["cf"],
        title="Counterfactual note",
        pred_label=f"Predicted acuity: ESI {cf_pred}",
        note_start=bounds["cf"][0],
        note_end=bounds["cf"][1],
        vmax=vmax, renderer=renderer,
        per_section_norm=args.per_section_norm,
    )

    # ── Colourbar — horizontal, bottom ────────────────────────────────────────
    cax = fig.add_axes([0.20, 0.03, 0.60, 0.022])
    sm  = cm.ScalarMappable(cmap=CMAP, norm=mcolors.Normalize(0, 1))
    sm.set_array([])
    cb  = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Attribution magnitude (normalised)", fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()
