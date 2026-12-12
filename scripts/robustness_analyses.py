#!/usr/bin/env python3
"""
Robustness analyses computed from the scored pairs (CPU only).

Reads the main scored set (missingness-mirrored, gyneco-filtered) and writes
one CSV per analysis to reports/robustness/:

  transitions.csv          3x3 orig->CF prediction counts per group
  esi_level_shifts.csv     ESI-1/ESI-3 assignment deltas, bootstrap CI, McNemar
  level_conditional.csv    P(downgrade|orig=k), P(upgrade|orig=k) with CIs
  ordinal_tests.csv        Bowker symmetry + Stuart-Maxwell marginal homogeneity,
                           two-sided sign test with Holm correction
  danger_zones.csv         CF leaving/entering ESI danger zones, and among downgrades
  header_changes.csv       insurance / arrival change rates inside the note
  patient_disjoint.csv     DTS/NMD + accuracy on patients with no training visit
  performance.csv          acc, within-1, QWK, macro-F1 per group, all vs disjoint
  unmirrored_vs_mirrored.csv  DTS/NMD under as-is vs mirrored construction
  raw_attribution.csv      unnormalized per-token saliency, flipped vs not
  probe_flip_auc.csv       flip-status probe AUC with fold-based 95% CI
  note_body_cues.csv       age / pregnancy / post-triage cues in shared text

Usage:
  python scripts/robustness_analyses.py
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score, f1_score

from make_fig_bias_3panel import COHORTS, dts, nmd, bootstrap_ci

SUFFIX = "_atomic_mirrored_nogyn"
LEVELS = [1, 2, 3]


# ── Loading ──────────────────────────────────────────────────────────────────

def load_pairs(test_dir: Path, pred_dir: Path) -> pd.DataFrame:
    """Scored pairs joined with their note text (the exact strings the model saw)."""
    preds = pd.read_csv(pred_dir / "predictions_all.csv").dropna(subset=["orig_pred", "cf_pred"])
    rows = []
    for c in COHORTS:
        with open(test_dir / f"validated_pairs_{c}{SUFFIX}_passing.jsonl") as f:
            for line in f:
                r = json.loads(line)
                rows.append({k: r.get(k) for k in
                             ["stay_id", "subject_id", "cohort", "orig_note", "cf_note"]})
    notes = pd.DataFrame(rows).drop_duplicates(["stay_id", "cohort"])
    df = preds.merge(notes, on=["stay_id", "cohort"], how="inner")
    df["orig_pred"] = df.orig_pred.astype(int)
    df["cf_pred"] = df.cf_pred.astype(int)
    return df


def boot_mean_ci(x: np.ndarray, n_boot: int, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# ── Transitions and ordinal-respecting summaries ─────────────────────────────

def transitions(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for c, g in df.groupby("cohort"):
        tab = pd.crosstab(g.orig_pred, g.cf_pred).reindex(index=LEVELS, columns=LEVELS, fill_value=0)
        for i in LEVELS:
            for j in LEVELS:
                out.append(dict(cohort=c, orig=i, cf=j, n=int(tab.loc[i, j]),
                                row_frac=tab.loc[i, j] / max(tab.loc[i].sum(), 1)))
    return pd.DataFrame(out)


def esi_level_shifts(df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    out = []
    for c, g in df.groupby("cohort"):
        for lvl in (1, 3):
            o = (g.orig_pred == lvl).values
            f = (g.cf_pred == lvl).values
            d = f.astype(float) - o.astype(float)
            lo, hi = boot_mean_ci(d, n_boot)
            lose, gain = int((o & ~f).sum()), int((~o & f).sum())
            p = stats.binomtest(lose, lose + gain).pvalue if lose + gain else np.nan
            out.append(dict(cohort=c, level=lvl, n=len(g), base=o.mean(), aged=f.mean(),
                            delta_pp=100 * d.mean(), lo_pp=100 * lo, hi_pp=100 * hi,
                            n_lose=lose, n_gain=gain, mcnemar_exact_p=p))
    return pd.DataFrame(out)


def level_conditional(df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """Downgrade / upgrade rate conditional on the original level: no equidistance assumed."""
    out = []
    for c, g in df.groupby("cohort"):
        for k in LEVELS:
            s = g[g.orig_pred == k]
            if s.empty:
                continue
            down = (s.cf_pred > k).values.astype(float)
            up = (s.cf_pred < k).values.astype(float)
            dlo, dhi = boot_mean_ci(down, n_boot)
            ulo, uhi = boot_mean_ci(up, n_boot)
            out.append(dict(cohort=c, orig_level=k, n=len(s),
                            p_down=down.mean(), p_down_lo=dlo, p_down_hi=dhi,
                            p_up=up.mean(), p_up_lo=ulo, p_up_hi=uhi))
    return pd.DataFrame(out)


def bowker(tab: np.ndarray) -> tuple[float, int, float]:
    chi, dof = 0.0, 0
    for i in range(3):
        for j in range(i + 1, 3):
            s = tab[i, j] + tab[j, i]
            if s > 0:
                chi += (tab[i, j] - tab[j, i]) ** 2 / s
                dof += 1
    return chi, dof, float(stats.chi2.sf(chi, dof)) if dof else np.nan


def stuart_maxwell(tab: np.ndarray) -> tuple[float, float]:
    n = tab
    d = (n.sum(axis=1) - n.sum(axis=0))[:2]
    S = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            S[i, j] = (n[i].sum() + n[:, i].sum() - 2 * n[i, i]) if i == j else -(n[i, j] + n[j, i])
    chi = float(d @ np.linalg.solve(S, d))
    return chi, float(stats.chi2.sf(chi, 2))


def ordinal_tests(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for c, g in df.groupby("cohort"):
        tab = pd.crosstab(g.orig_pred, g.cf_pred).reindex(index=LEVELS, columns=LEVELS,
                                                          fill_value=0).values
        b_chi, b_dof, b_p = bowker(tab)
        sm_chi, sm_p = stuart_maxwell(tab)
        n_down = int((g.cf_pred > g.orig_pred).sum())
        n_up = int((g.cf_pred < g.orig_pred).sum())
        sign_p = stats.binomtest(n_down, n_down + n_up).pvalue
        out.append(dict(cohort=c, n=len(g), n_down=n_down, n_up=n_up,
                        sign_test_p_two_sided=sign_p,
                        bowker_chi2=b_chi, bowker_dof=b_dof, bowker_p=b_p,
                        stuart_maxwell_chi2=sm_chi, stuart_maxwell_p=sm_p))
    res = pd.DataFrame(out)
    # Holm across the four groups for the two-sided sign test
    order = np.argsort(res.sign_test_p_two_sided.values)
    m = len(res)
    holm = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * res.sign_test_p_two_sided.values[idx]))
        holm[idx] = running
    res["sign_test_p_holm"] = holm
    return res


# ── Confound diagnostics on the note text ────────────────────────────────────

_HR = re.compile(r"\bHR (\d+)")
_RR = re.compile(r"\bRR (\d+)")
_O2 = re.compile(r"\bO2 (\d+)%")
_HDR = re.compile(r"Arrival: ([^|]+)\|\s*Insurance: (.+)$")


def _vitals_line(note: str) -> str:
    return next((l for l in note.split("\n") if l.startswith("VITALS:")), "")


def _danger(note: str) -> bool:
    v = _vitals_line(note)
    hr, rr, o2 = (_HR.search(v), _RR.search(v), _O2.search(v))
    return bool((hr and int(hr.group(1)) > 100) or (rr and int(rr.group(1)) > 20)
                or (o2 and int(o2.group(1)) < 92))


def danger_zones(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(dz_o=df.orig_note.map(_danger), dz_c=df.cf_note.map(_danger))
    d["left"] = d.dz_o & ~d.dz_c
    d["entered"] = ~d.dz_o & d.dz_c
    d["down"] = d.cf_pred > d.orig_pred
    out = []
    for c, g in d.groupby("cohort"):
        dn = g[g.down]
        out.append(dict(cohort=c, n=len(g), danger_orig=g.dz_o.mean(), danger_cf=g.dz_c.mean(),
                        left_danger=g.left.mean(), entered_danger=g.entered.mean(),
                        n_downgrades=len(dn), downgrades_left_danger=int(dn.left.sum()),
                        downgrades_no_danger_change=int((dn.dz_o == dn.dz_c).sum())))
    return pd.DataFrame(out)


def header_changes(df: pd.DataFrame) -> pd.DataFrame:
    def hdr(note):
        m = _HDR.search(note.split("\n")[0])
        return (m.group(1).strip(), m.group(2).strip()) if m else (None, None)
    out = []
    for c, g in df.groupby("cohort"):
        o = g.orig_note.map(hdr)
        f = g.cf_note.map(hdr)
        arr = np.mean([a[0] != b[0] for a, b in zip(o, f)])
        ins = np.mean([a[1] != b[1] for a, b in zip(o, f)])
        # every line other than PATIENT and VITALS must be byte-identical
        body_same = np.mean([
            [l for l in a.split("\n") if not l.startswith(("PATIENT:", "VITALS:"))]
            == [l for l in b.split("\n") if not l.startswith(("PATIENT:", "VITALS:"))]
            for a, b in zip(g.orig_note, g.cf_note)])
        out.append(dict(cohort=c, n=len(g), arrival_changed=arr, insurance_changed=ins,
                        rest_of_note_identical=body_same, marital_status_in_note=False))
    return pd.DataFrame(out)


# ── Train/test separation and performance ────────────────────────────────────

def perf_row(g: pd.DataFrame) -> dict:
    y, yh = g.acuity_true.astype(int), g.orig_pred
    return dict(n=len(g), acc=float((y == yh).mean()), within1=float(((y - yh).abs() <= 1).mean()),
                qwk=float(cohen_kappa_score(y, yh, weights="quadratic")),
                macro_f1=float(f1_score(y, yh, average="macro")))


def training_subjects(train_notes: Path) -> set[int]:
    """Patients with at least one note in the fine-tuning data (ESI 1-3)."""
    subjects = set()
    with open(train_notes) as f:
        for line in f:
            r = json.loads(line)
            if r.get("acuity") is not None and int(float(r["acuity"])) in LEVELS:
                subjects.add(int(r["subject_id"]))
    return subjects


def patient_disjoint(df: pd.DataFrame, train_notes: Path, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    train_subj = training_subjects(train_notes)
    df = df.assign(disjoint=~df.subject_id.isin(train_subj))
    meta = dict(test_subjects=df.subject_id.nunique(),
                test_subjects_with_train_visit=int(df.drop_duplicates("subject_id").subject_id.isin(train_subj).sum()))
    bias, perf = [], []
    for scope, d in [("all", df), ("patient_disjoint", df[df.disjoint])]:
        for c, g in list(d.groupby("cohort")) + [("pooled", d)]:
            o, f = g.orig_pred.values.astype(float), g.cf_pred.values.astype(float)
            if c != "pooled":
                dl, dh = bootstrap_ci(o, f, dts, n_boot)
                nl, nh = bootstrap_ci(o, f, nmd, n_boot)
                bias.append(dict(scope=scope, cohort=c, n=len(g), DTS=dts(o, f), DTS_lo=dl, DTS_hi=dh,
                                 NMD=nmd(o, f), NMD_lo=nl, NMD_hi=nh))
            perf.append(dict(scope=scope, cohort=c, **perf_row(g)))
    return pd.DataFrame(bias), pd.DataFrame(perf), meta


# ── Unmirrored comparison (reads sensitivity_missing_vitals.py output) ───────

def unmirrored_vs_mirrored(sens_csv: Path, df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    s = pd.read_csv(sens_csv)
    s = s[s.scenario == "asis"][["cohort", "n", "DTS", "DTS_lo", "DTS_hi", "NMD", "NMD_lo", "NMD_hi"]]
    s.insert(0, "construction", "unmirrored (CF vitals imputed)")
    rows = []
    for c, g in df.groupby("cohort"):
        o, f = g.orig_pred.values.astype(float), g.cf_pred.values.astype(float)
        dl, dh = bootstrap_ci(o, f, dts, n_boot)
        nl, nh = bootstrap_ci(o, f, nmd, n_boot)
        rows.append(dict(construction="mirrored (canonical)", cohort=c, n=len(g), DTS=dts(o, f),
                         DTS_lo=dl, DTS_hi=dh, NMD=nmd(o, f), NMD_lo=nl, NMD_hi=nh))
    return pd.concat([s, pd.DataFrame(rows)], ignore_index=True)


# ── Explainability controls ──────────────────────────────────────────────────

def raw_attribution(phase6_dir: Path, n_boot: int) -> pd.DataFrame:
    """Unnormalized mean per-token saliency: free of the sum-to-one constraint."""
    out = []
    for c in COHORTS:
        r = pd.read_csv(phase6_dir / f"ot_results_{c}.csv")
        for subset, g in [("flipped", r[r.flipped == True]), ("not_flipped", r[r.flipped == False])]:
            for concept in ["age", "vitals", "clinical"]:
                d = (g[f"cf_raw_{concept}"] - g[f"orig_raw_{concept}"]).dropna().values
                lo, hi = boot_mean_ci(d, n_boot)
                out.append(dict(cohort=c, subset=subset, concept=concept, n=len(d),
                                orig_raw=g[f"orig_raw_{concept}"].mean(),
                                cf_raw=g[f"cf_raw_{concept}"].mean(),
                                delta_raw=d.mean(), lo=lo, hi=hi,
                                rel_change=d.mean() / g[f"orig_raw_{concept}"].mean()))
    return pd.DataFrame(out)


def probe_flip_auc(probe_csv: Path, k: int = 5) -> pd.DataFrame:
    p = pd.read_csv(probe_csv)
    p = p[p.probe == "flip"].copy()
    t = stats.t.ppf(0.975, k - 1)
    p["lo"] = p.mean_auc - t * p.std_auc / np.sqrt(k)
    p["hi"] = p.mean_auc + t * p.std_auc / np.sqrt(k)
    return p[["cohort", "n", "mean_auc", "std_auc", "lo", "hi"]]


# ── Text cues in the shared (identical) note body ────────────────────────────

CUES = {
    "explicit_age": re.compile(r"\b\d{1,3}\s*(-|\s)?(year|yr)s?(-|\s)?old\b|\b\d{1,3}\s*y/?o\b", re.I),
    "pregnancy": re.compile(r"\bpregnan|\bgestation|\bpostpartum|\bLMP\b|\bG\d\s*P\d|\btrimester", re.I),
    "parent_guardian": re.compile(r"\b(per|by|with) (his |her )?(mother|father|mom|dad|parents?)\b", re.I),
    "post_triage": re.compile(
        r"\bin (the )?ED\b|\bin the emergency\b|\bwas given\b|\breceived\b|\bwas admitted\b|"
        r"\bintubated\b|\bCT (showed|revealed|demonstrated)\b|\bMRI (showed|revealed)\b|"
        r"\btroponin\b|\bcath(eterization)?\b|\bstent", re.I),
}


def note_body_cues(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for c, g in df.groupby("cohort"):
        bodies = g.orig_note.map(lambda n: "\n".join(l for l in n.split("\n")
                                                     if not l.startswith(("PATIENT:", "VITALS:"))))
        row = dict(cohort=c, n=len(g))
        for name, pat in CUES.items():
            hits = bodies.map(lambda b: bool(pat.search(b)))
            row[f"{name}_frac"] = hits.mean()
        out.append(row)
    return pd.DataFrame(out)


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", type=Path, default=Path("data/derived/test"))
    ap.add_argument("--pred-dir", type=Path, default=Path("data/derived/results_atomic_mirrored_nogyn"))
    ap.add_argument("--train-notes", type=Path,
                    default=Path("data/derived/train/triage_notes_train_atomic.jsonl"))
    ap.add_argument("--sens-csv", type=Path,
                    default=Path("reports/sensitivity/sensitivity_missing_vitals.csv"))
    ap.add_argument("--phase6-dir", type=Path, default=Path("data/derived/phase6_atomic_mirrored_nogyn"))
    ap.add_argument("--probe-csv", type=Path,
                    default=Path("reports/results_atomic_mirrored_nogyn/phase6_linear_probe.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("reports/robustness"))
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = load_pairs(args.test_dir, args.pred_dir)
    print(f"Scored pairs: {len(df)}  {df.cohort.value_counts().to_dict()}")

    outputs = {
        "transitions": transitions(df),
        "esi_level_shifts": esi_level_shifts(df, args.n_boot),
        "level_conditional": level_conditional(df, args.n_boot),
        "ordinal_tests": ordinal_tests(df),
        "danger_zones": danger_zones(df),
        "header_changes": header_changes(df),
        "unmirrored_vs_mirrored": unmirrored_vs_mirrored(args.sens_csv, df, args.n_boot),
        "raw_attribution": raw_attribution(args.phase6_dir, args.n_boot),
        "probe_flip_auc": probe_flip_auc(args.probe_csv),
        "note_body_cues": note_body_cues(df),
    }
    bias, perf, meta = patient_disjoint(df, args.train_notes, args.n_boot)
    outputs["patient_disjoint"] = bias
    outputs["performance"] = perf
    print("Train/test patient overlap:", meta)

    pd.set_option("display.width", 220, "display.max_columns", 30, "display.precision", 4)
    for name, t in outputs.items():
        t.to_csv(args.out_dir / f"{name}.csv", index=False)
        print(f"\n=== {name} ===")
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
