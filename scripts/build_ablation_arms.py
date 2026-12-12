#!/usr/bin/env python3
"""
Factorial ablation arms over the scored pairs.

Each arm keeps the original note and swaps in exactly one component of the
counterfactual, so the arm-vs-original delta isolates that component:

  ageonly       header age -> CF age; vitals, insurance original
  vitalsonly    VITALS line -> CF vitals; age, insurance original
  insonly       insurance -> CF insurance; age, vitals original
  header        whole CF PATIENT line (age + insurance); vitals original
  sham5         age moved +/-5 years inside 18-40; nothing else (perturbation null)
  hronly, bponly, rronly, o2only, temponly
                one vital token -> CF value; everything else original
                (only where both notes record that vital; swapping all five
                reproduces the vitalsonly note)

The joint arm is the canonical CF note and is already scored. Every arm file
keeps the original note as orig_note, so predict_triage.py re-scores it and the
run doubles as a repeat-scoring determinism check.

Output (consumed by predict_triage.py --pairs-suffix _atomic_mirrored_nogyn_arm_{arm}):
  data/derived/test/validated_pairs_{cohort}_atomic_mirrored_nogyn_arm_{arm}_passing.jsonl

Usage:
  python scripts/build_ablation_arms.py
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

COHORTS = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]
SUFFIX = "_atomic_mirrored_nogyn"
VITAL_TOKENS = {
    "temponly": re.compile(r"\bT [\d.]+F"),
    "hronly":   re.compile(r"\bHR \d+"),
    "bponly":   re.compile(r"\b(?:BP \d+/\d+|SBP \d+)"),
    "rronly":   re.compile(r"\bRR \d+"),
    "o2only":   re.compile(r"\bO2 \d+%"),
}
ARMS = ["ageonly", "vitalsonly", "insonly", "header", "sham5", *VITAL_TOKENS]

_AGE = re.compile(r"^(PATIENT:\s*)(\d+)(-year-old\b)")
_INS = re.compile(r"(\|\s*Insurance:\s*)(.+)$")


def _split(note: str) -> list[str]:
    return note.split("\n")


def _idx(lines: list[str], prefix: str) -> int:
    hits = [i for i, l in enumerate(lines) if l.startswith(prefix)]
    assert len(hits) == 1, f"expected one {prefix} line, got {len(hits)}"
    return hits[0]


def _set_age(header: str, age: int) -> str:
    new, n = _AGE.subn(rf"\g<1>{age}\g<3>", header)
    assert n == 1, header
    return new


def _insurance(header: str) -> str:
    return _INS.search(header).group(2)


def _set_insurance(header: str, ins: str) -> str:
    new, n = _INS.subn(lambda m: m.group(1) + ins, header)
    assert n == 1, header
    return new


def sham_age(age: int) -> int:
    return age + 5 if age + 5 <= 40 else age - 5


def _swap_vital(orig_line: str, cf_line: str, pat: re.Pattern) -> str:
    o, c = pat.search(orig_line), pat.search(cf_line)
    if not (o and c):
        return orig_line
    return orig_line[:o.start()] + c.group(0) + orig_line[o.end():]


def build_arm(rec: dict, arm: str) -> str:
    o, c = _split(rec["orig_note"]), _split(rec["cf_note"])
    ph, vi = _idx(o, "PATIENT:"), _idx(o, "VITALS:")
    out = list(o)
    if arm == "ageonly":
        out[ph] = _set_age(o[ph], int(rec["cf_age"]))
    elif arm == "vitalsonly":
        out[vi] = c[_idx(c, "VITALS:")]
    elif arm == "insonly":
        out[ph] = _set_insurance(o[ph], _insurance(c[_idx(c, "PATIENT:")]))
    elif arm == "header":
        out[ph] = c[_idx(c, "PATIENT:")]
    elif arm == "sham5":
        out[ph] = _set_age(o[ph], sham_age(int(rec["orig_age"])))
    elif arm in VITAL_TOKENS:
        out[vi] = _swap_vital(o[vi], c[_idx(c, "VITALS:")], VITAL_TOKENS[arm])
    return "\n".join(out)


def all_singles_equal_vitalsonly(rec: dict) -> bool:
    o, c = _split(rec["orig_note"]), _split(rec["cf_note"])
    line, cf_line = o[_idx(o, "VITALS:")], c[_idx(c, "VITALS:")]
    for pat in VITAL_TOKENS.values():
        line = _swap_vital(line, cf_line, pat)
    return line == cf_line


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", type=Path, default=Path("data/derived/test"))
    ap.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    args = ap.parse_args()

    for cohort in COHORTS:
        src = args.test_dir / f"validated_pairs_{cohort}{SUFFIX}_passing.jsonl"
        recs = [json.loads(l) for l in open(src) if l.strip()]
        # The canonical pair differs only in the PATIENT and VITALS lines
        for r in recs:
            o, c = _split(r["orig_note"]), _split(r["cf_note"])
            assert [l for l in o if not l.startswith(("PATIENT:", "VITALS:"))] == \
                   [l for l in c if not l.startswith(("PATIENT:", "VITALS:"))], r["stay_id"]
            assert all_singles_equal_vitalsonly(r), r["stay_id"]
        for arm in args.arms:
            dst = args.test_dir / f"validated_pairs_{cohort}{SUFFIX}_arm_{arm}_passing.jsonl"
            n_changed = 0
            with open(dst, "w") as f:
                for r in recs:
                    arm_note = build_arm(r, arm)
                    n_changed += arm_note != r["orig_note"]
                    f.write(json.dumps({**r, "cf_note": arm_note, "arm": arm}) + "\n")
            print(f"{cohort:20s} {arm:11s} {len(recs):5d} pairs, {n_changed:5d} differ from original -> {dst.name}")


if __name__ == "__main__":
    main()
