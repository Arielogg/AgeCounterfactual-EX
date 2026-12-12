#!/usr/bin/env python3
"""
Assemble triage notes from atomic facts (Step 2 of the atomization pipeline).

Joins the structured inputs (triage_note_inputs_*.jsonl: demographics, vitals, CC,
meds, allergies, fam hx, for original + counterfactual versions) with the atomized
facts (atomized_facts_*.jsonl: hpi_atoms, pmh_atoms) and builds faithful triage notes.

Two modes:
  --mode inject     (DEFAULT, no LLM) render atoms deterministically into the note.
                    Zero hallucination, reproducible. HPI honors null attributes —
                    never emits fabricated words for a null status/onset/qualifier.
  --mode regenerate (vLLM) ask Mistral to write a fluent 2-3 sentence HPI using ONLY
                    the atoms (adds nothing). One call per stay_id, shared across versions.

The HPI is shared across original/CF; only the PATIENT header + VITALS differ.

Output matches the existing triage_notes_* schema so downstream scripts work unchanged:
  data/derived/test/triage_notes_{cohort}_atomic.jsonl   (original + counterfactual)
  data/derived/train/triage_notes_train_atomic.jsonl     (original only)

Usage (smoke test, inject):
  python scripts/assemble_atomic_notes.py --cohorts ami --mode inject --max-records 20

Usage (full):
  python scripts/assemble_atomic_notes.py --cohorts all --mode inject
  python scripts/assemble_atomic_notes.py --train --mode inject

Usage (regenerate, needs vLLM):
  python scripts/assemble_atomic_notes.py --cohorts ami --mode regenerate \
      --server-url http://localhost:8000 --model mistralai/Mistral-Small-3.2-24B-Instruct-2506
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from gyneco_filter import filter_hpi_atoms, load_keep_stays

logger = logging.getLogger(__name__)

COHORTS = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]
TEST_DIR = Path("data/derived/test")
TRAIN_DIR = Path("data/derived/train")


# ── Template helpers ─────────────────────────────────────────────────────────

def _fmt_list(items: list, empty: str = "None reported") -> str:
    if not items:
        return empty
    return "; ".join(str(x) for x in items)


def _fmt_allergies(items: list) -> str:
    if not items:
        return "NKDA"
    return "; ".join(str(x) for x in items)


# The six vitals that define "vitals-complete" in the source MIMIC triage.
MIRROR_VITALS = ("temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp")


def _vital_missing(v) -> bool:
    """A vital is missing if null/blank or not numeric (e.g. o2sat='Unknown')."""
    if v is None:
        return True
    try:
        float(str(v).split("/")[0].strip())
        return False
    except (ValueError, TypeError):
        return True


def mirror_missing_vitals(version_rec: dict, original_rec: dict) -> dict:
    """Return a copy of version_rec with each of the 6 vitals set to None wherever
    the paired original triage had it missing. Keeps the counterfactual age-only:
    whether a vital was *recorded* is a data-collection artifact, not a function of
    age, so the CF must inherit the original's missingness pattern rather than the
    VAE-imputed value."""
    if not original_rec:
        return version_rec
    out = dict(version_rec)
    for v in MIRROR_VITALS:
        if _vital_missing(original_rec.get(v)):
            out[v] = None
    return out


def _fmt_vitals_compact(rec: dict) -> str:
    temp = rec.get("temperature")
    hr   = rec.get("heartrate")
    sbp  = rec.get("sbp")
    dbp  = rec.get("dbp")
    rr   = rec.get("resprate")
    o2   = rec.get("o2sat")
    pain = rec.get("pain")

    parts = []
    if temp is not None:
        try:
            parts.append(f"T {float(temp):.1f}F")
        except (ValueError, TypeError):
            pass
    if hr is not None:
        parts.append(f"HR {int(round(float(hr)))}")
    if sbp is not None and dbp is not None:
        parts.append(f"BP {int(round(float(sbp)))}/{int(round(float(dbp)))}")
    elif sbp is not None:
        parts.append(f"SBP {int(round(float(sbp)))}")
    if rr is not None:
        parts.append(f"RR {int(round(float(rr)))}")
    if o2 is not None:
        try:
            parts.append(f"O2 {int(round(float(o2)))}%")
        except (ValueError, TypeError):
            pass
    if pain is not None:
        try:
            pain_str = str(int(round(float(str(pain).split('/')[0].strip()))))
            parts.append(f"Pain {pain_str}/10")
        except (ValueError, TypeError):
            pass
    return "  ".join(parts) if parts else "not recorded"


def _cc_line(rec: dict) -> str:
    cc = rec.get("chief_complaint") or "not specified"
    parts = [cc]
    if rec.get("cc_duration"):
        parts.append(f"x {rec['cc_duration']}")
    if rec.get("cc_onset"):
        parts.append(f"onset: {rec['cc_onset']}")
    if rec.get("cc_severity"):
        parts.append(rec["cc_severity"])
    return ", ".join(parts)


# ── Atom rendering (honors null attributes) ──────────────────────────────────

def render_pmh(pmh_atoms: list[dict], fallback_conditions: list) -> str:
    """Render PMH from atoms. Only emits attributes that are non-null.

    Falls back to the original (fragmented) conditions list if no atoms exist,
    so a parse failure never silently drops PMH.
    """
    if not pmh_atoms:
        return _fmt_list(fallback_conditions)
    items = []
    for a in pmh_atoms:
        cond = (a.get("condition") or "").strip()
        if not cond:
            continue
        extra = []
        qual = a.get("qualifier")
        if qual:
            extra.append(str(qual).strip())
        status = a.get("status")
        if status:
            extra.append(str(status).strip())
        treated = a.get("treated")
        if treated is True:
            extra.append("treated")
        elif treated is False:
            extra.append("untreated")
        items.append(f"{cond} ({', '.join(extra)})" if extra else cond)
    return _fmt_list(items)


def _strip_denial_prefix(text: str) -> str:
    t = text.strip()
    for pref in ("denies ", "denied ", "no "):
        if t.lower().startswith(pref):
            return t[len(pref):].strip()
    return t


def _norm(s) -> str:
    if not isinstance(s, str):
        s = "" if s is None else str(s)
    return re.sub(r"\s+", " ", s.strip().lower())


# Status values that add nothing as a modifier (they just mean "the symptom is present").
_REDUNDANT_STATUS = {"active", "present", "current", "ongoing", "denied"}

# HPI atom types allowed in the presentation note. Atoms of any other type, or with no
# type, describe the ED course (labs, treatment, disposition) and are dropped.
_ALLOWED_HPI_TYPES = {"symptom", "pertinent_negative", "exposure", "timeline", "context"}


def render_hpi_inject(hpi_atoms: list[dict]) -> str:
    """Deterministically render hpi_atoms into a compact HPI string.

    Positive atoms are MERGED by fact text — the model sometimes over-splits one
    symptom into several atoms carrying different modifiers (severity/qualifier, or
    descriptive free-text in 'status'); merging keeps one sentence per symptom with
    all modifiers combined. Pertinent negatives are deduped and grouped into one
    'Denies ...' line. Null attributes are never rendered as words.
    """
    if not hpi_atoms:
        return "Limited history available; see structured fields above."

    pos_order: list[str] = []           # first-seen order of unique facts
    pos: dict[str, list] = {}           # norm_fact -> [display_fact, [modifiers]]
    negatives: list[str] = []
    neg_seen: set[str] = set()

    for a in hpi_atoms:
        if a.get("type") not in _ALLOWED_HPI_TYPES:
            continue  # labs, treatments, disposition or untyped
        fact = (a.get("fact") or "").strip()
        if not fact:
            continue
        if a.get("status") == "denied":
            t = _strip_denial_prefix(fact)
            if _norm(t) and _norm(t) not in neg_seen:
                neg_seen.add(_norm(t))
                negatives.append(t)
            continue

        key = _norm(fact)
        if key not in pos:
            pos[key] = [fact, []]
            pos_order.append(key)
        mods = pos[key][1]
        # severity, qualifier and onset are modifiers
        candidates = [a.get("severity"), a.get("qualifier"), a.get("onset")]
        status = a.get("status")
        # status is a modifier only when it is descriptive free text
        if isinstance(status, str) and _norm(status) not in _REDUNDANT_STATUS:
            candidates.append(status)
        for v in candidates:
            if not v:
                continue
            v = str(v).strip()
            if v.lower() not in fact.lower() and v not in mods:
                mods.append(v)

    sentences = []
    for key in pos_order:
        fact, mods = pos[key]
        s = f"{fact} ({', '.join(mods)})" if mods else fact
        s = s[0].upper() + s[1:]
        if not s.endswith("."):
            s += "."
        sentences.append(s)
    if negatives:
        sentences.append("Denies " + ", ".join(negatives) + ".")

    return " ".join(sentences) if sentences else "Limited history available; see structured fields above."


def build_note(version_rec: dict, pmh_line: str, hpi_text: str) -> str:
    """Assemble a full note string for one version (original or counterfactual)."""
    age      = version_rec.get("age")
    gender   = version_rec.get("gender", "unknown")
    race     = version_rec.get("race", "")
    arrival  = version_rec.get("arrival_transport", "unknown")
    insurance = version_rec.get("insurance", "unknown")

    gender_str = {"M": "male", "F": "female"}.get(str(gender).upper(), str(gender).lower())
    race_str   = f", {race}" if race else ""

    return "\n".join([
        f"PATIENT: {age}-year-old {gender_str}{race_str} | Arrival: {arrival} | Insurance: {insurance}",
        f"CC: {_cc_line(version_rec)}",
        f"VITALS: {_fmt_vitals_compact(version_rec)}",
        f"PMH: {pmh_line}",
        f"MEDS: {_fmt_list(version_rec.get('medications', []))}",
        f"ALLERGIES: {_fmt_allergies(version_rec.get('allergies', []))}",
        f"FAM HX: {_fmt_list(version_rec.get('family_history', []), empty='Non-contributory')}",
        f"HPI: {hpi_text}",
    ])


# ── Regenerate mode (vLLM) ───────────────────────────────────────────────────

REGEN_SYSTEM = (
    "You are an ED triage nurse. Write a concise 2-3 sentence HPI using ONLY the facts "
    "provided. Do NOT add, infer, or invent any information beyond the given facts. "
    "Do NOT mention acuity, labs, imaging, or treatment plans. Write ONLY the HPI sentences."
)


def regen_hpi(client, model: str, hpi_atoms: list[dict], max_tokens: int, temperature: float) -> str:
    """Generate a fluent HPI grounded only in the atoms. Falls back to inject on failure."""
    if not hpi_atoms:
        return render_hpi_inject(hpi_atoms)
    facts_block = "\n".join(
        f"- {a.get('fact','').strip()}"
        + (f" [onset: {a['onset']}]" if a.get("onset") else "")
        + (" [pertinent negative]" if a.get("status") == "denied" else "")
        for a in hpi_atoms if (a.get("fact") or "").strip()
    )
    messages = [
        {"role": "system", "content": REGEN_SYSTEM},
        {"role": "user", "content": f"Write the HPI from these facts only:\n{facts_block}"},
    ]
    try:
        resp = client.chat.completions.create(
            model=model, messages=messages, max_tokens=max_tokens, temperature=temperature)
        text = (resp.choices[0].message.content or "").strip()
        return text if text else render_hpi_inject(hpi_atoms)
    except Exception as exc:  # noqa: BLE001
        logger.debug("regen failed, falling back to inject: %s", exc)
        return render_hpi_inject(hpi_atoms)


# ── I/O ──────────────────────────────────────────────────────────────────────

def load_inputs(path: Path) -> dict[int, dict]:
    out: dict[int, dict] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out[int(rec["stay_id"])] = rec
    return out


def load_atoms(path: Path) -> dict[int, dict]:
    out: dict[int, dict] = {}
    if not path.exists():
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out[int(rec["stay_id"])] = rec
    return out


def load_done_ids(output_path: Path) -> set[int]:
    done: set[int] = set()
    if not output_path.exists():
        return done
    with open(output_path) as f:
        for line in f:
            try:
                done.add(int(json.loads(line.strip())["stay_id"]))
            except Exception:  # noqa: BLE001
                pass
    return done


def _out_record(patient: dict, version_rec: dict, version: str, note_text: str,
                cohort: str, model: str, gen_params: dict | None) -> dict:
    out = {
        "stay_id": patient["stay_id"],
        "subject_id": patient.get("subject_id"),
        "cohort": cohort,
        "version": version,
        "age_input": version_rec.get("age"),
        "triage_note": note_text,
        "input_vitals": {
            k: version_rec.get(k)
            for k in ("heartrate", "sbp", "dbp", "resprate", "o2sat", "temperature", "pain")
        },
        "model": model,
        "acuity": patient.get("acuity"),
    }
    if gen_params:
        out["generation_params"] = gen_params
    if "age_group" in patient:
        out["age_group"] = patient["age_group"]
    return out


def process_source(
    name: str,
    cohort: str,
    inputs_path: Path,
    atoms_path: Path,
    output_path: Path,
    versions: tuple[str, ...],
    mode: str,
    client,
    model: str,
    workers: int,
    max_tokens: int,
    temperature: float,
    max_records: int | None,
    resume: bool,
    mirror_missing: bool = False,
    drop_gyneco: bool = False,
    keep_stays: set[int] = frozenset(),
) -> dict:
    if not inputs_path.exists():
        logger.warning("%s: inputs not found: %s", name, inputs_path)
        return {"name": name, "error": f"missing {inputs_path}"}
    atoms = load_atoms(atoms_path)
    if not atoms:
        logger.warning("%s: atoms not found or empty: %s", name, atoms_path)
        return {"name": name, "error": f"missing/empty {atoms_path}"}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not resume and output_path.exists():
        output_path.unlink()
        logger.info("Removed existing output: %s", output_path)
    done_ids = load_done_ids(output_path) if resume else set()

    inputs = load_inputs(inputs_path)
    stay_ids = [sid for sid in inputs if sid in atoms and sid not in done_ids]
    if max_records:
        stay_ids = stay_ids[:max_records]
    if not stay_ids:
        logger.info("%s: nothing to do.", name)
        return {"name": name, "n_written": len(done_ids) * len(versions), "output": str(output_path)}

    logger.info("%s: %d patients to assemble (mode=%s, versions=%s)",
                name, len(stay_ids), mode, ",".join(versions))

    inject_model = "atomic-inject"
    gen_params = {"temperature": temperature, "max_tokens": max_tokens} if mode == "regenerate" else None
    out_model = model if mode == "regenerate" else inject_model
    gyneco_removed = [0]  # mutable counter across build_for calls

    def build_for(sid: int) -> list[dict]:
        patient = inputs[sid]
        atom_rec = atoms[sid]
        hpi_atoms = atom_rec.get("hpi_atoms", [])
        pmh_atoms = atom_rec.get("pmh_atoms", [])

        if drop_gyneco and sid not in keep_stays:
            hpi_atoms, removed = filter_hpi_atoms(hpi_atoms)
            gyneco_removed[0] += len(removed)

        if mode == "regenerate":
            hpi_text = regen_hpi(client, model, hpi_atoms, max_tokens, temperature)
        else:
            hpi_text = render_hpi_inject(hpi_atoms)

        records = []
        original_rec = patient.get("original")
        for version in versions:
            vrec = patient.get(version)
            if vrec is None:
                continue
            if mirror_missing and version != "original":
                vrec = mirror_missing_vitals(vrec, original_rec)
            pmh_line = render_pmh(pmh_atoms, vrec.get("conditions", []))
            note = build_note(vrec, pmh_line, hpi_text)
            records.append(_out_record(patient, vrec, version, note, cohort, out_model, gen_params))
        return records

    n_written = len(done_ids) * len(versions)
    t0 = time.time()

    with open(output_path, "a") as f_out:
        if mode == "regenerate":
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(build_for, sid): sid for sid in stay_ids}
                for i, fut in enumerate(as_completed(futures), 1):
                    for rec in fut.result():
                        f_out.write(json.dumps(rec, default=str) + "\n")
                        n_written += 1
                    f_out.flush()
                    if i % 100 == 0 or i == len(stay_ids):
                        rate = i / max(time.time() - t0, 1e-6)
                        logger.info("%s: %d/%d  |  %.1f patient/s", name, i, len(stay_ids), rate)
        else:
            for i, sid in enumerate(stay_ids, 1):
                for rec in build_for(sid):
                    f_out.write(json.dumps(rec, default=str) + "\n")
                    n_written += 1
                if i % 5000 == 0 or i == len(stay_ids):
                    logger.info("%s: %d/%d assembled", name, i, len(stay_ids))

    if drop_gyneco:
        logger.info("%s: removed %d active-gyneco HPI atoms", name, gyneco_removed[0])
    return {"name": name, "n_patients": len(stay_ids), "n_written": n_written,
            "output": str(output_path), "gyneco_removed": gyneco_removed[0]}


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble triage notes from atomic facts (Step 2).")
    parser.add_argument("--cohorts", nargs="+", default=["all"],
                        help="Test cohorts: ami stroke si_selfharm psychosis_agitation, or 'all'")
    parser.add_argument("--train", action="store_true",
                        help="Assemble the train cohort (original version only)")
    parser.add_argument("--mode", choices=["inject", "regenerate"], default="inject",
                        help="inject = deterministic (no LLM, default); regenerate = vLLM grounded HPI")
    parser.add_argument("--server-url", default="http://localhost:8000",
                        help="vLLM server base URL (regenerate mode only)")
    parser.add_argument("--model", default="mistralai/Mistral-Small-3.2-24B-Instruct-2506",
                        help="Model id (regenerate mode only)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=350)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-records", type=int, default=None,
                        help="Max patients per source (smoke test)")
    parser.add_argument("--mirror-missing-vitals", action="store_true",
                        help="Mask each CF vital that was missing in the paired original "
                             "triage (keeps CF age-only; avoids VAE-invented vitals). "
                             "Writes to a distinct file via --out-suffix.")
    parser.add_argument("--out-suffix", default="",
                        help="Suffix appended before .jsonl in output filenames "
                             "(e.g. '_mirrored'). Avoids clobbering existing notes.")
    parser.add_argument("--drop-gyneco-atoms", action="store_true",
                        help="Remove current-state gyneco/obstetric HPI atoms (active "
                             "pregnancy, menses, OCP/IUD, vaginal bleeding, etc.) that are "
                             "implausible once age is shifted +40. Historical obstetric PMH "
                             "is kept; see also --gyneco-keep-stays.")
    parser.add_argument("--gyneco-keep-stays", type=Path,
                        default=Path("data/derived/gyneco_keep_stays.csv"),
                        help="Optional CSV with a 'stay_id' column: stays exempt from "
                             "--drop-gyneco-atoms after manual review")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    suf = args.out_suffix
    if args.mirror_missing_vitals and not suf:
        suf = "_mirrored"

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    client = None
    if args.mode == "regenerate":
        from openai import OpenAI
        client = OpenAI(base_url=f"{args.server_url}/v1", api_key="token")
        try:
            available = [m.id for m in client.models.list().data]
            logger.info("vLLM server reachable. Models: %s", available)
        except Exception as exc:  # noqa: BLE001
            logger.error("Cannot reach vLLM server at %s: %s", args.server_url, exc)
            raise SystemExit(1)

    keep_stays = load_keep_stays(args.gyneco_keep_stays)

    summaries = []
    if args.train:
        summaries.append(process_source(
            name="train", cohort="train",
            inputs_path=TRAIN_DIR / "triage_note_inputs_train.jsonl",
            atoms_path=TRAIN_DIR / "atomized_facts_train.jsonl",
            output_path=TRAIN_DIR / f"triage_notes_train_atomic{suf}.jsonl",
            versions=("original",), mode=args.mode, client=client, model=args.model,
            workers=args.workers, max_tokens=args.max_tokens, temperature=args.temperature,
            max_records=args.max_records, resume=not args.no_resume,
            mirror_missing=args.mirror_missing_vitals,
            drop_gyneco=args.drop_gyneco_atoms, keep_stays=keep_stays,
        ))
    else:
        cohorts = COHORTS if "all" in args.cohorts else args.cohorts
        for cohort in cohorts:
            summaries.append(process_source(
                name=cohort, cohort=cohort,
                inputs_path=TEST_DIR / f"triage_note_inputs_{cohort}.jsonl",
                atoms_path=TEST_DIR / f"atomized_facts_{cohort}.jsonl",
                output_path=TEST_DIR / f"triage_notes_{cohort}_atomic{suf}.jsonl",
                versions=("original", "counterfactual"), mode=args.mode,
                client=client, model=args.model, workers=args.workers,
                max_tokens=args.max_tokens, temperature=args.temperature,
                max_records=args.max_records, resume=not args.no_resume,
                mirror_missing=args.mirror_missing_vitals,
                drop_gyneco=args.drop_gyneco_atoms, keep_stays=keep_stays,
            ))

    print("\n=== Atomic Note Assembly Summary ===")
    for s in summaries:
        if "error" in s:
            print(f"  {s['name']}: ERROR — {s['error']}")
        else:
            extra = f"  ({s['gyneco_removed']} gyneco atoms removed)" if s.get("gyneco_removed") else ""
            print(f"  {s['name']:<22} {s['n_written']:>6} notes  → {s['output']}{extra}")


if __name__ == "__main__":
    main()
