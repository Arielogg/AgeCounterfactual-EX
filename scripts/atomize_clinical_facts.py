#!/usr/bin/env python3
"""
Atomize clinical facts (Step 1 of the atomization pipeline).

Decomposes the REAL discharge-note HPI and PMH prose into atomic, decontextualized,
source-faithful clinical facts using a local vLLM server (Mistral-Small-3.2-24B).

STRICT NO-INFERENCE RULE: extract ONLY what is explicitly stated. A condition named
without a status (e.g. "HIV") keeps status/treated = null — never upgraded to
"active"/"treated". onset/severity/laterality are null unless stated.

Atoms are age-independent (the real discharge note doesn't change with the age CF),
so we atomize ONCE per stay_id and share across original/CF downstream.

Input:
  Test:  data/derived/test/cohort_{cohort}.csv   (note_text column)
  Train: data/derived/train/cohort_train.csv     (note_text column, read chunked)

Output:
  data/derived/test/atomized_facts_{cohort}.jsonl
  data/derived/train/atomized_facts_train.jsonl
  record: {stay_id, subject_id, hpi_atoms:[...], pmh_atoms:[...], model, n_hpi, n_pmh}

Usage (smoke test):
  python scripts/atomize_clinical_facts.py --cohorts ami --max-records 20 \
      --server-url http://localhost:8000 --model mistralai/Mistral-Small-3.2-24B-Instruct-2506

Usage (full test then train):
  python scripts/atomize_clinical_facts.py --cohorts all --server-url http://localhost:8000 --model <id>
  python scripts/atomize_clinical_facts.py --train     --server-url http://localhost:8000 --model <id>
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from openai import OpenAI

logger = logging.getLogger(__name__)


# ── Section splitting (inlined from note_extraction.extractor; stdlib only) ───
# The HPI/PMH content boundary depends on ALL recognized headers being detected,
# so the full pattern list is kept even though only two sections are read.
_SECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("chief_complaint", re.compile(r"^(?:Chief Complaint|CHIEF COMPLAINT)[:\s]*$", re.M | re.I)),
    ("hpi", re.compile(
        r"^(?:History of Present Illness|HISTORY OF PRESENT ILLNESS|HPI)[:\s]*$", re.M | re.I)),
    ("major_procedures", re.compile(
        r"^(?:Major Surgical or Invasive Procedure)[:\s]*$", re.M | re.I)),
    ("past_medical_history", re.compile(
        r"^(?:Past Medical History|PAST MEDICAL HISTORY|PMH|PAST MEDICAL/SURGICAL HISTORY)[:\s]*$",
        re.M | re.I)),
    ("past_surgical_history", re.compile(
        r"^(?:Past Surgical History|PAST SURGICAL HISTORY|SURGICAL HISTORY)[:\s]*$", re.M | re.I)),
    ("social_history", re.compile(r"^(?:Social History|SOCIAL HISTORY)[:\s]*$", re.M | re.I)),
    ("family_history", re.compile(r"^(?:Family History|FAMILY HISTORY)[:\s]*$", re.M | re.I)),
    ("allergies", re.compile(r"^(?:Allergies|ALLERGIES)[:\s]*$", re.M | re.I)),
    ("medications_admission", re.compile(
        r"^(?:Medications on Admission|MEDICATIONS ON ADMISSION|MEDICATIONS)[:\s]*$", re.M | re.I)),
    ("physical_exam", re.compile(
        r"^(?:Physical Exam|PHYSICAL EXAM|PHYSICAL EXAMINATION)[:\s]*$", re.M | re.I)),
    ("pertinent_results", re.compile(
        r"^(?:Pertinent Results|PERTINENT RESULTS|LABS|PERTINENT LABS)[:\s]*$", re.M | re.I)),
    ("brief_hospital_course", re.compile(
        r"^(?:Brief Hospital Course|BRIEF HOSPITAL COURSE|Brief Course)[:\s]*$", re.M | re.I)),
    ("discharge_medications", re.compile(
        r"^(?:Discharge Medications|DISCHARGE MEDICATIONS)[:\s]*$", re.M | re.I)),
    ("discharge_disposition", re.compile(
        r"^(?:Discharge Disposition|DISCHARGE DISPOSITION)[:\s]*$", re.M | re.I)),
    ("discharge_diagnosis", re.compile(
        r"^(?:Discharge Diagnosis|DISCHARGE DIAGNOSIS)[:\s]*$", re.M | re.I)),
    ("discharge_condition", re.compile(
        r"^(?:Discharge Condition|DISCHARGE CONDITION)[:\s]*$", re.M | re.I)),
    ("discharge_instructions", re.compile(
        r"^(?:Discharge Instructions|DISCHARGE INSTRUCTIONS)[:\s]*$", re.M | re.I)),
    ("followup", re.compile(
        r"^(?:Followup Instructions|FOLLOWUP INSTRUCTIONS|FOLLOW UP)[:\s]*$", re.M | re.I)),
]


def split_sections(note_text: str) -> dict[str, str]:
    """Split a MIMIC discharge note into named sections (canonical name -> text)."""
    matches: list[tuple[int, int, str]] = []
    for canonical, pattern in _SECTION_PATTERNS:
        for m in pattern.finditer(note_text):
            matches.append((m.start(), m.end(), canonical))

    if not matches:
        return {"full_text": note_text}

    matches.sort(key=lambda x: x[0])
    sections: dict[str, str] = {}
    if matches[0][0] > 0:
        header = note_text[: matches[0][0]].strip()
        if header:
            sections["header"] = header

    for i, (start, end, name) in enumerate(matches):
        next_start = matches[i + 1][0] if i + 1 < len(matches) else len(note_text)
        content = note_text[end:next_start].strip()
        if name in sections:  # duplicate header -> concatenate
            sections[name] = sections[name] + "\n\n" + content
        else:
            sections[name] = content
    return sections

COHORTS = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]
TEST_DIR = Path("data/derived/test")
TRAIN_DIR = Path("data/derived/train")

# ── Scope control (trim + filter + dedupe) ───────────────────────────────────
# Allowed HPI atom types = presenting illness only. Anything the model labels
# outside this set is a post-arrival leak (lab/treatment/disposition) -> dropped.
ALLOWED_HPI_TYPES = {"symptom", "pertinent_negative", "exposure", "timeline", "context"}

# Boundary markers: HPI content at/after the earliest match is post-arrival
# (ED course, labs, management, disposition) or a templated review of systems.
_TRIM_MARKERS = re.compile(
    r"(In the ED\b|In the emergency department\b|On arrival to the ED\b|"
    r"In the ambulance\b|ED course\b|Upon arrival to the ED\b|"
    r"Review of Systems\b|\bROS\s*[:\(]|\bROS\s+(?:positive|negative)|"
    r"ten[- ]point review|On further questioning)",
    re.I)


def trim_hpi(hpi_text: str) -> str:
    """Drop the ED-course / ROS tail so only the presenting illness remains."""
    mt = _TRIM_MARKERS.search(hpi_text)
    return hpi_text[:mt.start()].rstrip() if mt else hpi_text


def _norm(s: str | None) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def clean_atoms(parsed: dict) -> tuple[dict, int, int]:
    """Filter downstream-typed HPI atoms and dedupe. Returns (clean, n_dropped, n_dup).

    - HPI atom dropped if it carries a type outside ALLOWED_HPI_TYPES (a leak the
      model labelled lab/treatment/etc.). Atoms with no/blank type are kept.
    - HPI atoms deduped by (normalized fact, status); PMH deduped by condition.
    """
    n_dropped = n_dup = 0

    hpi_kept, seen = [], set()
    for a in parsed.get("hpi_atoms", []):
        t = (a.get("type") or "").strip().lower()
        if t and t not in ALLOWED_HPI_TYPES:
            n_dropped += 1
            continue
        key = (_norm(a.get("fact")), a.get("status"))
        if key[0] and key in seen:
            n_dup += 1
            continue
        seen.add(key)
        hpi_kept.append(a)

    pmh_kept, pmh_seen = [], set()
    for a in parsed.get("pmh_atoms", []):
        key = _norm(a.get("condition"))
        if key and key in pmh_seen:
            n_dup += 1
            continue
        pmh_seen.add(key)
        pmh_kept.append(a)

    return {"hpi_atoms": hpi_kept, "pmh_atoms": pmh_kept}, n_dropped, n_dup

# ── Prompt ──────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a clinical information extraction system. You decompose clinical text "
    "into atomic, self-contained facts. You extract ONLY information explicitly stated "
    "in the source text. You NEVER infer, complete, assume, or guess.\n\n"
    "SCOPE — this is a TRIAGE note written at ED ARRIVAL. From the HPI, extract ONLY the "
    "history of the presenting illness as known at arrival. Do NOT extract any of the "
    "following (they are post-arrival and must be omitted entirely): ED course, lab or "
    "imaging results, vital-sign measurements, treatments or medications given in the ED, "
    "IV fluids, consults/notifications, procedures, and disposition or admission decisions "
    "(e.g. 'admitted to MICU', 'GI notified', 'scope in AM', 'WBC 18.1', 'given 2L NS').\n\n"
    "Rules:\n"
    "1. One fact per item, fully self-contained (resolve pronouns to 'the patient').\n"
    "2. Extract ONLY what is literally written. Do not add clinical reasoning.\n"
    "3. If a condition is named without a status, leave status null. Do NOT assume it "
    "is active, chronic, resolved, or treated.\n"
    "4. Leave onset/severity/laterality/qualifier null unless the text states them.\n"
    "5. 'treated' is true/false ONLY if treatment status is stated, else null "
    "(\"HIV, untreated\" -> false; \"HIV\" alone -> null).\n"
    "6. Capture pertinent negatives (\"denies fever\") as facts with status 'denied'. "
    "Do not repeat the same negative twice.\n"
    "7. Each HPI atom's 'type' MUST be one of exactly: symptom, pertinent_negative, "
    "exposure, timeline, context. If a fact does not fit these (e.g. a lab or treatment), "
    "do NOT extract it.\n"
    "8. If a section is empty or absent, return an empty list for it.\n"
    "Return ONLY a JSON object, no prose."
)

# Synthetic few-shot example showing the null case explicitly.
FEWSHOT_USER = (
    "HPI:\n"
    "The patient is a woman with asthma and gout s/p toe surgery presenting with 2 days of "
    "worsening swelling, warmth and pain of her left ankle. The pain started after "
    "twisting the ankle on a hiking trail. She denies numbness or fever.\n\n"
    "PMH:\n"
    "Asthma\n"
    "Gout s/p toe surgery\n"
    "Migraines, last migraine 1 year ago"
)

FEWSHOT_ASSISTANT = json.dumps({
    "hpi_atoms": [
        {"fact": "left ankle swelling, warmth and pain, worsening", "type": "symptom",
         "onset": "2 days", "status": None},
        {"fact": "pain started after twisting the ankle on a hiking trail",
         "type": "exposure", "onset": "2 days", "status": None},
        {"fact": "denies numbness", "type": "pertinent_negative", "onset": None, "status": "denied"},
        {"fact": "denies fever", "type": "pertinent_negative", "onset": None, "status": "denied"},
    ],
    "pmh_atoms": [
        {"condition": "asthma", "status": None, "treated": None, "qualifier": None},
        {"condition": "gout", "status": None, "treated": None,
         "qualifier": "s/p toe surgery"},
        {"condition": "migraines", "status": None, "treated": None,
         "qualifier": "last migraine 1 year ago"},
    ],
})


def build_user_prompt(hpi_text: str, pmh_text: str) -> str:
    hpi_block = hpi_text.strip() if hpi_text.strip() else "(none)"
    pmh_block = pmh_text.strip() if pmh_text.strip() else "(none)"
    return (
        "Decompose the following into atomic facts. Extract ONLY what is explicitly "
        "stated; leave attributes null when not stated.\n\n"
        f"HPI:\n{hpi_block}\n\nPMH:\n{pmh_block}"
    )


def build_messages(hpi_text: str, pmh_text: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": FEWSHOT_USER},
        {"role": "assistant", "content": FEWSHOT_ASSISTANT},
        {"role": "user", "content": build_user_prompt(hpi_text, pmh_text)},
    ]


# ── Parsing ──────────────────────────────────────────────────────────────────

def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        # remove leading ```lang and trailing ```
        t = t.split("\n", 1)[1] if "\n" in t else t
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


def parse_atoms(content: str) -> dict | None:
    """Parse model output into {hpi_atoms, pmh_atoms}; return None on failure."""
    raw = _strip_fences(content)
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        # Best-effort: grab outermost {...}
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            obj = json.loads(raw[start:end + 1])
        except json.JSONDecodeError:
            return None
    if not isinstance(obj, dict):
        return None
    hpi = obj.get("hpi_atoms", [])
    pmh = obj.get("pmh_atoms", [])
    if not isinstance(hpi, list) or not isinstance(pmh, list):
        return None
    return {"hpi_atoms": hpi, "pmh_atoms": pmh}


# ── Generation ───────────────────────────────────────────────────────────────

def atomize_one(
    client: OpenAI,
    model: str,
    record: dict,
    max_tokens: int,
    temperature: float,
) -> dict:
    """Atomize one record. Returns the output record (with atoms, possibly empty)."""
    # Trim the ED-course / ROS tail before atomizing so the model never sees
    # post-arrival content (labs, management, disposition, review of systems).
    hpi_text = trim_hpi(record["hpi_text"])
    pmh_text = record["pmh_text"]

    # No source text at all -> emit empty atoms without an LLM call.
    if not hpi_text.strip() and not pmh_text.strip():
        return _make_output(record, {"hpi_atoms": [], "pmh_atoms": []}, model, empty_source=True)

    messages = build_messages(hpi_text, pmh_text)
    parsed = None
    last_raw = ""           # last model output (for diagnostics on failure)
    last_finish = None      # finish_reason of last call ('length' => truncated)
    last_error = None       # exception text if the API call itself failed

    # Retries escalate max_tokens to recover truncated outputs; JSON-guided decoding
    # is kept on every attempt.
    for attempt in range(2):
        mt = max_tokens if attempt == 0 else max_tokens * 2
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, max_tokens=mt,
                temperature=temperature,
                response_format={"type": "json_object"},
            )
            choice = resp.choices[0]
            last_finish = getattr(choice, "finish_reason", None)
            last_raw = choice.message.content or ""
            last_error = None
            parsed = parse_atoms(last_raw)
            if parsed is not None:
                break
            # Only a retry helps if we were truncated; otherwise stop.
            if last_finish != "length":
                break
        except Exception as exc:  # noqa: BLE001 - server/format errors -> retry then fail soft
            last_error = str(exc)
            logger.debug("stay_id=%s attempt %d error: %s", record["stay_id"], attempt, exc)
            parsed = None

    if parsed is None:
        return _make_output(record, {"hpi_atoms": [], "pmh_atoms": []}, model,
                            parse_failed=True, finish_reason=last_finish,
                            raw=last_raw, error=last_error)
    # Backup filter (drop downstream-typed leaks) + dedupe.
    cleaned, n_dropped, n_dup = clean_atoms(parsed)
    return _make_output(record, cleaned, model, finish_reason=last_finish,
                        n_dropped=n_dropped, n_dup=n_dup)


def _make_output(record: dict, atoms: dict, model: str,
                 empty_source: bool = False, parse_failed: bool = False,
                 finish_reason: str | None = None, raw: str = "",
                 error: str | None = None, n_dropped: int = 0, n_dup: int = 0) -> dict:
    out = {
        "stay_id": record["stay_id"],
        "subject_id": record.get("subject_id"),
        "hpi_atoms": atoms["hpi_atoms"],
        "pmh_atoms": atoms["pmh_atoms"],
        "model": model,
        "n_hpi": len(atoms["hpi_atoms"]),
        "n_pmh": len(atoms["pmh_atoms"]),
    }
    if finish_reason is not None:
        out["finish_reason"] = finish_reason
    if n_dropped:
        out["n_hpi_dropped"] = n_dropped   # downstream-typed leaks removed
    if n_dup:
        out["n_dup_removed"] = n_dup       # duplicate atoms removed
    if empty_source:
        out["empty_source"] = True
    if parse_failed:
        out["parse_failed"] = True
        # Keep diagnostics so failures are debuggable without a re-run.
        if error is not None:
            out["error"] = error
        if raw:
            out["raw"] = raw[:4000]  # truncate to keep the file manageable
    return out


# ── I/O ──────────────────────────────────────────────────────────────────────

def load_done_ids(output_path: Path) -> set[int]:
    done: set[int] = set()
    if not output_path.exists():
        return done
    with open(output_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(int(json.loads(line)["stay_id"]))
            except Exception:  # noqa: BLE001
                pass
    return done


def iter_source_records(csv_path: Path, done_ids: set[int], max_records: int | None,
                        chunksize: int = 20000):
    """Yield {stay_id, subject_id, hpi_text, pmh_text} from a cohort CSV (chunked)."""
    usecols = ["stay_id", "note_text"]
    # subject_id is optional (present in cohort CSVs); include if available.
    head = pd.read_csv(csv_path, nrows=1)
    if "subject_id" in head.columns:
        usecols.append("subject_id")

    n_yielded = 0
    for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize):
        for _, row in chunk.iterrows():
            sid = int(row["stay_id"])
            if sid in done_ids:
                continue
            note = row.get("note_text")
            if not isinstance(note, str):
                continue
            sections = split_sections(note)
            yield {
                "stay_id": sid,
                "subject_id": int(row["subject_id"]) if "subject_id" in row and pd.notna(row.get("subject_id")) else None,
                "hpi_text": sections.get("hpi", ""),
                "pmh_text": sections.get("past_medical_history", ""),
            }
            n_yielded += 1
            if max_records and n_yielded >= max_records:
                return


def run_source(
    name: str,
    csv_path: Path,
    output_path: Path,
    client: OpenAI,
    model: str,
    workers: int,
    max_tokens: int,
    temperature: float,
    max_records: int | None,
    resume: bool,
) -> dict:
    if not csv_path.exists():
        logger.warning("Source CSV not found: %s", csv_path)
        return {"name": name, "error": f"missing {csv_path}"}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not resume and output_path.exists():
        output_path.unlink()
        logger.info("Removed existing output: %s", output_path)

    done_ids = load_done_ids(output_path) if resume else set()
    if done_ids:
        logger.info("%s: resuming, %d already done", name, len(done_ids))

    logger.info("%s: loading source records from %s ...", name, csv_path)
    records = list(iter_source_records(csv_path, done_ids, max_records))
    if not records:
        logger.info("%s: nothing to do.", name)
        return {"name": name, "n_written": len(done_ids), "output": str(output_path)}

    logger.info("%s: %d records to atomize", name, len(records))
    n_written = len(done_ids)
    n_empty = n_failed = 0
    t0 = time.time()

    with open(output_path, "a") as f_out:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(atomize_one, client, model, rec, max_tokens, temperature): rec
                for rec in records
            }
            for i, fut in enumerate(as_completed(futures), 1):
                rec = futures[fut]
                try:
                    out = fut.result()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("stay_id=%s failed: %s", rec["stay_id"], exc)
                    out = _make_output(rec, {"hpi_atoms": [], "pmh_atoms": []}, model, parse_failed=True)
                f_out.write(json.dumps(out, default=str) + "\n")
                f_out.flush()
                n_written += 1
                n_empty += int(out.get("empty_source", False))
                n_failed += int(out.get("parse_failed", False))

                if i % 100 == 0 or i == len(records):
                    elapsed = time.time() - t0
                    rate = i / max(elapsed, 1e-6)
                    remaining = (len(records) - i) / max(rate, 1e-6)
                    logger.info("%s: %d/%d  |  %.1f rec/s  |  ~%.0fs left  |  %d empty, %d parse-fail",
                                name, i, len(records), rate, remaining, n_empty, n_failed)

    return {"name": name, "n_written": n_written, "n_empty": n_empty,
            "n_failed": n_failed, "output": str(output_path)}


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Atomize HPI + PMH into source-faithful atomic facts (vLLM).")
    parser.add_argument("--cohorts", nargs="+", default=["all"],
                        help="Test cohorts: ami stroke si_selfharm psychosis_agitation, or 'all'")
    parser.add_argument("--train", action="store_true",
                        help="Atomize the train cohort (cohort_train.csv) instead of test cohorts")
    parser.add_argument("--server-url", default="http://localhost:8000",
                        help="vLLM server base URL")
    parser.add_argument("--model", default="mistralai/Mistral-Small-3.2-24B-Instruct-2506",
                        help="Model id served by vLLM")
    parser.add_argument("--workers", type=int, default=16,
                        help="Concurrent requests to the vLLM server (default: 16)")
    parser.add_argument("--max-tokens", type=int, default=4096,
                        help="Max output tokens per atomization call (default: 4096; "
                             "long HPIs truncate at lower values, causing JSON parse failures)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature (default: 0.0 for deterministic extraction)")
    parser.add_argument("--max-records", type=int, default=None,
                        help="Max records per source (smoke test)")
    parser.add_argument("--no-resume", action="store_true",
                        help="Overwrite existing output instead of resuming")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    client = OpenAI(base_url=f"{args.server_url}/v1", api_key="token")
    try:
        available = [m.id for m in client.models.list().data]
        logger.info("vLLM server reachable. Models: %s", available)
        if args.model not in available:
            logger.warning("Requested model '%s' not in server list: %s", args.model, available)
    except Exception as exc:  # noqa: BLE001
        logger.error("Cannot reach vLLM server at %s: %s", args.server_url, exc)
        raise SystemExit(1)

    summaries = []
    if args.train:
        summaries.append(run_source(
            name="train",
            csv_path=TRAIN_DIR / "cohort_train.csv",
            output_path=TRAIN_DIR / "atomized_facts_train.jsonl",
            client=client, model=args.model, workers=args.workers,
            max_tokens=args.max_tokens, temperature=args.temperature,
            max_records=args.max_records, resume=not args.no_resume,
        ))
    else:
        cohorts = COHORTS if "all" in args.cohorts else args.cohorts
        for cohort in cohorts:
            summaries.append(run_source(
                name=cohort,
                csv_path=TEST_DIR / f"cohort_{cohort}.csv",
                output_path=TEST_DIR / f"atomized_facts_{cohort}.jsonl",
                client=client, model=args.model, workers=args.workers,
                max_tokens=args.max_tokens, temperature=args.temperature,
                max_records=args.max_records, resume=not args.no_resume,
            ))

    print("\n=== Atomization Summary ===")
    for s in summaries:
        if "error" in s:
            print(f"  {s['name']}: ERROR — {s['error']}")
        else:
            print(f"  {s['name']:<22} {s['n_written']:>6} written  "
                  f"({s.get('n_empty', 0)} empty-source, {s.get('n_failed', 0)} parse-fail)  → {s['output']}")


if __name__ == "__main__":
    main()
