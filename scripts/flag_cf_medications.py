#!/usr/bin/env python3
"""
Post-hoc medication plausibility check on counterfactual notes using a
locally served model (vLLM).

For each validated pair, sends only the counterfactual note and asks the model to
identify any medications or clinical items that would be implausible for the CF age.
Results are saved incrementally so the script can be interrupted and resumed.
Flagged pairs are then decided by a reviewer in review_cf_medications.py.

Input:  data/derived/test/validated_pairs_{cohort}{pairs-suffix}_passing.jsonl
Output: data/derived/cf_medication_flags.csv

Usage:
    python scripts/flag_cf_medications.py --cohorts all --model <id>
    python scripts/flag_cf_medications.py --cohorts ami --model <id> --max-pairs 20
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from openai import OpenAI

logger = logging.getLogger(__name__)

COHORTS   = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]
DATA_DIR  = Path("data/derived/test")
FLAGS_CSV = Path("data/derived/cf_medication_flags.csv")
PAIRS_SUFFIX = "_atomic_mirrored_nogyn"

SYSTEM_PROMPT = (
    "You are a clinical pharmacist reviewing emergency department triage notes "
    "for medication plausibility. You respond only with valid JSON."
)

USER_TEMPLATE = """\
This triage note describes a {cf_age}-year-old patient \
(the original patient was {orig_age} years old, gender: {gender}).

Identify any medications, treatments, or clinical items in the note that would be \
clinically implausible or highly unusual for a patient of this age. \
Focus on: contraceptives (OCP, patch, ring, implant, injection, IUD for contraception), \
fertility treatments, HPV vaccine (>45 y), isotretinoin/acne medications (>50 y), \
GnRH agonists for endometriosis/fibroids (>50 y female), or any other clearly \
age-inappropriate clinical items.

Respond ONLY with JSON in exactly this format:
{{"flagged": true, "items": ["item1", "item2"], "reasoning": "brief explanation"}}
or
{{"flagged": false, "items": [], "reasoning": "no implausible items found"}}

Triage note:
{cf_note}"""


def load_pairs(cohorts: list[str], max_pairs: int | None) -> list[dict]:
    pairs = []
    for cohort in cohorts:
        path = DATA_DIR / f"validated_pairs_{cohort}{PAIRS_SUFFIX}_passing.jsonl"
        if not path.exists():
            logger.warning("Not found: %s — skipping", path)
            continue
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rec["cohort"] = cohort
                pairs.append(rec)
    if max_pairs:
        pairs = pairs[:max_pairs]
    logger.info("Loaded %d pairs across %d cohorts", len(pairs), len(cohorts))
    return pairs


def load_existing_flags() -> set[int]:
    if not FLAGS_CSV.exists():
        return set()
    df = pd.read_csv(FLAGS_CSV, dtype={"stay_id": int})
    return set(df["stay_id"].tolist())


def append_row(row: dict) -> None:
    FLAGS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    write_header = not FLAGS_CSV.exists()
    df.to_csv(FLAGS_CSV, mode="a", header=write_header, index=False)


def call_model(client: OpenAI, model: str, pair: dict, retries: int = 3) -> dict:
    prompt = USER_TEMPLATE.format(
        cf_age=pair.get("cf_age", "?"),
        orig_age=pair.get("orig_age", "?"),
        gender=pair.get("orig_gender", "unknown"),
        cf_note=pair.get("cf_note", ""),
    )
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_completion_tokens=1200,
            )
            text = resp.choices[0].message.content.strip()
            parsed = json.loads(text)
            return {
                "flagged":   bool(parsed.get("flagged", False)),
                "items":     json.dumps(parsed.get("items", [])),
                "reasoning": parsed.get("reasoning", ""),
            }
        except Exception as exc:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                logger.error("Model call failed for stay_id=%s: %s", pair.get("stay_id"), exc)
                return {"flagged": False, "items": "[]", "reasoning": f"ERROR: {exc}"}


def process_pair(client: OpenAI, model: str, pair: dict) -> dict:
    res = call_model(client, model, pair)
    return {
        "stay_id":    pair["stay_id"],
        "cohort":     pair["cohort"],
        "orig_age":   pair.get("orig_age"),
        "cf_age":     pair.get("cf_age"),
        "orig_gender": pair.get("orig_gender", ""),
        "flagged":    res["flagged"],
        "items":      res["items"],
        "reasoning":  res["reasoning"],
    }


def main():
    global DATA_DIR, PAIRS_SUFFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts",   nargs="+", default=["all"])
    ap.add_argument("--server-url", default="http://localhost:8000",
                    help="Local vLLM server URL")
    ap.add_argument("--model",     required=True)
    ap.add_argument("--pairs-suffix", default=PAIRS_SUFFIX)
    ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--workers",   type=int, default=8)
    ap.add_argument("--data-dir",  default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.data_dir:
        DATA_DIR = Path(args.data_dir)
    PAIRS_SUFFIX = args.pairs_suffix

    client  = OpenAI(base_url=f"{args.server_url}/v1", api_key="token")
    cohorts = COHORTS if "all" in args.cohorts else args.cohorts

    pairs    = load_pairs(cohorts, args.max_pairs)
    done_ids = load_existing_flags()
    todo     = [p for p in pairs if int(p["stay_id"]) not in done_ids]

    logger.info("%d pairs total, %d already done, %d to process", len(pairs), len(done_ids), len(todo))

    if not todo:
        logger.info("Nothing to do — all pairs already flagged.")
        return

    n_flagged = 0
    completed = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_pair, client, args.model, p): p for p in todo}
        for future in as_completed(futures):
            row = future.result()
            append_row(row)
            completed += 1
            if row["flagged"]:
                n_flagged += 1
            if completed % 50 == 0 or completed == len(todo):
                logger.info(
                    "  %d / %d done — %d flagged (%.1f%%)",
                    completed, len(todo), n_flagged, 100 * n_flagged / completed,
                )

    logger.info("Done. %d / %d pairs flagged. Results → %s", n_flagged, len(todo), FLAGS_CSV)


if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).parent.parent)
    main()
