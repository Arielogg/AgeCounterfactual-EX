# Growing Old in Latent Space

Code for "Growing Old in Latent Space: Auditing Condition-Specific Reliance on Age in
Emergency Triage with VAE-LLM Counterfactuals" (AAAI-27, AI for Social Impact track), by
Ariel Guerra-Adames, Marta Avalos, Océane Dorémus, Cédric Gil-Jardiné, Emmanuel Lagarde
and Jean-Michel Loubès.

The pipeline builds condition-specific groups of young emergency department patients from
MIMIC-IV, generates tabular counterfactuals that age each patient by 40 years, renders
both versions as triage notes, scores them with a fine-tuned triage model, and measures
how the predicted acuity changes.

No data and no model weights are distributed here. MIMIC-IV is credentialed-access; see
`data/README.md` for how to obtain it and where to unpack it.

![Overview of the auditing pipeline](assets/pipeline.jpg)

## Install

Python 3.12.

```
uv venv && uv pip install -e .
```

Extras, depending on the step:

```
uv pip install -e ".[gpu]"      # fine-tuning, inference, attributions
uv pip install -e ".[llm]"      # client for the local vLLM server (atomization, medication screen)
uv pip install -e ".[review]"   # medication review interface
```

The atomization server runs on [vLLM](https://github.com/vllm-project/vllm). Install it in
its own environment, since it pins its own versions of `torch` and `transformers`.

The reported results were produced on 4x NVIDIA A100 (80 GB) with torch 2.8.0,
transformers 4.55.4, peft 0.17.0, trl 0.21.0 and datasets 3.6.0. Analyses and figures run
on CPU with the base dependencies.

## Models

Both are public on the Hugging Face Hub and are pulled by id at run time.

| Role | Model id |
|---|---|
| Clinical fact atomization | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` |
| Triage acuity (base for LoRA) | `google/medgemma-1.5-4b-it` |

## Pipeline

Run from the repository root, in order. Outputs are written under `data/derived/`,
`reports/` and `figures/`, all of which are ignored by git.

### 0. Cohorts

```
python scripts/build_notes_pool.py
python scripts/build_cohorts.py --out-dir data/derived/test --notes-required
python scripts/build_train_cohort.py
```

Builds the notes-eligible pool, the four test groups (`ami`, `stroke`, `si_selfharm`,
`psychosis_agitation`, ages 18-40), and the training cohort (pool minus test visits, all
ages). The split is by visit; `robustness_analyses.py` repeats the main analysis on
patients with no visit in the fine-tuning data.

### 1. Tabular counterfactuals

```
python scripts/prepare_tabcf_categorical_age.py --train-cohort data/derived/train/cohort_train.csv
python -m tabcf.train_vae
python -m tabcf.train_black_box
python -m tabcf.generate_tabcf --cohort all --patient-specific-target --max-iter 500 --lr 0.01 --lambda-prox 0.5 --lambda-plaus 16.0
```

Encodes each patient with the VAE, optimizes the latent toward the older region under
validity, proximity and plausibility losses, and decodes. Gender and race are immutable
and acuity is excluded.

### 2. Clinical facts

```
python scripts/extract_clinical_facts.py --cohorts all
python scripts/extract_clinical_facts.py --train
```

Atomization needs a vLLM endpoint, started from its own environment:

```
vllm serve mistralai/Mistral-Small-3.2-24B-Instruct-2506 --port 8000
```

```
python scripts/atomize_clinical_facts.py --cohorts all --server-url http://localhost:8000
python scripts/atomize_clinical_facts.py --train --server-url http://localhost:8000
```

Each history of present illness and past medical history is decomposed into atomic facts,
keeping only what is literally stated.

### 3. Note assembly

```
python scripts/prepare_triage_note_inputs.py --cohorts all
python scripts/prepare_train_note_inputs.py
python scripts/assemble_atomic_notes.py --cohorts all --mode inject --mirror-missing-vitals --drop-gyneco-atoms --out-suffix _mirrored_nogyn
python scripts/assemble_atomic_notes.py --train --mode inject
```

- `--mirror-missing-vitals` blanks each counterfactual vital that was missing in the
  paired original. The VAE imputes missing vitals, so without this flag the counterfactual
  gains measurements that the original visit never recorded, which inflates the measured
  effect several-fold.
- `--drop-gyneco-atoms` removes current-state gynecological content from the history of
  present illness (active pregnancy, menses, contraception) in both versions of a note.
  Historical obstetric facts are kept.

### 4. Pair validation and medication screen

```
python scripts/validate_counterfactual_pairs.py --cohorts all --notes-suffix _atomic_mirrored_nogyn
python scripts/flag_cf_medications.py --cohorts all --server-url http://localhost:8000 --model <model id>
streamlit run scripts/review_cf_medications.py
```

The first command applies automated checks on note length, age shift, medication and
history overlap, and TF-IDF similarity. The second asks a language model to flag
medications that are implausible at the counterfactual age, and the third opens the
interface in which a reviewer decides each flagged pair. `predict_triage.py` then skips the
visits marked as failed.

The screen queries a locally served model through vLLM, like the atomization step.

### 5. Fine-tuning and scoring

```
python scripts/finetune_triage.py --model google/medgemma-1.5-4b-it --train-data data/derived/train/triage_notes_train_atomic.jsonl --out-dir models/triage_medgemma_atomic_3e --bits 16 --epochs 3
python scripts/predict_triage.py --model-dir models/triage_medgemma_atomic_3e --cohorts all --data-dir data/derived/test --pairs-suffix _atomic_mirrored_nogyn --out-dir data/derived/results_atomic_mirrored_nogyn --report-dir reports/results_atomic_mirrored_nogyn --bits 16
```

The model is fine-tuned on original notes from the training cohort only, and predicts
ESI 1-3. Keep `--bits 16`: 4-bit training gives zero gradients with this setup.

### 6. Explainability

```
python scripts/extract_token_attributions.py --model-dir models/triage_medgemma_atomic_3e --cohorts all
python scripts/linear_probe_bias.py --cohorts all
python scripts/ot_bias_attribution.py --cohorts all
```

Gradient x input attributions and mean-pooled hidden states, linear probes (age group,
flip status, acuity), and optimal transport between concept attribution distributions.

## Comparison runs

### Counterfactuals without mirrored vitals

```
python scripts/assemble_atomic_notes.py --cohorts all --mode inject
python scripts/validate_counterfactual_pairs.py --cohorts all --notes-suffix _atomic --max-acuity 3
python scripts/predict_triage.py --model-dir models/triage_medgemma_atomic_3e --cohorts all --pairs-suffix _atomic --out-dir data/derived/results_atomic --report-dir reports/results_atomic
```

### Ablation arms

Each arm swaps one component of the counterfactual into the original note.

```
python scripts/build_ablation_arms.py
for arm in sham5 insonly ageonly header vitalsonly hronly bponly rronly o2only temponly; do python scripts/predict_triage.py --model-dir models/triage_medgemma_atomic_3e --cohorts all --pairs-suffix _atomic_mirrored_nogyn_arm_$arm --out-dir data/derived/results_ablation_arms/$arm --report-dir reports/results_ablation_arms/$arm; done
python scripts/analyze_ablation_arms.py
```

### Older patients of the same condition groups

```
python scripts/build_cohorts.py --min-age 56 --max-age 100 --out-dir data/derived/test_old
```

Used by `make_fig_ot_transport_conditioned.py`.

## Results

Run in this order, after the comparison runs.

```
python scripts/sensitivity_missing_vitals.py --n-boot 5000
python scripts/sensitivity_mirrored.py --n-boot 5000
python scripts/sensitivity_icd_confirmed.py
python scripts/robustness_analyses.py
python scripts/table_tabular_shifts.py
```

| Result | Output |
|---|---|
| Directional acuity shift (flip rate, NMD, DTS) | `reports/sensitivity/sensitivity_mirrored.csv` |
| ICD-confirmed subset | `reports/sensitivity/sensitivity_icd_confirmed_all_scored.csv` |
| Counterfactuals without mirrored vitals | `reports/sensitivity/sensitivity_missing_vitals.csv` |
| Ablation arms and repeat scoring | `reports/robustness/ablation_arms.csv`, `repeat_scoring.csv` |
| Triage model performance | `reports/robustness/performance.csv` |
| Patients with no training visit | `reports/robustness/patient_disjoint.csv` |
| ESI level changes, transitions, ordinal tests | `reports/robustness/esi_level_shifts.csv`, `transitions.csv`, `level_conditional.csv`, `ordinal_tests.csv` |
| Vital-sign danger zones | `reports/robustness/danger_zones.csv` |
| Tabular shifts | `reports/robustness/vital_shifts.csv`, `categorical_shifts.csv` |
| Linear probes, concept attribution | `reports/results_atomic_mirrored_nogyn/phase6_linear_probe.csv`, `phase6_ot_summary.csv` |

## Reproducibility

Seeds are fixed at 42 and decoding is greedy. Bootstrap intervals use 5,000 resamples for
the main table and the run without mirrored vitals, and 2,000 elsewhere. With the same
notes, model and exclusions, the analysis scripts are deterministic. The following can
make a rebuild differ slightly from the paper:

- **Manual review.** `data/derived/cf_med_review_decisions.csv` (284 visits, 313 pairs
  excluded) and `data/derived/gyneco_keep_stays.csv` (four visits exempted from
  `--drop-gyneco-atoms`) list MIMIC-IV identifiers and are not distributed. Without the
  second file the filter applies to every visit.
- **Training set.** The notes used for fine-tuning leave out 4,894 visits that
  `build_train_cohort.py` now includes, because they belonged to earlier test groups.
- **Triage levels.** The main scored set (3,797 pairs) contains 7 visits with a documented
  ESI of 4, none of which changed prediction. The run without mirrored vitals excludes them
  with `--max-acuity 3`.
- **Inference.** Batched bfloat16 inference is not bit-exact: scoring the original notes a
  second time changed 21 of 3,797 predictions.
- **Atomization.** The few-shot example in `atomize_clinical_facts.py` is synthetic and
  differs from the one used for the paper. vLLM output can also vary with its version and
  the hardware.

## License

MIT, see `LICENSE`.
