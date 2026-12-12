# Data placement

No data is distributed with this code. MIMIC-IV is credentialed-access: obtain it
yourself from PhysioNet under its data use agreement, then unpack it here.

Download the three modules and unpack them into this directory, keeping PhysioNet's
own directory names. The code resolves these paths relative to the repository root,
so no configuration is needed if the layout matches:

```
data/
  mimic-iv-2.2/hosp/                                       # MIMIC-IV v2.2 (Hosp)
    patients.csv.gz  admissions.csv.gz
    diagnoses_icd.csv.gz
  mimic-iv-ed-2.2/ed/                                      # MIMIC-IV-ED v2.2
    edstays.csv.gz  triage.csv.gz  diagnosis.csv.gz
  mimic-iv-note-deidentified-free-text-clinical-notes-2.2/note/   # MIMIC-IV-Note v2.2
    discharge.csv.gz
```

Sources (each requires a credentialed PhysioNet account):

- MIMIC-IV v2.2 <https://physionet.org/content/mimiciv/2.2/>
- MIMIC-IV-ED v2.2 <https://physionet.org/content/mimic-iv-ed/2.2/>
- MIMIC-IV-Note v2.2 <https://physionet.org/content/mimic-iv-note/2.2/>

Everything the pipeline produces is written to `data/derived/` and is a derivative of
MIMIC-IV. It inherits the same access restrictions and must not be redistributed.
`.gitignore` excludes all of `data/` except this file.
