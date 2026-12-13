# Dataset — SrijonBloom: Bangla creative questions labelled with Bloom levels

Datasheet for the dataset used in this research (structure after Gebru et al., *Datasheets for Datasets*, 2021).

## Layout

```
dataset/
├── raw/dataset.xlsx            original workbook, one tab per subject (never modified)
├── processed/                  written by `python -m preprocessing.pipeline`
│   ├── subquestions.csv        long format: 1 row per sub-question (20,502 rows) — the modelling unit
│   ├── creative_questions.csv  wide format: 1 row per creative question (stimulus + ক/খ/গ/ঘ)
│   ├── splits/{train,val,test}.csv   leakage-safe 70/15/15 split (by stimulus group)
│   ├── audit/                  every dropped row, label repair, duplicate and conflict, for traceability
│   └── summary.json
├── report/DATASET_REPORT.md    exploratory analysis with figures (`python -m dataset.eda`)
└── eda.py
```

## Motivation and composition

Bangladesh's national curriculum (NCTB) assesses students with **সৃজনশীল প্রশ্ন (Srijonshil / creative
questions)**. Each creative question has an **উদ্দীপক (Uddipok, stimulus)** — a short scenario, passage, poem,
table or case — followed by four sub-questions whose target cognitive level is fixed by the template:

| slot | Bloom level (NCTB) | typical wording |
|---|---|---|
| ক (ka) | **C1 Knowledge** (জ্ঞান) | *… কী? / কে? / কাকে বলে?* |
| খ (kha) | **C2 Comprehension** (অনুধাবন) | *… বলতে কী বোঝ? / … ব্যাখ্যা করো।* |
| গ (ga) | **C3 Application** (প্রয়োগ) | *উদ্দীপকের … কোন দিকটি নির্দেশ করে? ব্যাখ্যা করো।* |
| ঘ (gha) | **C4 Higher-order skills** (উচ্চতর দক্ষতা: analysis/evaluation) | *… তুমি কি একমত? যুক্তি দাও। / মূল্যায়ন করো।* |

Every sub-question was labelled with its actual level (C1–C4) by the dataset authors. Questions were
collected from guidebooks, test papers, board examinations, textbooks and school examinations for classes
6–10 (SSC) and 11–12 (HSC).

| subject (code) | creative questions | sub-questions | classes | non-canonical % |
|---|---:|---:|---|---:|
| Bangladesh & Global Studies (BGS) | 1,022 | 4,087 | 6–9, SSC | 13.3 |
| Bangla 1st Paper (BAN) | 2,163 | 8,643 | 6–9, SSC, HSC | 0.2 |
| Business Studies (BUS) — Entrepreneurship, Business Org. & Management, Finance & Banking | 1,331 | 5,323 | SSC, HSC | 4.8 |
| Civics & Good Governance (CIV) | 366 | 1,462 | HSC | 0.8 |
| Home Science & Work-Life Education (HOM) | 69 | 276 | 7 | 0.0 |
| Agriculture Studies (AGR) | 46 | 184 | 7 | 0.0 |
| Islamic Studies (ISL) | 132 | 527 | HSC | 0.0 |
| **Total** | **5,129** | **20,502** | | **4.0** |

*Non-canonical* = sub-question whose level differs from its slot's template level (e.g. a খ item labelled C1).

**Label distribution:** C1 5,285 (25.8 %), C2 5,640 (27.5 %), C3 4,464 (21.8 %), C4 5,113 (24.9 %).
Median sub-question length 9 words, median stimulus length 49 words.

## Collection-process issues found and fixed

| issue | how it was handled | count |
|---|---|---|
| two-row bilingual header, 470 empty duplicated columns (Bangla tab) | header detection + canonical column mapping | 7 tabs |
| shifted row (cells moved one column right) | sequential re-alignment | 1 row |
| exact duplicate creative questions | removed | 16 |
| sub-question with missing text or invalid label | dropped and logged | 6 |
| creative questions with a stimulus but no usable sub-question | excluded | 3 |
| level *code* disagrees with the written level *name* (e.g. “C3 – Analyze”) | code kept (it is the annotated field), logged | 115 |
| Unicode variants (precomposed vs decomposed য়/ড়/ঢ়, zero-width chars, curly quotes, ASCII digits) | normalised (see `preprocessing/`) | 20,569 edits |
| near-duplicate stimuli reused across creative questions | grouped (cosine ≥ 0.85), kept in the same split | 164 groups / 345 CQs |
| identical question text with conflicting labels | kept, documented; caps text-only accuracy at 99.88 % | 25 texts / 63 items |

## Splits

Splitting is done at the **creative-question level** with **near-duplicate stimuli grouped**
(`StratifiedGroupKFold`, 20 folds → 14/3/3), stratified by subject × “has a non-canonical item”, seed 42. This
prevents the same scenario (or a lightly edited copy) from appearing in both training and test data.

| split | sub-questions | creative questions | C1 | C2 | C3 | C4 | non-canonical |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 14,320 | 3,583 | 25.8 % | 27.5 % | 21.7 % | 24.9 % | 4.1 % |
| val | 3,094 | 774 | 25.6 % | 27.8 % | 21.7 % | 24.9 % | 4.0 % |
| test | 3,088 | 772 | 25.7 % | 27.4 % | 22.0 % | 24.9 % | 3.8 % |

Exact per-split, per-subject counts are in `preprocessing/report/PREPROCESSING_REPORT.md`.

## Columns of `subquestions.csv`

| column | meaning |
|---|---|
| `item_id`, `qid`, `group_id` | sub-question id (`BGS-13_kha`), creative-question id, near-duplicate stimulus group |
| `subject_code`, `subject`, `sub_subject`, `class_level`, `chapter`, `topic`, `source`, `source_type`, `year` | metadata |
| `stimulus`, `question` | normalised উদ্দীপক and sub-question text |
| `slot`, `slot_bn`, `slot_idx` | ka/kha/ga/gha, ক/খ/গ/ঘ, 0–3 |
| `label`, `label_id` | gold level C1–C4 / 0–3 |
| `canonical_label`, `is_canonical`, `level_shift` | template level of the slot, whether the gold level equals it, signed difference |
| `split`, `cv_fold` | train/val/test and 20-fold group index |
| `q_*` | question features: word/char counts, interrogative, directive, question type, refers-to-stimulus, sentences |
| `s_*` | stimulus features: words, sentences, type-token ratio, numeric density, person/quote/table/multi-part flags |
| `qs_*` | question–stimulus overlap ratio, Jaccard, shared-word count |

## Known limitations

* **Template-driven labels.** 96 % of levels equal the slot template, so overall accuracy mostly measures how
  well a model learns the template; every report therefore also gives accuracy on non-canonical items.
* **Subject-specific conventions.** Non-canonical items are concentrated in BGS (13.3 %) and BUS (4.8 %): in these
  subjects many গ items are labelled C2. Small subjects (HOM, AGR, ISL) have no non-canonical items.
* **Single annotation.** One label per item; no inter-annotator agreement is available. The 115 code/name
  mismatches and 25 conflicting repeated texts give a lower bound on label noise.
* **Source mix.** Many items come from commercial guidebooks rather than official board papers
  (`source_type` column), which may differ in labelling care.

## Reproduce

```bash
python -m preprocessing.pipeline     # raw xlsx -> processed/, splits/, audit/
python -m dataset.eda                # report/DATASET_REPORT.md + figures
```
