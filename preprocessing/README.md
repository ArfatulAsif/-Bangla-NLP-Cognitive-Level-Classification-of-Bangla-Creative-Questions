# Preprocessing — Bangla NLP text pipeline

Turns the raw multi-tab workbook into clean, normalised, de-duplicated, feature-annotated and leakage-safe
splits. One command:

```bash
python -m preprocessing.pipeline [--threshold 0.85] [--seed 42] [--no-unk]
```

Output: `dataset/processed/` and the report [`report/PREPROCESSING_REPORT.md`](report/PREPROCESSING_REPORT.md)
(record accounting, label audit, normalisation statistics, tokenizer `[UNK]` audit, split tables, figures).

## Stages

| # | module | what it does | why it matters for Bangla |
|---|---|---|---|
| 1 | `excel_loader.py` | reads every subject tab; detects the two-row bilingual header; maps columns to canonical keys (`stimulus`, `q_ka`, `label_ka`, …); drops empty duplicate columns; repairs rows whose cells were shifted one column; ignores stray label cells | the tabs were assembled by different people and are not uniform |
| 2 | `cleaning.py` | strips slot markers (`ক.`, `(খ)`, `ক)`), trailing score marks, restores the leading apostrophe Excel swallows, removes HTML/URLs; normalises class, year, source type and sub-subject | slot markers would leak the label |
| 3 | `text_normalizer.py` | `BanglaNormalizer`: **NFC** → remove zero-width / BOM / soft-hyphen → strip markup → unify quotes, dashes, ellipsis and the dari (।) → unify digits to Bangla (০–৯) → collapse whitespace; counts every edit | see below |
| 4 | `tokenizer.py` | regex word tokenizer for the Bangla block (+ Latin and digits), sentence splitter on `। ? !`, **cue-preserving** stop-word list, light suffix stemmer (-এর, -কে, -তে, -গুলো, -টি, -রা …) | Bloom cues are function words in Bangla (কী, কেন, কোন) and must not be removed as stop-words |
| 5 | `label_normalizer.py` | parses `C1`, `c2`, `C3 – প্রয়োগ`, `C4 (Analyze)` …; the **code** is authoritative; every cell is classified `ok / ok_with_name / code_name_mismatch / missing / not_a_label / out_of_scheme` | the label cells mix codes and free-text names |
| 6 | `dedup.py` | removes exact duplicates; groups near-duplicate stimuli with character 3–5-gram TF-IDF cosine ≥ 0.85 (nearest neighbours + union-find); finds identical question texts with conflicting labels and computes the resulting accuracy ceiling | the same scenario is often reused with small edits |
| 7 | `question_cues.py`, `features.py` | extracts the interrogative (কী, কে, কোন, কত, কখন, কোথায়, কেন, কীভাবে, বলতে কী বোঝ, কাকে বলে), the directive verb (উল্লেখ, ব্যাখ্যা, বর্ণনা, নির্ণয়, বিশ্লেষণ, মূল্যায়ন, একমত, যুক্তি দাও …), the question type and explicit stimulus reference (উদ্দীপক, উল্লিখিত, বর্ণিত …); stimulus structure and question–stimulus overlap features | inputs for the rule baseline, the classical models and the stimulus-effect study |
| 8 | `splitter.py` | `StratifiedGroupKFold` (20 folds → 14/3/3) by stimulus group, stratified by subject × has-non-canonical | no scenario appears in both train and test |
| — | `pipeline.py` | orchestrates 1–8, writes CSVs, audit files and the report | |

## Why Unicode normalisation is essential

Bangla text in the wild mixes **precomposed** and **decomposed** forms of the nukta letters য় (U+09DF vs
U+09AF U+09BC), ড় and ঢ়. These three precomposed code points are Unicode *composition exclusions*, so NFC
always produces the decomposed form; pre-trained tokenizers saw mostly that form. The workbook mixes both, plus
zero-width joiners and curly quotes. Without normalisation **50.8 % of questions and 77.7 % of stimuli
contained `[UNK]` tokens for BanglaBERT**; after it, **0.00 %**. The lexicons (stop-words, suffixes, cue
regexes) are NFC-normalised too, so they match the normalised text.

The `bangla-bert-base` tokenizer still produces `[UNK]` for ~6 % of questions because its vocabulary strips
the vowel sign ৌ; this is a property of that released model and is reported, not hidden.

## Tests

```bash
python -m pytest tests -q
```

`tests/test_preprocessing.py` covers normalisation (idempotence, nukta unification, invisible characters,
digits, punctuation), label parsing, slot-marker stripping, cue extraction, the tokenizer, and processed-data
invariants (valid labels, unique ids, canonical flag, normalised text, **no stimulus group or creative question
shared between splits**).
