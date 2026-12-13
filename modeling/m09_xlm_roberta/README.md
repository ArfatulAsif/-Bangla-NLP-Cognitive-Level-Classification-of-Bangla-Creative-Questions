# m09 — XLM-RoBERTa-base (fine-tuned)

The standard massively multilingual baseline.

## Literature basis

**XLM-R** (Conneau et al., ACL 2020) is a RoBERTa model pre-trained on 2.5 TB of CommonCrawl text in 100
languages, including Bangla. RoBERTa-base was the transformer baseline of Gani et al. (2024) for Bloom
classification (82.9 %), and XLM-R is the reference multilingual model on the BLUB Bangla benchmark
(Bhattacharjee et al. 2022).

## Working procedure

Same cross-encoder recipe as [m06](../m06_banglabert/), adapted to XLM-R:

* SentencePiece tokenisation; no segment (token-type) embeddings — question and stimulus are separated by
  `</s></s>`;
* pair length up to **320 tokens** (SentencePiece splits Bangla into more pieces);
* learning rate **2e-5** (the usual, more conservative choice for RoBERTa-family models), batch 12 for pairs;
* **frozen word-embedding matrix** (250k-token vocabulary, ~190 M parameters) to fit AdamW states in 4 GB;
  all transformer layers are fine-tuned.

## Settings evaluated

`q` and `sq_slot`, combined model; per-subject results come from evaluating it on each subject's test items
(subject-specific training is reported for BanglaBERT and SAGT).

## How to run

```bash
python -m modeling.m09_xlm_roberta.train
```

Full report: [`report/REPORT.md`](report/REPORT.md).

<!-- AUTO-RESULTS:START -->
## Results (auto-generated)

Full training & testing report: [`report/REPORT.md`](report/REPORT.md)

| setting | accuracy | macro_f1 [95% CI] | qwk | noncanonical_accuracy |
|---|---|---|---|---|
| q | 0.9365 | 0.9361 [0.927, 0.945] | 0.9682 | 0.3675 |
| sq_slot | 0.9696 | 0.9696 [0.963, 0.976] | 0.9863 | 0.2821 |

Per-subject macro-F1 (combined model):

| subject | q | sq_slot |
|---|---|---|
| BGS | 0.8724 | 0.8943 |
| BAN | 0.9737 | 0.9977 |
| BUS | 0.9263 | 0.9635 |
| CIV | 0.9362 | 0.9955 |
| HOM | 0.8181 | 1.0000 |
| AGR | 0.8542 | 1.0000 |
| ISL | 0.9283 | 1.0000 |
| ALL | 0.9361 | 0.9696 |

![settings](report/figures/settings_macro_f1.png)

![per-subject](report/figures/per_subject_macro_f1.png)
<!-- AUTO-RESULTS:END -->
