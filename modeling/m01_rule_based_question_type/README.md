

<!-- AUTO-RESULTS:START -->
## Results (auto-generated)

Full training & testing report: [`report/REPORT.md`](report/REPORT.md)

| setting | accuracy | macro_f1 [95% CI] | qwk | noncanonical_accuracy |
|---|---|---|---|---|
| slot | 0.9621 | 0.9621 [0.955, 0.969] | 0.9834 | 0.0000 |
| q | 0.8650 | 0.8601 [0.848, 0.873] | 0.9255 | 0.3419 |
| q_slot | 0.9155 | 0.9139 [0.904, 0.923] | 0.9651 | 0.3846 |

Per-subject macro-F1 (combined model):

| subject | slot | q | q_slot |
|---|---|---|---|
| BGS | 0.8626 | 0.7987 | 0.8209 |
| BAN | 0.9977 | 0.8811 | 0.9601 |
| BUS | 0.9597 | 0.8762 | 0.8996 |
| CIV | 0.9955 | 0.8947 | 0.9408 |
| HOM | 1.0000 | 0.6929 | 0.7179 |
| AGR | 1.0000 | 0.7260 | 0.7611 |
| ISL | 1.0000 | 0.8201 | 0.8433 |
| ALL | 0.9621 | 0.8601 | 0.9139 |

![settings](report/figures/settings_macro_f1.png)

![per-subject](report/figures/per_subject_macro_f1.png)
<!-- AUTO-RESULTS:END -->
