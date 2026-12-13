# Evaluation — cross-model comparison

```bash
python -m evaluation.compare_models                 # uses modeling/m*/report/
python -m evaluation.compare_models --report-dir report_quick   # after --quick runs
```

Reads every model's `report/summary.json`, `results_*.csv` and per-item `predictions/` and writes
[`report/MODEL_COMPARISON.md`](report/MODEL_COMPARISON.md):

* **Leaderboards** for each input setting (`slot`, `q`, `q_slot`, `sq`, `sq_slot`) with macro-F1 and 95 %
  cluster-bootstrap CIs, QWK, MCC, calibration error and training time.
* **What each input adds**: macro-F1 of every model under every setting (dumbbell plot).
* **Overall vs non-canonical accuracy**: the trade-off between following the slot template and detecting the
  items that depart from it.
* **Significance vs the best model**: exact McNemar tests on the paired test predictions (Holm-corrected) and
  paired cluster-bootstrap CIs of the macro-F1 difference.
* **Per-subject** macro-F1 heatmaps, **subject-specific vs combined** training, and **leave-one-subject-out**
  generalisation heatmaps.

All tables are also written as CSV next to the report.
