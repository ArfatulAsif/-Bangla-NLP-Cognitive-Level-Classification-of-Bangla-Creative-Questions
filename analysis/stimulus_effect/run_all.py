"""Run the whole stimulus-effect study and build the integrated report.

    python -m analysis.stimulus_effect.run_all              # everything
    python -m analysis.stimulus_effect.run_all --cpu-only   # skip GPU analyses
    python -m analysis.stimulus_effect.run_all --report-only

GPU analyses (transformer ablation, counterfactuals, attribution) reuse cached
BanglaBERT predictions / checkpoints in ``$BLOOM_ARTIFACTS_DIR`` when present,
so re-running after ``modeling/m06_banglabert/train.py`` costs only the extra
ablation settings.
"""
from __future__ import annotations

import argparse
import time

from utils.io import get_logger

log = get_logger("stimulus.run_all")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-only", action="store_true", help="skip the GPU-based analyses")
    ap.add_argument("--report-only", action="store_true", help="only rebuild STIMULUS_EFFECT_REPORT.md")
    ap.add_argument("--ig-n", type=int, default=400, help="items for Integrated Gradients")
    args = ap.parse_args(argv)

    steps = []
    if not args.report_only:
        from analysis.stimulus_effect import (information_decomposition, question_form_analysis,
                                              stimulus_properties)
        steps += [("question-form information", question_form_analysis.run),
                  ("V-information Shapley decomposition", information_decomposition.run),
                  ("stimulus properties + matched pairs", stimulus_properties.run)]
        if not args.cpu_only:
            from analysis.stimulus_effect import attribution, counterfactual_stimulus, transformer_ablation
            steps += [("BanglaBERT input ablation", transformer_ablation.run),
                      ("counterfactual stimulus interventions", counterfactual_stimulus.run),
                      ("Integrated Gradients attribution", lambda: attribution.run(args.ig_n))]
    from analysis.stimulus_effect import report
    steps.append(("integrated report", report.build))

    for name, fn in steps:
        t0 = time.time()
        log.info(f"=== {name}")
        fn()
        log.info(f"    done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
