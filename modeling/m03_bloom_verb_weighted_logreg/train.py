"""python -m modeling.m03_bloom_verb_weighted_logreg.train [--quick] [--report-only]"""
import argparse

from modeling.common.experiment import SuiteConfig, add_common_args, apply_args, run_suite
from modeling.m03_bloom_verb_weighted_logreg.model import BloomVerbWeightedLogReg


def main():
    a = add_common_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    cfg = apply_args(SuiteConfig(model_key="m03_bloom_verb_weighted_logreg",
                                 display_name="Bloom-verb-weighted TF-IDF + Logistic Regression",
                                 scopes=["combined", "per_subject", "loso"]), a)
    run_suite(cfg, lambda seed: BloomVerbWeightedLogReg(seed=seed))


if __name__ == "__main__":
    main()
