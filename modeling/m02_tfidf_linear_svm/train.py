"""python -m modeling.m02_tfidf_linear_svm.train [--quick] [--report-only]"""
import argparse

from modeling.common.experiment import SuiteConfig, add_common_args, apply_args, run_suite
from modeling.m02_tfidf_linear_svm.model import TfidfLinearSVM


def main():
    a = add_common_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    cfg = apply_args(SuiteConfig(model_key="m02_tfidf_linear_svm", display_name="TF-IDF + Linear SVM",
                                 scopes=["combined", "per_subject", "loso"]), a)
    run_suite(cfg, lambda seed: TfidfLinearSVM(seed=seed))


if __name__ == "__main__":
    main()
