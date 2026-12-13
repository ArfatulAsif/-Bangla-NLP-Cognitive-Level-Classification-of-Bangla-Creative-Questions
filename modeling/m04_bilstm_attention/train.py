"""python -m modeling.m04_bilstm_attention.train [--quick] [--report-only]"""
import argparse

from modeling.common.experiment import SuiteConfig, add_common_args, apply_args, run_suite
from modeling.m04_bilstm_attention.model import BiLSTMAttentionClassifier


def main():
    a = add_common_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    cfg = apply_args(SuiteConfig(model_key="m04_bilstm_attention", display_name="Concatenated BiLSTM + Attention",
                                 scopes=["combined", "per_subject", "loso"], per_subject_settings=["q", "sq_slot"],
                                 loso_settings=["q"], min_subject_train_items=300), a)
    run_suite(cfg, lambda seed: BiLSTMAttentionClassifier(seed=seed))


if __name__ == "__main__":
    main()
