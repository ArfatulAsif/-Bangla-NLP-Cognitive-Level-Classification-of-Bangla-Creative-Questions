"""python -m modeling.m01_rule_based_question_type.train [--quick] [--report-only]"""
import argparse

from modeling.common.experiment import SuiteConfig, add_common_args, apply_args, run_suite
from modeling.m01_rule_based_question_type.model import RuleBasedQuestionType


def main():
    a = add_common_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    cfg = apply_args(SuiteConfig(
        model_key="m01_rule_based_question_type", display_name="Rule-based question-type classifier",
        settings=["slot", "q", "q_slot"], scopes=["combined", "per_subject", "loso"],
        description="Deterministic Bloom-verb rules over the question form. `slot` = predict the NCTB template "
                    "level of the slot (structural prior baseline).",
    ), a)
    run_suite(cfg, lambda seed: RuleBasedQuestionType())


if __name__ == "__main__":
    main()
