"""Fine-tune BanglaBERT (csebuetnlp/banglabert, ELECTRA discriminator, Bhattacharjee et al. 2022).

python -m modeling.m06_banglabert.train [--settings ...] [--scopes ...] [--seeds ...] [--quick]

Hyper-parameters live in ``config.py`` so that the stimulus-effect ablation
(analysis/stimulus_effect/transformer_ablation.py) trains identical models and
re-uses these cached runs.
"""
from modeling.common.transformer_suite import transformer_main
from modeling.m06_banglabert.config import KW, MODEL_KEY, PRETRAINED

if __name__ == "__main__":
    transformer_main(
        MODEL_KEY, "BanglaBERT (fine-tuned)", PRETRAINED,
        settings=("q", "q_slot", "sq", "sq_slot"), per_subject_settings=("sq_slot",), loso_settings=("q",),
        save_checkpoint_settings=("q", "sq", "sq_slot"), patience=2, **KW,
        description="Monolingual Bangla ELECTRA encoder pre-trained on Bangla2B+ (27.5 GB). Cross-encoder input "
                    "`[CLS] slot) question [SEP] stimulus [SEP]`; first-token classification head.",
    )
