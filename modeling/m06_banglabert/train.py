"""Fine-tune BanglaBERT (csebuetnlp/banglabert, ELECTRA discriminator, Bhattacharjee et al. 2022).

python -m modeling.m06_banglabert.train [--settings ...] [--scopes ...] [--seeds ...] [--quick]
"""
from modeling.common.transformer_suite import transformer_main

if __name__ == "__main__":
    transformer_main(
        "m06_banglabert", "BanglaBERT (fine-tuned)", "csebuetnlp/banglabert",
        settings=("q", "q_slot", "sq", "sq_slot"), per_subject_settings=("sq_slot",), loso_settings=("q",),
        lr=3e-5, epochs=4, batch_size=32, batch_size_pair=16, max_len_pair=256,
        save_checkpoint_settings=("q", "sq", "sq_slot"),
        description="Monolingual Bangla ELECTRA encoder pre-trained on Bangla2B+ (27.5 GB). Cross-encoder input "
                    "`[CLS] slot) question [SEP] stimulus [SEP]`; first-token classification head.",
    )
