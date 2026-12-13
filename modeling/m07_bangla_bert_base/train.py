"""Fine-tune bangla-bert-base (sagorsarker/bangla-bert-base, BERT-base MLM; Ghosh & Senapati 2021 baseline).

python -m modeling.m07_bangla_bert_base.train [--quick]
"""
from modeling.common.transformer_suite import transformer_main

if __name__ == "__main__":
    transformer_main(
        "m07_bangla_bert_base", "Bangla-BERT-base (fine-tuned)", "sagorsarker/bangla-bert-base",
        settings=("q", "sq_slot"), per_subject_settings=("sq_slot",), scopes=("combined", "per_subject"),
        lr=3e-5, epochs=4, batch_size=32, batch_size_pair=16, max_len_pair=320, save_checkpoint_settings=(),
        description="BERT-base masked-LM pre-trained on Bangla OSCAR + Wikipedia.",
    )
