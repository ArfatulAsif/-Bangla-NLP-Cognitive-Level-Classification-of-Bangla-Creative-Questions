"""Fine-tune XLM-RoBERTa-base (Conneau et al. 2020, 100-language RoBERTa).

python -m modeling.m09_xlm_roberta.train [--quick]
"""
from modeling.common.transformer_suite import transformer_main

if __name__ == "__main__":
    transformer_main(
        "m09_xlm_roberta", "XLM-RoBERTa-base (fine-tuned)", "xlm-roberta-base",
        settings=("q", "sq_slot"), per_subject_settings=("sq_slot",), scopes=("combined", "per_subject"),
        freeze_embeddings=True, lr=2e-5, epochs=4, batch_size=32, batch_size_pair=12, max_len_pair=320,
        save_checkpoint_settings=(),
        description="Multilingual RoBERTa (250k SentencePiece vocabulary). Word embeddings frozen to fit 4 GB VRAM.",
    )
