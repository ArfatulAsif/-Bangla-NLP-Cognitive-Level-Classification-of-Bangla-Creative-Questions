"""Fine-tune MuRIL (google/muril-base-cased, multilingual BERT for 17 Indian languages incl. Bangla).

python -m modeling.m08_muril.train [--quick]
"""
from modeling.common.transformer_suite import transformer_main

if __name__ == "__main__":
    transformer_main(
        "m08_muril", "MuRIL-base (fine-tuned)", "google/muril-base-cased",
        settings=("q", "sq_slot"), per_subject_settings=("sq_slot",), scopes=("combined", "per_subject"),
        freeze_embeddings=True, lr=3e-5, epochs=4, batch_size=32, batch_size_pair=16, max_len_pair=256,
        save_checkpoint_settings=(),
        description="Indic multilingual BERT-base (197k-token vocabulary). The word-embedding matrix is frozen so "
                    "AdamW states fit in 4 GB VRAM; all transformer layers are fine-tuned.",
    )
