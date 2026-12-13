"""BanglaBERT + BiLSTM-attention hybrid (LSTM+BERT of Banujan et al. 2023, on a Bangla encoder).

python -m modeling.m10_banglabert_bilstm_hybrid.train [--quick]
"""
from modeling.common.transformer_suite import transformer_main

if __name__ == "__main__":
    transformer_main(
        "m10_banglabert_bilstm_hybrid", "BanglaBERT + BiLSTM-attention hybrid", "csebuetnlp/banglabert",
        settings=("q", "sq_slot"), per_subject_settings=("sq_slot",), scopes=("combined", "per_subject"),
        head="bilstm", head_lr=5e-4, lr=3e-5, epochs=4, batch_size=32, batch_size_pair=16, max_len_pair=256,
        save_checkpoint_settings=(),
        description="All BanglaBERT token states feed a BiLSTM whose outputs are pooled by additive attention and "
                    "concatenated with the [CLS] state before the classifier.",
    )
