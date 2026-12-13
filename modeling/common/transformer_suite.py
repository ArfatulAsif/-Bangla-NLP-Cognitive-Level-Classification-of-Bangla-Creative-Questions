"""Thin helper so each transformer model folder only declares its configuration."""
from __future__ import annotations

import argparse

from modeling.common.experiment import SuiteConfig, add_common_args, apply_args, run_suite
from modeling.common.hf_models import HFClassifier
from modeling.common.torch_base import TrainConfig


def transformer_main(model_key: str, display_name: str, model_name: str, *, settings=("q", "q_slot", "sq", "sq_slot"),
                     per_subject_settings=("sq_slot",), loso_settings=("q",), scopes=("combined", "per_subject", "loso"),
                     head: str = "cls", freeze_embeddings: bool = False, max_len_pair: int = 256,
                     max_len_single: int = 96, batch_size: int = 32, batch_size_pair: int = 16, lr: float = 3e-5,
                     epochs: int = 4, patience: int = 2, head_lr: float | None = None, ordinal_lambda: float = 0.0,
                     save_checkpoint_settings=("sq_slot",), min_subject_train_items: int = 1000, description: str = ""):
    ap = add_common_args(argparse.ArgumentParser(description=f"Fine-tune {model_name}"))
    ap.add_argument("--epochs", type=int, default=epochs)
    ap.add_argument("--lr", type=float, default=lr)
    a = ap.parse_args()
    cfg = apply_args(SuiteConfig(
        model_key=model_key, display_name=display_name, settings=list(settings), scopes=list(scopes),
        per_subject_settings=list(per_subject_settings), loso_settings=list(loso_settings),
        min_subject_train_items=min_subject_train_items, save_checkpoint_settings=list(save_checkpoint_settings),
        description=description), a)
    tc = TrainConfig(lr=a.lr, epochs=a.epochs, batch_size=batch_size, patience=patience, head_lr=head_lr,
                     ordinal_lambda=ordinal_lambda)

    def factory(seed):
        return HFClassifier(model_name, tc, seed=seed, max_len_single=max_len_single, max_len_pair=max_len_pair,
                            head=head, freeze_embeddings=freeze_embeddings, batch_size_pair=batch_size_pair)

    return run_suite(cfg, factory)
