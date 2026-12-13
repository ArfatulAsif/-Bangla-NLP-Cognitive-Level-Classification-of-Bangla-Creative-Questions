"""Generic PyTorch training engine shared by all neural models.

Features: mixed precision (fp16 autocast + GradScaler), length-grouped
dynamic-padding batches (big speed-up: most items are far shorter than the
max length), linear warm-up/decay schedule, gradient clipping, early stopping
on validation macro-F1 with best-state restore, optional ordinal (EMD^2) loss.

Subclasses implement: ``build``, ``encode``, ``collate``, ``forward``.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from modeling.common.experiment import BaseClassifier
from utils.io import get_logger

log = get_logger("trainer")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class TrainConfig:
    lr: float = 3e-5
    head_lr: float | None = None        # LR for randomly initialised (non-encoder) params
    epochs: int = 4
    batch_size: int = 16
    eval_batch_size: int = 64
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    patience: int = 2
    grad_clip: float = 1.0
    fp16: bool = True
    label_smoothing: float = 0.0
    ordinal_lambda: float = 0.0         # weight of the squared-EMD ordinal loss (0 = plain CE)


def emd2_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Squared Earth Mover's Distance between predicted and true level CDFs
    (Hou et al., 2016) - penalises C1->C4 confusions more than C3->C4."""
    p = logits.float().softmax(-1)
    t = F.one_hot(labels, p.shape[-1]).float()
    return ((p.cumsum(-1) - t.cumsum(-1)) ** 2).sum(-1).mean()


def length_grouped_batches(lengths: np.ndarray, batch_size: int, rng: np.random.RandomState, mega: int = 50):
    idx = rng.permutation(len(lengths))
    batches = []
    for s in range(0, len(idx), batch_size * mega):
        chunk = idx[s: s + batch_size * mega]
        chunk = chunk[np.argsort(-lengths[chunk], kind="stable")]
        batches += [chunk[i: i + batch_size] for i in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return batches


class TorchTextClassifier(BaseClassifier):
    def __init__(self, cfg: TrainConfig, seed: int = 42):
        self.cfg = cfg
        self.seed = seed
        self.model: nn.Module | None = None
        self.setting = None

    # ---- hooks -----------------------------------------------------------------
    def build(self, setting: str, train_df) -> nn.Module:
        raise NotImplementedError

    def encode(self, df, setting) -> list[dict]:
        raise NotImplementedError

    def collate(self, examples: list[dict]) -> dict:
        raise NotImplementedError

    def forward(self, model: nn.Module, batch: dict) -> torch.Tensor:
        raise NotImplementedError

    def param_groups(self, model: nn.Module) -> list[dict]:
        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight")
        enc, head = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            (enc if n.startswith("encoder.") else head).append((n, p))
        groups = []
        for params, lr in [(enc, self.cfg.lr), (head, self.cfg.head_lr or self.cfg.lr)]:
            groups.append({"params": [p for n, p in params if not any(k in n for k in no_decay)],
                           "weight_decay": self.cfg.weight_decay, "lr": lr})
            groups.append({"params": [p for n, p in params if any(k in n for k in no_decay)],
                           "weight_decay": 0.0, "lr": lr})
        return [g for g in groups if g["params"]]

    # ---- loss -------------------------------------------------------------------
    def loss_fn(self, logits, labels):
        loss = F.cross_entropy(logits.float(), labels, label_smoothing=self.cfg.label_smoothing)
        if self.cfg.ordinal_lambda > 0:
            loss = loss + self.cfg.ordinal_lambda * emd2_loss(logits, labels)
        return loss

    # ---- training ---------------------------------------------------------------
    def _to_device(self, batch):
        return {k: (v.to(DEVICE, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}

    def fit(self, train_df, val_df, setting):
        torch.manual_seed(self.seed)
        self.setting = setting
        self.model = self.build(setting, train_df).to(DEVICE)
        tr = self.encode(train_df, setting)
        va = self.encode(val_df, setting)
        ytr = train_df["label_id"].to_numpy()
        lengths = np.array([e["length"] for e in tr])
        rng = np.random.RandomState(self.seed)
        steps_per_epoch = math.ceil(len(tr) / self.cfg.batch_size)
        total = steps_per_epoch * self.cfg.epochs
        opt = torch.optim.AdamW(self.param_groups(self.model), lr=self.cfg.lr)
        warm = int(self.cfg.warmup_ratio * total)

        def lr_lambda(step: int) -> float:  # linear warm-up, then linear decay to 0
            if step < warm:
                return (step + 1) / max(1, warm)
            return max(0.0, (total - step) / max(1, total - warm))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        use_amp = self.cfg.fp16 and DEVICE.type == "cuda"
        scaler = torch.amp.GradScaler(enabled=use_amp)
        history, best_f1, best_state, bad = [], -1.0, None, 0
        for epoch in range(1, self.cfg.epochs + 1):
            self.model.train()
            t0, losses = time.time(), []
            for b in length_grouped_batches(lengths, self.cfg.batch_size, rng):
                batch = self._to_device(self.collate([tr[i] for i in b]))
                labels = torch.as_tensor(ytr[b], device=DEVICE)
                with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=use_amp):
                    logits = self.forward(self.model, batch)
                loss = self.loss_fn(logits, labels)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
                sched.step()
                losses.append(loss.item())
            row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "epoch_time_s": time.time() - t0}
            if len(va):
                vp = self._predict_encoded(va)
                yv = val_df["label_id"].to_numpy()
                row.update({"val_loss": float(-np.log(np.clip(vp[np.arange(len(yv)), yv], 1e-9, 1)).mean()),
                            "val_accuracy": float(accuracy_score(yv, vp.argmax(1))),
                            "val_macro_f1": float(f1_score(yv, vp.argmax(1), average="macro"))})
            history.append(row)
            log.info("  epoch %d  train_loss %.4f  val_loss %.4f  val_acc %.4f  val_f1 %.4f  (%.0fs)" % (
                epoch, row["train_loss"], row.get("val_loss", float("nan")), row.get("val_accuracy", float("nan")),
                row.get("val_macro_f1", float("nan")), row["epoch_time_s"]))
            score = row.get("val_macro_f1", -row["train_loss"])
            if score > best_f1 + 1e-5:
                best_f1, bad = score, 0
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= self.cfg.patience:
                    log.info(f"  early stopping at epoch {epoch}")
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        del best_state
        info = {"best_val_macro_f1": best_f1, "n_trainable_params": int(sum(p.numel() for p in self.model.parameters() if p.requires_grad)),
                "device": str(DEVICE)}
        return {"history": history, "info": info}

    # ---- inference --------------------------------------------------------------
    @torch.no_grad()
    def _predict_encoded(self, enc: list[dict], return_extra: bool = False):
        self.model.eval()
        lengths = np.array([e["length"] for e in enc])
        order = np.argsort(-lengths, kind="stable")
        out = np.zeros((len(enc), 4), dtype=np.float32)
        extras = []
        use_amp = self.cfg.fp16 and DEVICE.type == "cuda"
        for s in range(0, len(order), self.cfg.eval_batch_size):
            b = order[s: s + self.cfg.eval_batch_size]
            batch = self._to_device(self.collate([enc[i] for i in b]))
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=use_amp):
                logits = self.forward(self.model, batch)
            out[b] = logits.float().softmax(-1).cpu().numpy()
            if return_extra and getattr(self, "_last_extra", None) is not None:
                extras.append((b, self._last_extra))
        if return_extra:
            return out, extras
        return out

    def predict_proba(self, df, setting):
        return self._predict_encoded(self.encode(df, setting))

    def hyperparameters(self):
        return asdict(self.cfg)
