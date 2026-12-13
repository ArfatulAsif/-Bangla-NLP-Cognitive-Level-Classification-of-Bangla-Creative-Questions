"""Hugging Face encoder classifiers (cross-encoder over question [+ stimulus]).

Input packing (pair mode):  [CLS] <slot>) <question> [SEP] <stimulus> [SEP]
The question comes first so truncation only ever cuts the stimulus.

Heads
-----
* ``cls``    : dropout -> dense -> GELU -> dropout -> linear on the first token
               (the standard ELECTRA/RoBERTa classification head)
* ``bilstm`` : BiLSTM over all token states -> additive attention pooling ->
               dense (the LSTM+BERT hybrid of Banujan et al., 2023)
"""
from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from transformers import AutoConfig, AutoModel, AutoTokenizer  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

from dataclasses import replace  # noqa: E402

from modeling.common.data import SETTING_SPEC, build_inputs  # noqa: E402
from modeling.common.torch_base import TorchTextClassifier, TrainConfig  # noqa: E402

hf_logging.set_verbosity_error()


class ClsHead(nn.Module):
    def __init__(self, hidden: int, n_labels: int = 4, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_labels))

    def forward(self, states, mask):
        return self.net(states[:, 0])


class AdditiveAttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, 1, bias=False)

    def forward(self, x, mask):
        score = self.v(torch.tanh(self.proj(x))).squeeze(-1).float()
        score = score.masked_fill(~mask.bool(), -1e4)
        w = score.softmax(-1)
        return (w.unsqueeze(-1).to(x.dtype) * x).sum(1), w


class BiLSTMHead(nn.Module):
    def __init__(self, hidden: int, n_labels: int = 4, lstm_hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(hidden, lstm_hidden, batch_first=True, bidirectional=True)
        self.pool = AdditiveAttentionPool(2 * lstm_hidden)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * lstm_hidden + hidden, 256), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(256, n_labels))

    def forward(self, states, mask):
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(states.float(), lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=states.shape[1])
        pooled, _ = self.pool(out, mask)
        return self.out(torch.cat([pooled, states[:, 0].float()], -1))


class EncoderClassifier(nn.Module):
    def __init__(self, model_name: str, head: str = "cls", n_labels: int = 4, freeze_embeddings: bool = False):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.head = ClsHead(hidden, n_labels) if head == "cls" else BiLSTMHead(hidden, n_labels)
        if freeze_embeddings:
            self.encoder.get_input_embeddings().weight.requires_grad = False

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kw = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kw["token_type_ids"] = token_type_ids
        states = self.encoder(**kw).last_hidden_state
        return self.head(states, attention_mask)


class HFClassifier(TorchTextClassifier):
    """Fine-tuned pre-trained encoder (cross-encoder)."""

    def __init__(self, model_name: str, cfg: TrainConfig | None = None, seed: int = 42, max_len_single: int = 96,
                 max_len_pair: int = 256, head: str = "cls", freeze_embeddings: bool = False,
                 batch_size_pair: int | None = None):
        super().__init__(cfg or TrainConfig(), seed)
        self.batch_size_single = self.cfg.batch_size
        self.batch_size_pair = batch_size_pair or self.cfg.batch_size
        self.model_name = model_name
        self.max_len_single, self.max_len_pair = max_len_single, max_len_pair
        self.head_type = head
        self.freeze_embeddings = freeze_embeddings
        self.tok = AutoTokenizer.from_pretrained(model_name)
        conf = AutoConfig.from_pretrained(model_name)
        self.use_tt = getattr(conf, "type_vocab_size", 1) > 1

    def fit(self, train_df, val_df, setting):
        has_stim = SETTING_SPEC[setting]["stimulus"] is not None
        self.cfg = replace(self.cfg, batch_size=self.batch_size_pair if has_stim else self.batch_size_single)
        return super().fit(train_df, val_df, setting)

    def build(self, setting, train_df):
        return EncoderClassifier(self.model_name, self.head_type, freeze_embeddings=self.freeze_embeddings)

    def encode(self, df, setting):
        inp = build_inputs(df, setting)
        a = [x if x else (inp.text_b[i] if inp.text_b else "") for i, x in enumerate(inp.text_a)]
        if inp.text_b is not None and any(inp.text_a):
            try:
                enc = self.tok(a, inp.text_b, truncation="only_second", max_length=self.max_len_pair)
            except Exception:
                enc = self.tok(a, inp.text_b, truncation="longest_first", max_length=self.max_len_pair)
        else:
            enc = self.tok(a, truncation=True, max_length=self.max_len_pair if inp.text_b is not None else self.max_len_single)
        out = []
        for i in range(len(df)):
            e = {"input_ids": enc["input_ids"][i], "length": len(enc["input_ids"][i])}
            if self.use_tt and "token_type_ids" in enc:
                e["token_type_ids"] = enc["token_type_ids"][i]
            out.append(e)
        return out

    def collate(self, examples):
        L = max(e["length"] for e in examples)
        pad = self.tok.pad_token_id
        ids = torch.full((len(examples), L), pad, dtype=torch.long)
        mask = torch.zeros((len(examples), L), dtype=torch.long)
        tt = torch.zeros((len(examples), L), dtype=torch.long) if self.use_tt else None
        for i, e in enumerate(examples):
            n = e["length"]
            ids[i, :n] = torch.tensor(e["input_ids"])
            mask[i, :n] = 1
            if tt is not None and "token_type_ids" in e:
                tt[i, :n] = torch.tensor(e["token_type_ids"])
        b = {"input_ids": ids, "attention_mask": mask}
        if tt is not None:
            b["token_type_ids"] = tt
        return b

    def forward(self, model, batch):
        return model(batch["input_ids"], batch["attention_mask"], batch.get("token_type_ids"))

    def save(self, path):
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path / "model.pt")
        self.tok.save_pretrained(path)
        (path / "meta.json").write_text(
            '{"model_name": "%s", "head": "%s", "setting": "%s", "max_len_pair": %d, "max_len_single": %d}' % (
                self.model_name, self.head_type, self.setting, self.max_len_pair, self.max_len_single), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "HFClassifier":
        """Restore a checkpoint written by ``save`` (used by analysis and inference)."""
        import json
        from pathlib import Path

        from modeling.common.torch_base import DEVICE

        path = Path(path)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        obj = cls(meta["model_name"], seed=0, max_len_single=meta["max_len_single"], max_len_pair=meta["max_len_pair"],
                  head=meta["head"])
        obj.setting = meta["setting"]
        obj.model = EncoderClassifier(meta["model_name"], meta["head"]).to(DEVICE)
        obj.model.load_state_dict(torch.load(path / "model.pt", map_location=DEVICE))
        obj.model.eval()
        return obj

    def hyperparameters(self):
        h = super().hyperparameters()
        h.update({"batch_size_single": self.batch_size_single, "batch_size_pair": self.batch_size_pair,
                  "pretrained": self.model_name, "head": self.head_type, "max_len_single": self.max_len_single,
                  "max_len_pair": self.max_len_pair, "freeze_word_embeddings": self.freeze_embeddings,
                  "input_packing": "[CLS] slot) question [SEP] stimulus [SEP]"})
        return h
