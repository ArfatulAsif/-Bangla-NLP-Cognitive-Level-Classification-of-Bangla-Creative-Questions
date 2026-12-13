"""Concatenated BiLSTM + attention (Hossain et al., 2025 - best model on 20,888 Bangla CS questions).

Each input sequence (question; stimulus when allowed) has its own BiLSTM and
additive-attention pooling; the pooled vectors are concatenated ("concatenated
LSTM") and classified by a 2-layer MLP. Embeddings are skip-gram Word2Vec.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from modeling.common.hf_models import AdditiveAttentionPool
from modeling.common.rnn import RNNTextClassifier


class Branch(nn.Module):
    def __init__(self, emb_dim, hidden):
        super().__init__()
        self.lstm = nn.LSTM(emb_dim, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.pool = AdditiveAttentionPool(2 * hidden)

    def forward(self, x, mask):
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        pooled, _ = self.pool(out, mask)
        return pooled


class ConcatBiLSTMAttention(nn.Module):
    def __init__(self, emb: torch.Tensor, use_b: bool, hidden: int = 128, dropout: float = 0.3, n_labels: int = 4):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(emb, freeze=False, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.qa = Branch(emb.shape[1], hidden)
        self.use_b = use_b
        if use_b:
            self.sb = Branch(emb.shape[1], hidden)
        d = 2 * hidden * (2 if use_b else 1)
        self.out = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, n_labels))

    def forward(self, a, a_mask, b=None, b_mask=None):
        v = self.qa(self.drop(self.emb(a)), a_mask)
        if self.use_b and b is not None:
            v = torch.cat([v, self.sb(self.drop(self.emb(b)), b_mask)], -1)
        return self.out(self.drop(v))


class BiLSTMAttentionClassifier(RNNTextClassifier):
    def __init__(self, seed: int = 42):
        super().__init__(seed=seed, pair_mode="separate")

    def build_net(self, emb, setting):
        from modeling.common.data import SETTING_SPEC

        return ConcatBiLSTMAttention(emb, use_b=SETTING_SPEC[setting]["stimulus"] is not None)
