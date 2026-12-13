"""AM-BiGRU-CNN (Cheng et al., 2021 - attention at the word-embedding layer,
BiGRU for context, CNN for local n-gram features; 84.2% on 6-level Bloom).

    e_t'   = alpha_t * e_t,  alpha_t = sigmoid(w . tanh(W e_t))     (word-level attention)
    H      = BiGRU(e')
    f_k    = maxpool(ReLU(Conv1d_k(H)))   for kernel sizes k in {2, 3, 4}
    y      = softmax(W [f_2; f_3; f_4])

Question and stimulus are concatenated into one sequence separated by <sep>.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from modeling.common.rnn import RNNTextClassifier


class AMBiGRUCNN(nn.Module):
    def __init__(self, emb: torch.Tensor, hidden: int = 128, filters: int = 100, kernels=(2, 3, 4),
                 dropout: float = 0.3, n_labels: int = 4):
        super().__init__()
        d = emb.shape[1]
        self.emb = nn.Embedding.from_pretrained(emb, freeze=False, padding_idx=0)
        self.att = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
        self.gru = nn.GRU(d, hidden, batch_first=True, bidirectional=True)
        self.convs = nn.ModuleList([nn.Conv1d(2 * hidden, filters, k, padding=k // 2) for k in kernels])
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(filters * len(kernels), n_labels)

    def forward(self, a, a_mask, b=None, b_mask=None):
        e = self.drop(self.emb(a))
        alpha = torch.sigmoid(self.att(e)) * a_mask.unsqueeze(-1)
        e = e * alpha
        lengths = a_mask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(e, lengths, batch_first=True, enforce_sorted=False)
        h, _ = self.gru(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=a.shape[1])
        h = h.transpose(1, 2)
        feats = []
        neg = (1 - a_mask).bool().unsqueeze(1)
        for conv in self.convs:
            c = torch.relu(conv(h))[:, :, : a.shape[1]]
            feats.append(c.masked_fill(neg[:, :, : c.shape[2]], -1e4).max(-1).values)
        return self.out(self.drop(torch.cat(feats, -1)))


class AMBiGRUCNNClassifier(RNNTextClassifier):
    def __init__(self, seed: int = 42):
        super().__init__(seed=seed, pair_mode="concat")

    def build_net(self, emb, setting):
        return AMBiGRUCNN(emb)
