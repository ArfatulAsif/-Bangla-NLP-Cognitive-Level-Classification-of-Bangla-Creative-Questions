"""Stimulus-Aware Gated Transformer (SAGT) - proposed model.

Motivation: a cross-encoder that simply concatenates question and stimulus
cannot tell us *how much* it relies on the stimulus. SAGT separates the two
sources and routes stimulus evidence through an explicit, inspectable gate.

    H_q = Enc(slot) question)            (shared BanglaBERT encoder)
    H_s = Enc(stimulus)
    A   = MultiHeadCrossAttn(Q=H_q, K=V=H_s)      question tokens read the stimulus
    q   = H_q[CLS]                                  question representation
    c   = LN(mean_question_tokens(A))               stimulus evidence, as seen by the question
    g   = sigmoid(MLP([q; c; q*c; |q-c|]))          scalar stimulus gate in (0, 1)
    z   = LN(q + g * c) (+ slot embedding)
    y   = softmax(W z)

Loss = cross-entropy + lambda * EMD^2 (ordinal: C1 < C2 < C3 < C4).
``g`` is a per-item measure of stimulus reliance used in the stimulus-effect
analysis; the cross-attention weights show *which* stimulus tokens are read.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

from modeling.common.data import SETTING_SPEC, build_inputs  # noqa: E402
from modeling.common.torch_base import DEVICE, TorchTextClassifier, TrainConfig  # noqa: E402


class SAGTNet(nn.Module):
    def __init__(self, model_name: str, n_labels: int = 4, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        h = self.encoder.config.hidden_size
        self.cross = nn.MultiheadAttention(h, n_heads, dropout=dropout, batch_first=True)
        self.ln_c = nn.LayerNorm(h)
        self.ln_z = nn.LayerNorm(h)
        self.gate = nn.Sequential(nn.Linear(4 * h, h // 2), nn.GELU(), nn.Linear(h // 2, 1))
        self.slot_emb = nn.Embedding(4, h)
        nn.init.zeros_(self.slot_emb.weight)
        self.cls = nn.Sequential(nn.Dropout(dropout), nn.Linear(h, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, n_labels))

    def forward(self, q_ids, q_mask, s_ids, s_mask, slot_idx=None, return_details: bool = False):
        Hq = self.encoder(input_ids=q_ids, attention_mask=q_mask).last_hidden_state
        Hs = self.encoder(input_ids=s_ids, attention_mask=s_mask).last_hidden_state
        A, attn_w = self.cross(Hq, Hs, Hs, key_padding_mask=~s_mask.bool(), need_weights=return_details)
        qm = q_mask.unsqueeze(-1).to(A.dtype)
        c = self.ln_c((A * qm).sum(1) / qm.sum(1).clamp(min=1))
        q = Hq[:, 0]
        g = torch.sigmoid(self.gate(torch.cat([q, c, q * c, (q - c).abs()], -1)).float())
        z = self.ln_z(q + g.to(c.dtype) * c)
        if slot_idx is not None:
            z = z + self.slot_emb(slot_idx)
        logits = self.cls(z)
        if return_details:
            return logits, g.squeeze(-1), attn_w
        return logits, g.squeeze(-1)


class SAGTClassifier(TorchTextClassifier):
    SUPPORTED = ("sq", "sq_slot", "shufs_q", "shufs_q_slot")

    def __init__(self, model_name: str = "csebuetnlp/banglabert", cfg: TrainConfig | None = None, seed: int = 42,
                 max_len_q: int = 96, max_len_s: int = 192):
        super().__init__(cfg or TrainConfig(ordinal_lambda=0.5), seed)
        self.model_name = model_name
        self.max_len_q, self.max_len_s = max_len_q, max_len_s
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.last_gates = None

    def build(self, setting, train_df):
        if setting not in self.SUPPORTED:
            raise ValueError(f"SAGT needs a stimulus; supported settings: {self.SUPPORTED}")
        return SAGTNet(self.model_name)

    def encode(self, df, setting):
        inp = build_inputs(df, setting)
        q = self.tok(inp.text_a, truncation=True, max_length=self.max_len_q)["input_ids"]
        s = self.tok(inp.text_b, truncation=True, max_length=self.max_len_s)["input_ids"]
        return [{"q": q[i], "s": s[i], "slot": int(inp.slot_idx[i]), "use_slot": inp.use_slot,
                 "length": len(q[i]) + len(s[i])} for i in range(len(df))]

    def _pad(self, seqs):
        L = max(len(x) for x in seqs)
        ids = torch.full((len(seqs), L), self.tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, x in enumerate(seqs):
            ids[i, : len(x)] = torch.tensor(x)
            mask[i, : len(x)] = 1
        return ids, mask

    def collate(self, ex):
        q_ids, q_mask = self._pad([e["q"] for e in ex])
        s_ids, s_mask = self._pad([e["s"] for e in ex])
        b = {"q_ids": q_ids, "q_mask": q_mask, "s_ids": s_ids, "s_mask": s_mask}
        if ex[0]["use_slot"]:
            b["slot_idx"] = torch.tensor([e["slot"] for e in ex], dtype=torch.long)
        return b

    def forward(self, model, batch):
        logits, g = model(batch["q_ids"], batch["q_mask"], batch["s_ids"], batch["s_mask"], batch.get("slot_idx"))
        self._last_extra = g.detach().float().cpu().numpy()
        return logits

    def predict_with_gate(self, df, setting):
        enc = self.encode(df, setting)
        proba, extras = self._predict_encoded(enc, return_extra=True)
        gates = np.zeros(len(enc), dtype=np.float32)
        for idx, g in extras:
            gates[idx] = g
        return proba, gates

    @torch.no_grad()
    def attention_profile(self, df, setting, top_k: int = 5):
        """Top-k stimulus tokens attended to by the question (head-averaged)."""
        self.model.eval()
        enc = self.encode(df, setting)
        out = []
        for i in range(0, len(enc), 16):
            ex = enc[i: i + 16]
            b = self._to_device(self.collate(ex))
            _, g, w = self.model(b["q_ids"], b["q_mask"], b["s_ids"], b["s_mask"], b.get("slot_idx"), return_details=True)
            w = w.float()  # (B, Lq, Ls)
            for j, e in enumerate(ex):
                lq, ls = len(e["q"]), len(e["s"])
                prof = w[j, :lq, :ls].mean(0).cpu().numpy()
                toks = self.tok.convert_ids_to_tokens(e["s"])
                top = np.argsort(-prof)[: top_k + 2]
                out.append([(toks[t], float(prof[t])) for t in top if toks[t] not in ("[CLS]", "[SEP]")][:top_k])
        return out

    def save(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path / "model.pt")
        self.tok.save_pretrained(path)
        (path / "meta.json").write_text(json.dumps({"model_name": self.model_name, "setting": self.setting,
                                                    "max_len_q": self.max_len_q, "max_len_s": self.max_len_s,
                                                    "arch": "SAGT"}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SAGTClassifier":
        meta = json.loads((Path(path) / "meta.json").read_text(encoding="utf-8"))
        obj = cls(meta["model_name"], seed=0, max_len_q=meta["max_len_q"], max_len_s=meta["max_len_s"])
        obj.setting = meta["setting"]
        obj.model = SAGTNet(meta["model_name"]).to(DEVICE)
        obj.model.load_state_dict(torch.load(Path(path) / "model.pt", map_location=DEVICE))
        obj.model.eval()
        return obj

    def hyperparameters(self):
        h = super().hyperparameters()
        h.update({"pretrained": self.model_name, "architecture": "dual-encoder + cross-attention + scalar stimulus gate",
                  "max_len_q": self.max_len_q, "max_len_s": self.max_len_s, "cross_attention_heads": 8})
        return h
