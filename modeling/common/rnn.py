"""Word-level infrastructure for the recurrent models (m04, m05).

* Tokens: normalised Bangla words + ``?`` / ``।`` (punctuation is a cue: "কী?" vs "লেখ।").
* Slot: a prefix token ``<slot_ka>`` ... when the setting allows it.
* Embeddings: skip-gram Word2Vec (gensim) trained **on the training split only**
  (questions + stimuli), as in Cheng et al. (2021); cached by training-set hash.
"""
from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np
import torch

from modeling.common.data import build_inputs
from modeling.common.torch_base import TorchTextClassifier, TrainConfig
from preprocessing.tokenizer import word_tokenize
from utils import paths
from utils.io import get_logger

log = get_logger("rnn")
PAD, UNK, SEP = "<pad>", "<unk>", "<sep>"
SLOT_TOKENS = ["<slot_ka>", "<slot_kha>", "<slot_ga>", "<slot_gha>"]


def tokens(text: str) -> list[str]:
    return [t.lower() for t in word_tokenize(text)]


def train_word2vec(train_df, dim: int = 200, seed: int = 42):
    key = hashlib.md5(("|".join(sorted(train_df["item_id"])) + f"{dim}{seed}").encode()).hexdigest()[:16]
    cache = paths.ensure_dir(paths.EMBEDDING_DIR) / f"w2v_{key}.model"
    from gensim.models import Word2Vec

    if cache.exists():
        return Word2Vec.load(str(cache))
    sents = [tokens(q) for q in train_df["question"]] + [tokens(s) for s in train_df["stimulus"].drop_duplicates()]
    w2v = Word2Vec(sents, vector_size=dim, window=5, min_count=2, sg=1, negative=10, epochs=15, workers=4, seed=seed)
    w2v.save(str(cache))
    log.info(f"  trained skip-gram word2vec: {len(w2v.wv)} words x {dim}d")
    return w2v


class RNNTextClassifier(TorchTextClassifier):
    """Base for word-level RNN classifiers; subclasses implement ``build_net``."""

    def __init__(self, cfg: TrainConfig | None = None, seed: int = 42, emb_dim: int = 200, max_len_q: int = 48,
                 max_len_s: int = 180, min_freq: int = 2, pair_mode: str = "separate"):
        super().__init__(cfg or TrainConfig(lr=1e-3, epochs=20, batch_size=64, patience=3, warmup_ratio=0.05,
                                            weight_decay=0.0, grad_clip=5.0, fp16=False), seed)
        self.emb_dim, self.max_len_q, self.max_len_s, self.min_freq = emb_dim, max_len_q, max_len_s, min_freq
        self.pair_mode = pair_mode  # "separate" (two sequences) or "concat" (one sequence with <sep>)

    def build_vocab(self, train_df):
        cnt = Counter()
        for q in train_df["question"]:
            cnt.update(tokens(q))
        for s in train_df["stimulus"].drop_duplicates():
            cnt.update(tokens(s))
        itos = [PAD, UNK, SEP] + SLOT_TOKENS + sorted(w for w, c in cnt.items() if c >= self.min_freq)
        self.stoi = {w: i for i, w in enumerate(itos)}
        self.itos = itos

    def embedding_matrix(self, train_df) -> torch.Tensor:
        w2v = train_word2vec(train_df, self.emb_dim, self.seed)
        rng = np.random.RandomState(self.seed)
        E = rng.normal(0, 0.1, (len(self.itos), self.emb_dim)).astype(np.float32)
        E[0] = 0
        hit = 0
        for w, i in self.stoi.items():
            if w in w2v.wv:
                E[i] = w2v.wv[w]
                hit += 1
        self.w2v_coverage = hit / len(self.itos)
        return torch.tensor(E)

    def ids(self, text: str, max_len: int) -> list[int]:
        return [self.stoi.get(t, 1) for t in tokens(text)][:max_len]

    def build(self, setting, train_df):
        self.build_vocab(train_df)
        return self.build_net(self.embedding_matrix(train_df), setting)

    def build_net(self, emb, setting):
        raise NotImplementedError

    def encode(self, df, setting):
        inp = build_inputs(df, setting, slot_as_text=False)
        out = []
        for i in range(len(df)):
            q = self.ids(inp.text_a[i], self.max_len_q) if inp.use_question else []
            if inp.use_slot:
                q = [self.stoi[SLOT_TOKENS[int(inp.slot_idx[i])]]] + q
            if not q:
                q = [self.stoi[SEP]]
            s = self.ids(inp.text_b[i], self.max_len_s) if inp.text_b is not None else []
            if self.pair_mode == "concat":
                seq = q + ([self.stoi[SEP]] + s if s else [])
                out.append({"a": seq, "b": None, "length": len(seq)})
            else:
                out.append({"a": q, "b": s or None, "length": len(q) + len(s)})
        return out

    @staticmethod
    def _pad(seqs):
        L = max(1, max(len(x) for x in seqs))
        ids = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, x in enumerate(seqs):
            if x:
                ids[i, : len(x)] = torch.tensor(x)
        return ids, (ids != 0).long()

    def collate(self, ex):
        a, am = self._pad([e["a"] for e in ex])
        b = {"a": a, "a_mask": am}
        if ex[0]["b"] is not None:
            b["b"], b["b_mask"] = self._pad([e["b"] or [2] for e in ex])
        return b

    def forward(self, model, batch):
        return model(batch["a"], batch["a_mask"], batch.get("b"), batch.get("b_mask"))

    def hyperparameters(self):
        h = super().hyperparameters()
        h.update({"embedding": "skip-gram word2vec (train split), fine-tuned", "emb_dim": self.emb_dim,
                  "max_len_q": self.max_len_q, "max_len_s": self.max_len_s, "min_freq": self.min_freq,
                  "pair_mode": self.pair_mode})
        return h
