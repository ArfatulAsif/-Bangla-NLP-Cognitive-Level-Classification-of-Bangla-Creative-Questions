"""Where does the stimulus-aware model look? Integrated Gradients (Sundararajan et al., 2017).

For the BanglaBERT cross-encoders (`sq_slot`, `sq`), Integrated Gradients is
computed w.r.t. the input word embeddings, from a baseline in which every
non-special token is replaced by [PAD] (special tokens kept), with 32
Riemann steps, for the predicted class. Token attributions are summed over the
hidden dimension; we report the share of total |attribution| that falls on
(i) the slot marker, (ii) question tokens and (iii) stimulus tokens, broken
down by slot, true level and canonical status, plus a completeness check
(sum of attributions vs f(x) - f(baseline)).

    python -m analysis.stimulus_effect.attribution [--n 400]
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from analysis.stimulus_effect.common import FIGS, TABLES, ensure_out
from modeling.common.data import load_split
from modeling.common.hf_models import HFClassifier
from modeling.common.torch_base import DEVICE
from utils import paths
from utils.constants import LABELS, SLOT_BN, SLOTS
from utils.io import get_logger, md_table, save_json
from utils.plot_style import CATEGORICAL, GRAY, TEXT, TEXT_2, savefig

log = get_logger("ig")


def integrated_gradients(clf: HFClassifier, enc: dict, target: int, steps: int = 32):
    model = clf.model
    ids = torch.tensor([enc["input_ids"]], device=DEVICE)
    mask = torch.ones_like(ids)
    tt = torch.tensor([enc["token_type_ids"]], device=DEVICE) if "token_type_ids" in enc else None
    emb_layer = model.encoder.get_input_embeddings()
    x = emb_layer(ids).detach()
    special = torch.tensor([t in clf.tok.all_special_ids for t in enc["input_ids"]], device=DEVICE)
    base_ids = torch.where(special, ids, torch.full_like(ids, clf.tok.pad_token_id))
    x0 = emb_layer(base_ids).detach()
    alphas = torch.linspace(1.0 / steps, 1.0, steps, device=DEVICE).view(-1, 1, 1)
    grad_sum = torch.zeros_like(x)
    for chunk in alphas.split(8):  # chunked Riemann sum keeps memory within 4 GB
        path = (x0 + chunk * (x - x0)).requires_grad_(True)
        b = len(chunk)
        kw = {"inputs_embeds": path, "attention_mask": mask.expand(b, -1)}
        if tt is not None:
            kw["token_type_ids"] = tt.expand(b, -1)
        logits = model.head(model.encoder(**kw).last_hidden_state, mask.expand(b, -1))
        prob = logits.float().softmax(-1)[:, target]
        grad_sum += torch.autograd.grad(prob.sum(), path)[0].sum(0, keepdim=True)
    attr = ((x - x0) * grad_sum / steps).sum(-1).squeeze(0)
    with torch.no_grad():
        kw0 = {"inputs_embeds": torch.cat([x0, x]), "attention_mask": mask.expand(2, -1)}
        if tt is not None:
            kw0["token_type_ids"] = tt.expand(2, -1)
        pr = model.head(model.encoder(**kw0).last_hidden_state, mask.expand(2, -1)).float().softmax(-1)[:, target]
    return attr.detach().float().cpu().numpy(), float(pr[1] - pr[0])


def segments(clf: HFClassifier, ids: list[int], slot_marker: bool):
    """0 = special, 1 = slot marker, 2 = question, 3 = stimulus (after the first [SEP])."""
    sep = clf.tok.sep_token_id
    seg, seen_sep = [], False
    toks = clf.tok.convert_ids_to_tokens(ids)
    q_started = False
    for i, t in enumerate(ids):
        if t in clf.tok.all_special_ids:
            seg.append(0)
            if t == sep:
                seen_sep = True
            continue
        if seen_sep:
            seg.append(3)
        elif slot_marker and not q_started and (toks[i] in SLOT_BN.values() or toks[i] in (")", "##)")):
            seg.append(1)
        else:
            q_started = True
            seg.append(2)
    return np.array(seg), toks


def run(n: int = 400):
    ensure_out()
    te = load_split("test")
    nc = te[te["is_canonical"] == 0]
    rest = te[te["is_canonical"] == 1].groupby("slot", group_keys=False).apply(
        lambda d: d.sample(min(len(d), max(1, (n - len(nc)) // 4)), random_state=0))
    sample = pd.concat([nc, rest]).reset_index(drop=True)
    rows, tok_attr = [], defaultdict(lambda: defaultdict(list))
    for setting in ("sq_slot", "sq"):
        ck = paths.CHECKPOINT_DIR / "m06_banglabert" / setting
        if not (ck / "model.pt").exists():
            log.info(f"missing checkpoint {ck}")
            continue
        clf = HFClassifier.load(ck)
        enc = clf.encode(sample, setting)
        proba = clf.predict_proba(sample, setting)
        log.info(f"IG for {len(sample)} items, setting {setting}")
        for i, e in enumerate(enc):
            target = int(proba[i].argmax())
            attr, delta = integrated_gradients(clf, e, target)
            seg, toks = segments(clf, e["input_ids"], setting.endswith("slot"))
            a = np.abs(attr)
            tot = a[seg > 0].sum() + 1e-12
            r = sample.iloc[i]
            rows.append({"setting": setting, "item_id": r["item_id"], "slot": r["slot"], "label": r["label"],
                         "pred": LABELS[target], "is_canonical": int(r["is_canonical"]), "subject": r["subject_code"],
                         "share_slot": float(a[seg == 1].sum() / tot), "share_question": float(a[seg == 2].sum() / tot),
                         "share_stimulus": float(a[seg == 3].sum() / tot),
                         "signed_stimulus": float(attr[seg == 3].sum()), "signed_question": float(attr[seg == 2].sum()),
                         "completeness_gap": float(abs(attr.sum() - delta)), "prob_delta": delta})
            if setting == "sq_slot":
                for t, s_, v in zip(toks, seg, attr):
                    if s_ == 2:
                        tok_attr[LABELS[target]][t].append(float(v))
        del clf
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    if df.empty:
        return
    df.to_csv(TABLES / "ig_attribution_shares.csv", index=False)
    summ = df.groupby(["setting", "slot"])[["share_slot", "share_question", "share_stimulus"]].mean().reset_index()
    summ.to_csv(TABLES / "ig_shares_by_slot.csv", index=False)
    by_c = df.groupby(["setting", "is_canonical"])[["share_question", "share_stimulus"]].mean().reset_index()
    by_c.to_csv(TABLES / "ig_shares_by_canonical.csv", index=False)
    top = []
    for lab, d in tok_attr.items():
        s = sorted(((np.mean(v), t, len(v)) for t, v in d.items() if len(v) >= 5), reverse=True)[:12]
        for m, t, c in s:
            top.append({"predicted_level": lab, "token": t, "mean_IG": m, "count": c})
    pd.DataFrame(top).to_csv(TABLES / "ig_top_question_tokens.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6), sharey=True)
    for ax, setting in zip(axes, ["sq_slot", "sq"]):
        d = summ[summ["setting"] == setting].set_index("slot").reindex(SLOTS)
        if d.dropna().empty:
            continue
        left = np.zeros(len(SLOTS))
        for col, c, lab in [("share_slot", GRAY, "slot marker"), ("share_question", CATEGORICAL[0], "question"),
                            ("share_stimulus", CATEGORICAL[2], "stimulus")]:
            v = 100 * d[col].fillna(0).values
            ax.barh(SLOTS, v, left=left, color=c, label=lab, height=0.6, edgecolor="white", linewidth=1.2)
            for i, (l_, w_) in enumerate(zip(left, v)):
                if w_ > 6:
                    ax.text(l_ + w_ / 2, i, f"{w_:.0f}%", ha="center", va="center", fontsize=8, color="white")
            left += v
        ax.set_xlim(0, 100)
        ax.invert_yaxis()
        ax.set_xlabel("share of |Integrated Gradients| attribution (%)")
        ax.set_title(f"BanglaBERT-{setting}")
        ax.grid(axis="y", visible=False)
    axes[0].legend(ncol=3, loc="lower center", bbox_to_anchor=(1.0, -0.33))
    savefig(fig, FIGS / "ig_attribution_shares.png")
    save_json({"mean_completeness_gap": float(df["completeness_gap"].mean()),
               "mean_share_stimulus": df.groupby("setting")["share_stimulus"].mean().to_dict(),
               "mean_share_question": df.groupby("setting")["share_question"].mean().to_dict()},
              TABLES / "ig_summary.json")
    log.info(f"\n{summ.round(3)}\n{by_c.round(3)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    run(ap.parse_args().n)
