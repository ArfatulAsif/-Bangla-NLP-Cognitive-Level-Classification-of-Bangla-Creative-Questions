"""Where does the stimulus-aware model look? Integrated Gradients (Sundararajan et al., 2017).

For the BanglaBERT cross-encoders (`sq_slot`, `sq`), Integrated Gradients is
computed w.r.t. the input word embeddings, from a baseline in which every
non-special token is replaced by [PAD] (special tokens kept), for the logit of
the predicted class, with a 64-step trapezoidal path integral in eval mode.
(The class probability saturates along the path, and a coarse Riemann sum of a
saturating function badly violates completeness; the logit is smooth.) Token attributions are summed over the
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


def integrated_gradients(clf: HFClassifier, enc: dict, target: int, steps: int = 64):
    model = clf.model
    model.eval()  # dropout off: every point on the path must be the same deterministic function
    ids = torch.tensor([enc["input_ids"]], device=DEVICE)
    mask = torch.ones_like(ids)
    tt = torch.tensor([enc["token_type_ids"]], device=DEVICE) if "token_type_ids" in enc else None
    emb_layer = model.encoder.get_input_embeddings()
    x = emb_layer(ids).detach()
    special = torch.tensor([t in clf.tok.all_special_ids for t in enc["input_ids"]], device=DEVICE)
    base_ids = torch.where(special, ids, torch.full_like(ids, clf.tok.pad_token_id))
    x0 = emb_layer(base_ids).detach()
    alphas = torch.linspace(0.0, 1.0, steps + 1, device=DEVICE)
    w = torch.ones_like(alphas)
    w[0] = w[-1] = 0.5  # trapezoidal weights
    grad_sum = torch.zeros_like(x)
    for a_chunk, w_chunk in zip(alphas.split(8), w.split(8)):  # chunked to fit 4 GB
        path = (x0 + a_chunk.view(-1, 1, 1) * (x - x0)).requires_grad_(True)
        b = len(a_chunk)
        kw = {"inputs_embeds": path, "attention_mask": mask.expand(b, -1)}
        if tt is not None:
            kw["token_type_ids"] = tt.expand(b, -1)
        logit = model.head(model.encoder(**kw).last_hidden_state, mask.expand(b, -1)).float()[:, target]
        g = torch.autograd.grad(logit.sum(), path)[0]
        grad_sum += (g * w_chunk.view(-1, 1, 1)).sum(0, keepdim=True)
    attr = ((x - x0) * grad_sum / steps).sum(-1).squeeze(0)
    with torch.no_grad():
        kw0 = {"inputs_embeds": torch.cat([x0, x]), "attention_mask": mask.expand(2, -1)}
        if tt is not None:
            kw0["token_type_ids"] = tt.expand(2, -1)
        lg = model.head(model.encoder(**kw0).last_hidden_state, mask.expand(2, -1)).float()[:, target]
    return attr.detach().float().cpu().numpy(), float(lg[1] - lg[0])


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
                         "signed_slot": float(attr[seg == 1].sum()),
                         "n_slot_tokens": int((seg == 1).sum()), "n_question_tokens": int((seg == 2).sum()),
                         "n_stimulus_tokens": int((seg == 3).sum()),
                         "abs_per_token_question": float(a[seg == 2].mean()) if (seg == 2).any() else np.nan,
                         "abs_per_token_stimulus": float(a[seg == 3].mean()) if (seg == 3).any() else np.nan,
                         "completeness_gap": float(abs(attr.sum() - delta)),
                         "relative_completeness_gap": float(abs(attr.sum() - delta) / (abs(delta) + 1e-6)),
                         "logit_delta": delta})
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
    # Absolute shares grow with segment length (the stimulus has ~10x more tokens than the question), so
    # also report attribution per token and the signed (net) evidence each segment adds to the prediction.
    net_tot = (df["signed_slot"] + df["signed_question"] + df["signed_stimulus"]).replace(0, np.nan)
    df["net_share_stimulus"] = df["signed_stimulus"] / net_tot
    df["net_share_question"] = df["signed_question"] / net_tot
    df["density_ratio_q_over_s"] = df["abs_per_token_question"] / df["abs_per_token_stimulus"]
    dens = df.groupby(["setting", "slot"]).agg(
        n_question_tokens=("n_question_tokens", "median"), n_stimulus_tokens=("n_stimulus_tokens", "median"),
        abs_per_token_question=("abs_per_token_question", "mean"), abs_per_token_stimulus=("abs_per_token_stimulus", "mean"),
        density_ratio_q_over_s=("density_ratio_q_over_s", "median"),
        net_share_question=("net_share_question", "median"), net_share_stimulus=("net_share_stimulus", "median"),
    ).reindex(SLOTS, level=1).reset_index()
    dens.to_csv(TABLES / "ig_per_token_and_net.csv", index=False)
    df.to_csv(TABLES / "ig_attribution_shares.csv", index=False)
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
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    d = dens[dens["setting"] == "sq_slot"].set_index("slot").reindex(SLOTS)
    x = np.arange(len(SLOTS))
    ax.bar(x - 0.17, d["abs_per_token_question"], width=0.32, color=CATEGORICAL[0], label="question token")
    ax.bar(x + 0.17, d["abs_per_token_stimulus"], width=0.32, color=CATEGORICAL[2], label="stimulus token")
    for i, r in enumerate(d.itertuples()):
        ax.text(i, max(r.abs_per_token_question, r.abs_per_token_stimulus), f"{r.density_ratio_q_over_s:.1f}x",
                ha="center", va="bottom", fontsize=8.5, color=TEXT_2)
    ax.set_xticks(x, SLOTS)
    ax.set_ylabel("mean |IG| per token")
    ax.set_title("BanglaBERT-sq_slot: attribution per token (label = median question/stimulus ratio)")
    ax.legend(frameon=False)
    ax.grid(axis="x", visible=False)
    savefig(fig, FIGS / "ig_per_token.png")
    save_json({"mean_completeness_gap": float(df["completeness_gap"].mean()),
               "median_relative_completeness_gap": float(df["relative_completeness_gap"].median()),
               "target": "logit of the predicted class", "steps": 64,
               "median_density_ratio_q_over_s": df.groupby("setting")["density_ratio_q_over_s"].median().to_dict(),
               "median_net_share_stimulus": df.groupby("setting")["net_share_stimulus"].median().to_dict(),
               "median_tokens": {"question": float(df["n_question_tokens"].median()),
                                 "stimulus": float(df["n_stimulus_tokens"].median())},
               "mean_share_stimulus": df.groupby("setting")["share_stimulus"].mean().to_dict(),
               "mean_share_question": df.groupby("setting")["share_question"].mean().to_dict()},
              TABLES / "ig_summary.json")
    log.info(f"\n{summ.round(3)}\n{by_c.round(3)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    run(ap.parse_args().n)
