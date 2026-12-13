"""Train the proposed Stimulus-Aware Gated Transformer (SAGT).

python -m modeling.m11_stimulus_aware_gated_transformer.train [--quick] [--report-only]

After the standard suite, the saved `sq_slot` checkpoint is analysed: the
distribution of the learned stimulus gate per slot / level / canonical status
and the stimulus tokens most attended to are appended to the report.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modeling.common.data import load_split
from modeling.common.experiment import SuiteConfig, add_common_args, apply_args, run_suite
from modeling.common.torch_base import TrainConfig
from modeling.m11_stimulus_aware_gated_transformer.model import SAGTClassifier
from utils import paths
from utils.constants import LABELS, SLOT_DISPLAY, SLOTS
from utils.io import get_logger, md_table, save_json
from utils.plot_style import LEVEL_COLORS, TEXT_2, savefig

log = get_logger("sagt")
KEY = "m11_stimulus_aware_gated_transformer"


def gate_analysis(cfg):
    ck = paths.CHECKPOINT_DIR / KEY / "sq_slot"
    if not (ck / "model.pt").exists():
        log.info("no sq_slot checkpoint; skipping gate analysis")
        return
    model = SAGTClassifier.load(ck)
    te = load_split("test")
    proba, gate = model.predict_with_gate(te, "sq_slot")
    te = te.assign(gate=gate, pred=[LABELS[i] for i in proba.argmax(1)])
    te["correct"] = te["pred"] == te["label"]
    figs = paths.ensure_dir(cfg.report_dir / "figures")

    # The gate saturates near 0 or 1, so a linear axis collapses every box into a line.
    # A logit-scaled axis keeps g's units while showing the spread within each slot.
    rng = np.random.default_rng(0)
    gclip = te["gate"].clip(1e-6, 1 - 1e-6)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    panels = [(axes[0], np.ones(len(te), bool), "All test items"),
              (axes[1], (te["is_canonical"] == 0).values, "Template-breaking items only")]
    for ax, mask, title in panels:
        for i, s in enumerate(SLOTS):
            for l in LABELS:
                m = mask & (te["slot"] == s).values & (te["label"] == l).values
                if m.any():
                    ax.scatter(i + rng.uniform(-0.28, 0.28, m.sum()), gclip[m], s=9 if mask.all() else 18,
                               color=LEVEL_COLORS[l], alpha=0.55 if mask.all() else 0.9, linewidths=0,
                               label=l if (s == SLOTS[0] or not mask.all()) else None)
        ax.set_yscale("logit")
        ticks = [1e-4, 1e-3, 1e-2, 0.1, 0.5, 0.9, 0.99, 0.999]
        ax.set_yticks(ticks, ["0.0001", "0.001", "0.01", "0.1", "0.5", "0.9", "0.99", "0.999"])
        ax.minorticks_off()
        ax.set_xticks(range(len(SLOTS)), [SLOT_DISPLAY[s] for s in SLOTS])
        ax.axhline(0.5, color=TEXT_2, lw=0.8, ls="--")
        ax.set_title(f"{title} (n={int(mask.sum())})")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("stimulus gate g (logit scale)")
    h, lab = axes[1].get_legend_handles_labels()
    uniq = {k: v for k, v in zip(lab, h)}
    axes[1].legend([uniq[l] for l in LABELS if l in uniq], [l for l in LABELS if l in uniq], title="true level",
                   loc="upper left", frameon=False, markerscale=1.5)
    fig.suptitle("SAGT stimulus gate per item: g < 0.5 means stimulus evidence is mostly shut out", y=1.02)
    savefig(fig, figs / "gate_distribution.png")

    by_slot = te.groupby("slot")["gate"].describe()[["mean", "50%", "std"]].reindex(SLOTS)
    by_lab = te.groupby("label")["gate"].describe()[["mean", "50%", "std"]]
    by_canon = te.groupby("is_canonical")["gate"].agg(["mean", "median", "count"]).rename(index={0: "non-canonical", 1: "canonical"})
    by_ref = te.groupby("q_refers_stimulus")["gate"].agg(["mean", "median", "count"]).rename(index={0: "no explicit reference", 1: "refers to stimulus"})
    corr = float(np.corrcoef(te["gate"], te["qs_overlap_ratio"])[0, 1])
    sample = te[te["slot"].isin(["ga", "gha"])].sample(8, random_state=0)
    att = model.attention_profile(sample, "sq_slot", top_k=5)
    ex = pd.DataFrame({"slot": sample["slot"].values, "label": sample["label"].values, "gate": sample["gate"].values,
                       "question": [q[:70] for q in sample["question"]],
                       "top attended stimulus tokens": [", ".join(t for t, _ in a) for a in att]})
    te["gate_open"] = (te["gate"] > 0.5).astype(int)
    open_rate = te.pivot_table(index="slot", columns="label", values="gate_open", aggfunc="mean").reindex(SLOTS)
    nc = te[te["is_canonical"] == 0]
    open_nc = nc.groupby(["slot", "label"])["gate_open"].agg(["mean", "count"]).reset_index()
    # Baseline for the overlap correlation: what the ঘ-slot indicator alone gives, without any gate.
    slot_corr = float(np.corrcoef((te["slot"] == "gha").astype(float), te["qs_overlap_ratio"])[0, 1])
    slot_profile = te.groupby("slot")[["qs_overlap_ratio", "q_refers_stimulus", "gate_open"]].mean().reindex(SLOTS)
    save_json({"gate_by_slot": by_slot.to_dict(), "gate_by_label": by_lab.to_dict(), "gate_overlap_corr": corr,
               "gha_indicator_overlap_corr": slot_corr, "slot_profile": slot_profile.to_dict(),
               "open_rate_by_slot_label": open_rate.to_dict(),
               "noncanonical_open_rate": open_nc.to_dict(orient="records"),
               "gate_by_canonical": by_canon.to_dict()},
              cfg.report_dir / "gate_analysis.json")
    md = ["", "## 5. Stimulus-gate analysis (proposed model, test split, setting `sq_slot`)", "",
          "The scalar gate `g` controls how much stimulus evidence (from question-to-stimulus cross-attention) is "
          "added to the question representation. It is a model-internal, per-item measure of stimulus reliance.", "",
          "![gate](figures/gate_distribution.png)", "", "By slot:", "", md_table(by_slot.reset_index(), ".3f"), "",
          "By true level:", "", md_table(by_lab.reset_index(), ".3f"), "",
          "Per slot: mean question–stimulus word overlap, share of questions that cite the stimulus, and share "
          "with an open gate:", "",
          md_table(slot_profile.reset_index().rename(columns={"qs_overlap_ratio": "overlap ratio",
                                                               "q_refers_stimulus": "cites stimulus",
                                                               "gate_open": "gate open (g>0.5)"}), ".3f"), "",
          "Share of items whose gate is open (g > 0.5), by slot (rows) and true level (columns):", "",
          md_table(open_rate.reset_index(), ".3f"), "",
          "Template-breaking items only: share with an open gate, by slot and true level:", "",
          md_table(open_nc, ".3f"), "",
          "Canonical vs non-canonical items:", "", md_table(by_canon.reset_index().rename(columns={"is_canonical": "items"}), ".3f"), "",
          "Questions that explicitly reference the stimulus vs not:", "",
          md_table(by_ref.reset_index().rename(columns={"q_refers_stimulus": "question"}), ".3f"), "",
          f"Pearson correlation between gate and question-stimulus lexical overlap: **{corr:.3f}** (the ঘ-slot "
          f"indicator alone correlates with overlap at {slot_corr:.3f}).", "",
          "Examples (গ/ঘ items) with the stimulus tokens the question attends to most:", "", md_table(ex, ".3f"), ""]
    rep = cfg.report_dir / "REPORT.md"
    base = rep.read_text(encoding="utf-8").split("\n## 5. Stimulus-gate analysis")[0].rstrip("\n") + "\n"
    rep.write_text(base + "\n".join(md), encoding="utf-8")


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--gate-only", action="store_true", help="only rerun the gate analysis on the saved checkpoint")
    a = ap.parse_args()
    cfg = apply_args(SuiteConfig(
        model_key=KEY, display_name="SAGT - Stimulus-Aware Gated Transformer (proposed)",
        settings=["sq", "sq_slot"], scopes=["combined", "per_subject"], per_subject_settings=["sq_slot"],
        min_subject_train_items=1000, save_checkpoint_settings=["sq_slot"],
        description="Dual BanglaBERT encoding of question and Uddipok, question-to-stimulus cross-attention, a scalar "
                    "stimulus gate and an ordinal (EMD^2) auxiliary loss.",
    ), a)
    if a.gate_only:
        gate_analysis(cfg)
        return
    tc = TrainConfig(lr=3e-5, head_lr=1e-4, epochs=4, batch_size=16, patience=2, ordinal_lambda=0.5)
    run_suite(cfg, lambda seed: SAGTClassifier("csebuetnlp/banglabert", tc, seed=seed))
    if not cfg.quick:
        gate_analysis(cfg)


if __name__ == "__main__":
    main()
