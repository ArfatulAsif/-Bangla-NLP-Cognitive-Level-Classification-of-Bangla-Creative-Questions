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
from utils.plot_style import CATEGORICAL, LEVEL_COLORS, TEXT_2, savefig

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

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    data = [te.loc[te["slot"] == s, "gate"].values for s in SLOTS]
    bp = axes[0].boxplot(data, labels=[SLOT_DISPLAY[s] for s in SLOTS], patch_artist=True, showfliers=False, widths=0.5)
    for p in bp["boxes"]:
        p.set_facecolor(CATEGORICAL[0]); p.set_edgecolor(CATEGORICAL[0])
    for m in bp["medians"]:
        m.set_color("white")
    axes[0].set_title("Stimulus gate g by sub-question slot")
    axes[0].set_ylabel("gate g (0 = ignore stimulus)")
    data = [te.loc[te["label"] == l, "gate"].values for l in LABELS]
    bp = axes[1].boxplot(data, labels=LABELS, patch_artist=True, showfliers=False, widths=0.5)
    for p, l in zip(bp["boxes"], LABELS):
        p.set_facecolor(LEVEL_COLORS[l]); p.set_edgecolor(LEVEL_COLORS[l])
    for m in bp["medians"]:
        m.set_color("white")
    axes[1].set_title("Stimulus gate g by true Bloom level")
    for a in axes:
        a.grid(axis="x", visible=False)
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
    save_json({"gate_by_slot": by_slot.to_dict(), "gate_by_label": by_lab.to_dict(), "gate_overlap_corr": corr},
              cfg.report_dir / "gate_analysis.json")
    md = ["", "## 5. Stimulus-gate analysis (proposed model, test split, setting `sq_slot`)", "",
          "The scalar gate `g` controls how much stimulus evidence (from question-to-stimulus cross-attention) is "
          "added to the question representation. It is a model-internal, per-item measure of stimulus reliance.", "",
          "![gate](figures/gate_distribution.png)", "", "By slot:", "", md_table(by_slot.reset_index(), ".3f"), "",
          "By true level:", "", md_table(by_lab.reset_index(), ".3f"), "",
          "Canonical vs non-canonical items:", "", md_table(by_canon.reset_index().rename(columns={"is_canonical": "items"}), ".3f"), "",
          "Questions that explicitly reference the stimulus vs not:", "",
          md_table(by_ref.reset_index().rename(columns={"q_refers_stimulus": "question"}), ".3f"), "",
          f"Pearson correlation between gate and question-stimulus lexical overlap: **{corr:.3f}**.", "",
          "Examples (গ/ঘ items) with the stimulus tokens the question attends to most:", "", md_table(ex, ".3f"), ""]
    rep = cfg.report_dir / "REPORT.md"
    rep.write_text(rep.read_text(encoding="utf-8") + "\n".join(md), encoding="utf-8")


def main():
    a = add_common_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    cfg = apply_args(SuiteConfig(
        model_key=KEY, display_name="SAGT - Stimulus-Aware Gated Transformer (proposed)",
        settings=["sq", "sq_slot"], scopes=["combined", "per_subject"], per_subject_settings=["sq_slot"],
        min_subject_train_items=1000, save_checkpoint_settings=["sq_slot"],
        description="Dual BanglaBERT encoding of question and Uddipok, question-to-stimulus cross-attention, a scalar "
                    "stimulus gate and an ordinal (EMD^2) auxiliary loss.",
    ), a)
    tc = TrainConfig(lr=3e-5, head_lr=1e-4, epochs=4, batch_size=16, patience=2, ordinal_lambda=0.5)
    run_suite(cfg, lambda seed: SAGTClassifier("csebuetnlp/banglabert", tc, seed=seed))
    if not cfg.quick:
        gate_analysis(cfg)


if __name__ == "__main__":
    main()
