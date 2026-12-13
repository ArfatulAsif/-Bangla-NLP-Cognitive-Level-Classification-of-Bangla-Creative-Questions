"""RQ3 with the strongest Bangla encoder: does adding the Uddipok change what
BanglaBERT can predict, and is the gain due to the *matching* stimulus?

Seed-replicated input ablations (BanglaBERT, identical hyper-parameters):

    q, q_slot, sq, sq_slot        main settings            (seeds 42, 43, 44)
    shufs_q_slot                  mismatched-stimulus ctrl (seeds 42, 43, 44)
    s_slot, shufs_q               stimulus-only / control  (seed 42)

Quantities (all on the test split, cluster-bootstrap CIs over creative questions):
* V-information  I_V(X -> Y) = H(Y) - CE(X)  in bits (Xu et al. 2020)
* conditional stimulus information
      I_V(S -> Y | Q)        = CE(q) - CE(sq)
      I_V(S -> Y | Q, slot)  = CE(q_slot) - CE(sq_slot)
      matched-stimulus info  = CE(shufs_q_slot) - CE(sq_slot)
* pointwise V-information (PVI) gain per item:  log2 p_sq_slot(y|x) - log2 p_q_slot(y|x)
* exact McNemar tests on seed-ensembled predictions

    python -m analysis.stimulus_effect.transformer_ablation [--report-only]
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from analysis.stimulus_effect.common import FIGS, TABLES, K, cluster_bootstrap_mean, ensure_out, entropy_bits
from modeling.common.data import load_split
from modeling.common.experiment import SuiteConfig, run_unit
from modeling.common.metrics import mcnemar_test
from modeling.m06_banglabert.config import MODEL_KEY, make_classifier
from utils.constants import LABELS, SETTING_DESCRIPTIONS, SLOT_CANONICAL_LABEL, LABEL2ID, SLOTS, SUBJECT_ORDER
from utils.io import get_logger, save_json
from utils.plot_style import CATEGORICAL, GRAY, HIGHLIGHT, MUTED, TEXT, TEXT_2, savefig

log = get_logger("ablation")
PLAN = {"q": [42, 43, 44], "q_slot": [42, 43, 44], "sq": [42, 43, 44], "sq_slot": [42, 43, 44],
        "shufs_q_slot": [42, 43, 44], "s_slot": [42], "shufs_q": [42]}
ORDER = ["q", "shufs_q", "sq", "s_slot", "q_slot", "shufs_q_slot", "sq_slot"]
COLORS = {"q": CATEGORICAL[0], "q_slot": CATEGORICAL[1], "sq": CATEGORICAL[2], "sq_slot": CATEGORICAL[3],
          "s_slot": CATEGORICAL[4], "shufs_q_slot": CATEGORICAL[5], "shufs_q": CATEGORICAL[7]}


def run(report_only: bool = False):
    ensure_out()
    splits = {s: load_split(s) for s in ("train", "val", "test")}
    te = splits["test"].set_index("item_id")
    ytr = splits["train"]["label_id"].to_numpy()
    H = entropy_bits(np.bincount(ytr, minlength=K) / len(ytr))
    cfg = SuiteConfig(model_key=MODEL_KEY, display_name="BanglaBERT", report_only=report_only)
    logp, rows, preds = {}, [], {}
    for setting, seeds in PLAN.items():
        lp_seeds, pr_seeds = [], []
        for seed in seeds:
            res = run_unit(cfg, make_classifier, "combined", "ALL", setting, seed, splits)
            if res is None:
                continue
            d = te.loc[res["test_ids"]]
            y = d["label_id"].to_numpy()
            p = np.clip(res["proba"], 1e-9, 1)
            lp = np.log2(p[np.arange(len(y)), y])
            pred = p.argmax(1)
            canon = np.array([LABEL2ID[SLOT_CANONICAL_LABEL[s]] for s in d["slot"]])
            nc = y != canon
            rows.append({"setting": setting, "seed": seed, "accuracy": float((pred == y).mean()),
                         "macro_f1": float(f1_score(y, pred, average="macro")), "ce_bits": float(-lp.mean()),
                         "v_info_bits": float(H + lp.mean()), "noncanonical_accuracy": float((pred[nc] == y[nc]).mean())})
            lp_seeds.append(pd.Series(lp, index=res["test_ids"]))
            pr_seeds.append(pd.DataFrame(p, index=res["test_ids"]))
        if lp_seeds:
            logp[setting] = pd.concat(lp_seeds, axis=1).mean(1)
            preds[setting] = (sum(pr_seeds) / len(pr_seeds)).values.argmax(1)
            preds[setting] = pd.Series(preds[setting], index=pr_seeds[0].index)
    per_seed = pd.DataFrame(rows)
    if per_seed.empty:
        log.info("no runs available")
        return
    per_seed.to_csv(TABLES / "ablation_per_seed.csv", index=False)
    summ = per_seed.groupby("setting").agg(macro_f1=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
                                           accuracy=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
                                           v_info_bits=("v_info_bits", "mean"), v_info_sd=("v_info_bits", "std"),
                                           noncanonical_accuracy=("noncanonical_accuracy", "mean"),
                                           n_seeds=("seed", "nunique")).reindex([s for s in ORDER if s in set(per_seed["setting"])])
    summ.to_csv(TABLES / "ablation_summary.csv")

    # --- conditional information contrasts (per-item, seed-averaged log-probs)
    ids = te.index[te.index.isin(logp["q"].index)] if "q" in logp else te.index
    groups = te.loc[ids, "qid"].to_numpy()
    # slot-only lookup baseline
    slot_tab = splits["train"].groupby("slot")["label_id"].apply(lambda s: (np.bincount(s, minlength=K) + 0.5) / (len(s) + 2))
    lp_slot = pd.Series([np.log2(slot_tab[s][y]) for s, y in zip(te.loc[ids, "slot"], te.loc[ids, "label_id"])], index=ids)
    logp["slot"] = lp_slot
    contrasts = {
        "question given slot  [CE(slot) - CE(q_slot)]": ("q_slot", "slot"),
        "stimulus given question  [CE(q) - CE(sq)]": ("sq", "q"),
        "stimulus given question+slot  [CE(q_slot) - CE(sq_slot)]": ("sq_slot", "q_slot"),
        "matched vs mismatched stimulus  [CE(shufs_q_slot) - CE(sq_slot)]": ("sq_slot", "shufs_q_slot"),
        "stimulus given slot (no question)  [CE(slot) - CE(s_slot)]": ("s_slot", "slot"),
        "slot given question  [CE(q) - CE(q_slot)]": ("q_slot", "q"),
    }
    crow = []
    for name, (a, b) in contrasts.items():
        if a in logp and b in logp:
            diff = (logp[a].loc[ids] - logp[b].loc[ids]).to_numpy()
            m, lo, hi, _ = cluster_bootstrap_mean(diff, groups, n_boot=1000)
            crow.append({"contrast": name, "bits": float(m), "ci_lo": float(lo), "ci_hi": float(hi),
                         "% of H(Y)": 100 * float(m) / H})
    contr = pd.DataFrame(crow)
    contr.to_csv(TABLES / "ablation_information_contrasts.csv", index=False)

    tests = {}
    y_ids = te.loc[ids, "label_id"].to_numpy()
    for a, b in [("sq_slot", "q_slot"), ("sq", "q"), ("sq_slot", "shufs_q_slot"), ("q_slot", "q")]:
        if a in preds and b in preds:
            tests[f"{a} vs {b}"] = mcnemar_test(y_ids, preds[a].loc[ids].to_numpy(), preds[b].loc[ids].to_numpy())

    # --- pointwise stimulus gain
    gain = None
    if "sq_slot" in logp and "q_slot" in logp:
        gain = te.loc[ids, ["qid", "subject_code", "slot", "label", "is_canonical"]].copy()
        gain["pvi_gain_slot"] = (logp["sq_slot"] - logp["q_slot"]).loc[ids].to_numpy()
        if "sq" in logp and "q" in logp:
            gain["pvi_gain_noslot"] = (logp["sq"] - logp["q"]).loc[ids].to_numpy()
        gain.to_csv(TABLES / "pointwise_stimulus_gain.csv")

    save_json({"H_Y_bits": H, "mcnemar": tests, "summary": summ.reset_index().to_dict(orient="records"),
               "contrasts": crow}, TABLES / "ablation_results.json")

    # --- figures
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    d = summ.reset_index()
    y = np.arange(len(d))
    for ax, col, sd, xl in [(axes[0], "macro_f1", "macro_f1_sd", "macro-F1 (mean ± SD over seeds)"),
                            (axes[1], "v_info_bits", "v_info_sd", "V-information I(X->Y) in bits")]:
        ax.barh(y, d[col], color=[COLORS[s] for s in d["setting"]], height=0.6)
        ax.errorbar(d[col], y, xerr=d[sd].fillna(0), fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
        for i, v in enumerate(d[col]):
            ax.text(v, i, f"  {v:.3f}", va="center", fontsize=8.5, color=TEXT_2)
        ax.set_yticks(y)
        ax.set_yticklabels([SETTING_DESCRIPTIONS[s] for s in d["setting"]] if ax is axes[0] else [""] * len(d))
        ax.invert_yaxis()
        ax.set_xlabel(xl)
        ax.set_xlim(max(0, d[col].min() - 0.15 * d[col].max()), d[col].max() * 1.08)
        ax.grid(axis="y", visible=False)
    axes[1].axvline(H, color=MUTED, lw=1)
    axes[1].text(H, -0.6, f" H(Y)={H:.2f}", fontsize=8, color=TEXT_2)
    axes[0].set_title("BanglaBERT input ablation (test split)")
    savefig(fig, FIGS / "ablation_settings.png")

    if len(contr):
        fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(contr) + 1.3))
        yy = np.arange(len(contr))
        v = contr["bits"].values
        cols = [CATEGORICAL[2] if "stimulus" in c.split("[")[0] else GRAY for c in contr["contrast"]]
        ax.barh(yy, v, color=cols, height=0.55)
        ax.errorbar(v, yy, xerr=[v - contr["ci_lo"], contr["ci_hi"] - v], fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
        for i, val in enumerate(v):
            ax.text(max(val, 0), i, f"  {val:+.3f} bits", va="center", fontsize=8.5, color=TEXT_2)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_yticks(yy)
        ax.set_yticklabels([c.split("  [")[0] for c in contr["contrast"]])
        ax.invert_yaxis()
        ax.set_xlabel("conditional V-information gain (bits, 95% cluster-bootstrap CI)")
        ax.set_title("How much does each input add, given the others?")
        ax.grid(axis="y", visible=False)
        savefig(fig, FIGS / "ablation_information_contrasts.png")

    if gain is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
        data = [gain.loc[gain["slot"] == s, "pvi_gain_slot"].values for s in SLOTS]
        axes[0].boxplot(data, labels=SLOTS, showfliers=False, widths=0.5, patch_artist=True,
                        boxprops=dict(facecolor=CATEGORICAL[2], edgecolor=CATEGORICAL[2]), medianprops=dict(color="white"))
        axes[0].axhline(0, color=MUTED, lw=1)
        axes[0].set_title("Pointwise stimulus gain by slot")
        axes[0].set_ylabel("log2 p(y | S,Q,slot) - log2 p(y | Q,slot)")
        sub = [s for s in SUBJECT_ORDER if s in set(gain["subject_code"])]
        ms = []
        for s in sub:
            g = gain[gain["subject_code"] == s]
            m, lo, hi, _ = cluster_bootstrap_mean(g["pvi_gain_slot"].to_numpy(), g["qid"].to_numpy(), n_boot=500)
            ms.append((m, lo, hi))
        ms = np.array(ms)
        axes[1].bar(sub, ms[:, 0], color=CATEGORICAL[2], width=0.6)
        axes[1].errorbar(range(len(sub)), ms[:, 0], yerr=[ms[:, 0] - ms[:, 1], ms[:, 2] - ms[:, 0]], fmt="none", ecolor=TEXT, capsize=3)
        axes[1].axhline(0, color=MUTED, lw=1)
        axes[1].set_title("Mean pointwise stimulus gain by subject (bits)")
        for a in axes:
            a.grid(axis="x", visible=False)
        savefig(fig, FIGS / "pointwise_stimulus_gain.png")
    log.info(f"ablation summary:\n{summ.round(4)}\ncontrasts:\n{contr.round(4)}\nmcnemar: {tests}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    run(ap.parse_args().report_only)
