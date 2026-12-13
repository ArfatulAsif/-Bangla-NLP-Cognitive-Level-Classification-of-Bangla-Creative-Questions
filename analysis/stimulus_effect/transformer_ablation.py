"""RQ3 with the strongest Bangla encoder: does adding the Uddipok change what
BanglaBERT can predict, and is the gain due to the *matching* stimulus?

Input ablations (BanglaBERT, identical hyper-parameters). Default plan, which reuses the
four m06 runs and trains only the placebo:

    q, q_slot, sq, sq_slot        main settings            (seed 42, cached from m06)
    shufs_q_slot                  mismatched-stimulus ctrl (seed 42, the only new run)

`--full` adds seeds 43 and 44 for every main setting and the placebo, plus the s_slot
(stimulus-only) and shufs_q controls: 13 extra BanglaBERT runs, about 5-6 h on an RTX 3050.

Quantities (all on the test split, cluster-bootstrap CIs over creative questions):
* V-information  I_V(X -> Y) = H(Y) - CE(X)  in bits (Xu et al. 2020)
* conditional stimulus information
      I_V(S -> Y | Q)        = CE(q) - CE(sq)
      I_V(S -> Y | Q, slot)  = CE(q_slot) - CE(sq_slot)
      matched-stimulus info  = CE(shufs_q_slot) - CE(sq_slot)
* pointwise V-information (PVI) gain per item:  log2 p_sq_slot(y|x) - log2 p_q_slot(y|x)
* exact McNemar tests on seed-ensembled predictions

    python -m analysis.stimulus_effect.transformer_ablation [--report-only] [--full]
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
PLAN = {"q": [42], "q_slot": [42], "sq": [42], "sq_slot": [42], "shufs_q_slot": [42]}
PLAN_FULL = {"q": [42, 43, 44], "q_slot": [42, 43, 44], "sq": [42, 43, 44], "sq_slot": [42, 43, 44],
             "shufs_q_slot": [42, 43, 44], "s_slot": [42], "shufs_q": [42]}
ORDER = ["q", "shufs_q", "sq", "s_slot", "q_slot", "shufs_q_slot", "sq_slot"]
COLORS = {"q": CATEGORICAL[0], "q_slot": CATEGORICAL[1], "sq": CATEGORICAL[2], "sq_slot": CATEGORICAL[3],
          "s_slot": CATEGORICAL[4], "shufs_q_slot": CATEGORICAL[5], "shufs_q": CATEGORICAL[7]}


def fit_temperature(val_p: np.ndarray, val_y: np.ndarray) -> float:
    """Temperature scaling (Guo et al. 2017): the T > 0 minimising validation NLL of softmax(log p / T).

    Single fine-tuning runs differ in how over-confident they are (each keeps its best-F1 epoch), and
    cross-entropy differences between runs then measure calibration rather than information. Fitting one
    temperature per run on the validation split removes that difference before CE is compared."""
    from scipy.optimize import minimize_scalar
    lg = np.log(np.clip(val_p, 1e-9, 1))

    def nll(log_t):
        z = lg / np.exp(log_t)
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -lp[np.arange(len(val_y)), val_y].mean()

    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def apply_temperature(p: np.ndarray, t: float) -> np.ndarray:
    z = np.log(np.clip(p, 1e-9, 1)) / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def run(report_only: bool = False, full: bool = False):
    ensure_out()
    splits = {s: load_split(s) for s in ("train", "val", "test")}
    te = splits["test"].set_index("item_id")
    ytr = splits["train"]["label_id"].to_numpy()
    H = entropy_bits(np.bincount(ytr, minlength=K) / len(ytr))
    cfg = SuiteConfig(model_key=MODEL_KEY, display_name="BanglaBERT", report_only=report_only)
    va = splits["val"].set_index("item_id")
    logp, logp_raw, rows, preds = {}, {}, [], {}
    for setting, seeds in (PLAN_FULL if full else PLAN).items():
        lp_seeds, lpr_seeds, pr_seeds = [], [], []
        for seed in seeds:
            res = run_unit(cfg, make_classifier, "combined", "ALL", setting, seed, splits)
            if res is None:
                continue
            d = te.loc[res["test_ids"]]
            y = d["label_id"].to_numpy()
            p_raw = np.clip(res["proba"], 1e-9, 1)
            T = fit_temperature(np.asarray(res["val_proba"]), va.loc[res["val_ids"], "label_id"].to_numpy())
            p = apply_temperature(p_raw, T)
            lp = np.log2(p[np.arange(len(y)), y])
            lp_raw = np.log2(p_raw[np.arange(len(y)), y])
            pred = p.argmax(1)
            canon = np.array([LABEL2ID[SLOT_CANONICAL_LABEL[s]] for s in d["slot"]])
            nc = y != canon
            rows.append({"setting": setting, "seed": seed, "accuracy": float((pred == y).mean()),
                         "macro_f1": float(f1_score(y, pred, average="macro")), "temperature": T,
                         "ce_bits": float(-lp.mean()), "ce_bits_raw": float(-lp_raw.mean()),
                         "v_info_bits": float(H + lp.mean()), "v_info_bits_raw": float(H + lp_raw.mean()),
                         "noncanonical_accuracy": float((pred[nc] == y[nc]).mean())})
            lp_seeds.append(pd.Series(lp, index=res["test_ids"]))
            lpr_seeds.append(pd.Series(lp_raw, index=res["test_ids"]))
            pr_seeds.append(pd.DataFrame(p, index=res["test_ids"]))
        if lp_seeds:
            logp[setting] = pd.concat(lp_seeds, axis=1).mean(1)
            logp_raw[setting] = pd.concat(lpr_seeds, axis=1).mean(1)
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
                                           v_info_bits_raw=("v_info_bits_raw", "mean"), temperature=("temperature", "mean"),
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
    logp_raw["slot"] = lp_slot
    contrasts = {
        "question given slot  [CE(slot) - CE(q_slot)]": ("q_slot", "slot"),
        "stimulus given question  [CE(q) - CE(sq)]": ("sq", "q"),
        "stimulus given question+slot  [CE(q_slot) - CE(sq_slot)]": ("sq_slot", "q_slot"),
        "matched vs mismatched stimulus  [CE(shufs_q_slot) - CE(sq_slot)]": ("sq_slot", "shufs_q_slot"),
        "stimulus given slot (no question)  [CE(slot) - CE(s_slot)]": ("s_slot", "slot"),
        "slot given question  [CE(q) - CE(q_slot)]": ("q_slot", "q"),
    }
    def contrast_table(lps):
        out = []
        for name, (a, b) in contrasts.items():
            if a in lps and b in lps:
                diff = (lps[a].loc[ids] - lps[b].loc[ids]).to_numpy()
                m, lo, hi, _ = cluster_bootstrap_mean(diff, groups, n_boot=1000)
                out.append({"contrast": name, "bits": float(m), "ci_lo": float(lo), "ci_hi": float(hi),
                            "% of H(Y)": 100 * float(m) / H})
        return out

    crow = contrast_table(logp)            # primary: temperature-scaled
    crow_raw = contrast_table(logp_raw)    # secondary: raw probabilities
    contr = pd.DataFrame(crow)
    contr.to_csv(TABLES / "ablation_information_contrasts.csv", index=False)
    pd.DataFrame(crow_raw).to_csv(TABLES / "ablation_information_contrasts_raw.csv", index=False)

    tests, tests_nc = {}, {}
    y_ids = te.loc[ids, "label_id"].to_numpy()
    nc_mask = (te.loc[ids, "is_canonical"] == 0).to_numpy()
    for a, b in [("sq_slot", "q_slot"), ("sq", "q"), ("sq_slot", "shufs_q_slot"), ("q_slot", "q")]:
        if a in preds and b in preds:
            pa, pb = preds[a].loc[ids].to_numpy(), preds[b].loc[ids].to_numpy()
            tests[f"{a} vs {b}"] = mcnemar_test(y_ids, pa, pb)
            tests_nc[f"{a} vs {b}"] = mcnemar_test(y_ids[nc_mask], pa[nc_mask], pb[nc_mask])

    # --- pointwise stimulus gain
    gain = None
    if "sq_slot" in logp and "q_slot" in logp:
        gain = te.loc[ids, ["qid", "subject_code", "slot", "label", "is_canonical"]].copy()
        gain["pvi_gain_slot"] = (logp["sq_slot"] - logp["q_slot"]).loc[ids].to_numpy()
        if "sq" in logp and "q" in logp:
            gain["pvi_gain_noslot"] = (logp["sq"] - logp["q"]).loc[ids].to_numpy()
        gain.to_csv(TABLES / "pointwise_stimulus_gain.csv")

    save_json({"H_Y_bits": H, "mcnemar": tests, "mcnemar_noncanonical": tests_nc,
               "summary": summ.reset_index().to_dict(orient="records"), "contrasts": crow, "contrasts_raw": crow_raw,
               "calibration": "per-run temperature scaling fitted on the validation split"},
              TABLES / "ablation_results.json")

    # --- figures
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    d = summ.reset_index()
    y = np.arange(len(d))
    multi = bool((d["n_seeds"] > 1).any())
    for ax, col, sd, xl in [(axes[0], "macro_f1", "macro_f1_sd", "macro-F1 (mean ± SD over seeds)" if multi else "macro-F1"),
                            (axes[1], "v_info_bits", "v_info_sd", "V-information I(X->Y), bits (temperature-scaled)")]:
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
        span = float(contr["ci_hi"].max() - min(contr["ci_lo"].min(), 0))
        for i, val in enumerate(v):  # label to the right of the CI whisker, never on top of it
            ax.text(max(contr["ci_hi"].iloc[i], 0) + 0.02 * span, i, f"{val:+.3f} bits", va="center", fontsize=8.5,
                    color=TEXT_2)
        ax.set_xlim(right=float(contr["ci_hi"].max()) + 0.22 * span)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_yticks(yy)
        ax.set_yticklabels([c.split("  [")[0] for c in contr["contrast"]])
        ax.invert_yaxis()
        ax.set_xlabel("conditional V-information gain (bits, temperature-scaled; 95% cluster-bootstrap CI)")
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
    ap.add_argument("--full", action="store_true", help="seed-replicated plan with extra controls (13 extra runs)")
    a = ap.parse_args()
    run(a.report_only, a.full)
