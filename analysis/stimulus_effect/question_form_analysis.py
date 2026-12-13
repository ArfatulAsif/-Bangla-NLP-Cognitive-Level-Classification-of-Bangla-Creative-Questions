"""Q: "Is the cognitive level just a function of the question form (কে? কেন? ব্যাখ্যা করো ...)?"

Method: held-out information (lookup-table V-information). For each factor X
we estimate P(level | X) on the training split and measure the test-set
cross-entropy H(Y|X); the information X carries about the level is
I(X;Y) = H(Y) - H(Y|X) bits, reported as % of the label entropy H(Y).
Computed (a) over all items and (b) only over the slots whose level actually
varies (খ and গ), where the slot itself carries no information.

    python -m analysis.stimulus_effect.question_form_analysis
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.stimulus_effect.common import (FIGS, TABLES, K, cluster_bootstrap_mean, cramers_v, ensure_out,
                                             entropy_bits, heldout_conditional_entropy, load_data)
from preprocessing.question_cues import GLOSS
from utils.constants import LABELS
from utils.io import get_logger, save_json
from utils.plot_style import CATEGORICAL, GRAY, HIGHLIGHT, LEVEL_COLORS, MUTED, SEQ_CMAP, TEXT, TEXT_2, savefig

log = get_logger("qform")

FACTORS = {
    "slot": ["slot"],
    "question type (cue)": ["q_type"],
    "interrogative word": ["q_interrogative"],
    "directive verb": ["q_directive"],
    "refers to stimulus": ["q_refers_stimulus"],
    "subject": ["subject_code"],
    "class level": ["class_level"],
    "source type": ["source_type"],
    "question type + refers to stimulus": ["q_type", "q_refers_stimulus"],
    "slot + question type": ["slot", "q_type"],
    "slot + question type + refers to stimulus": ["slot", "q_type", "q_refers_stimulus"],
    "slot + question type + subject": ["slot", "q_type", "subject_code"],
}


def keys(df, cols):
    return list(zip(*[df[c].astype(str) for c in cols]))


def info_table(tr, te, label: str) -> pd.DataFrame:
    ytr, yte = tr["label_id"].to_numpy(), te["label_id"].to_numpy()
    H = entropy_bits(np.bincount(ytr, minlength=K) / len(ytr))
    base = heldout_conditional_entropy([0] * len(tr), ytr, [0] * len(te), yte)
    rows = []
    for name, cols in FACTORS.items():
        ce = heldout_conditional_entropy(keys(tr, cols), ytr, keys(te, cols), yte)
        gain = base - ce
        m, lo, hi, _ = cluster_bootstrap_mean(gain, te["qid"].to_numpy(), n_boot=500)
        # majority-rule accuracy of the factor
        tab = {}
        for k, y in zip(keys(tr, cols), ytr):
            tab.setdefault(k, np.zeros(K))[y] += 1
        fallback = int(np.bincount(ytr).argmax())
        pred = [int(tab[k].argmax()) if k in tab else fallback for k in keys(te, cols)]
        rows.append({"subset": label, "factor": name, "H(Y) bits": float(base.mean()), "H(Y|X) bits": float(ce.mean()),
                     "I(X;Y) bits": float(m), "ci_lo": float(lo), "ci_hi": float(hi),
                     "% of H(Y) explained": 100 * float(m) / float(base.mean()),
                     "majority-rule accuracy": float(np.mean(np.array(pred) == yte))})
    return pd.DataFrame(rows)


def plot_info(df: pd.DataFrame, title: str, path):
    d = df.sort_values("% of H(Y) explained")
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(d) + 1.2))
    y = np.arange(len(d))
    colors = [HIGHLIGHT if "slot" not in f else MUTED for f in d["factor"]]
    v = d["% of H(Y) explained"].values
    H = d["H(Y) bits"].iloc[0]
    lo, hi = 100 * d["ci_lo"].values / H, 100 * d["ci_hi"].values / H
    ax.barh(y, v, color=colors, height=0.6)
    ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
    for i, val in enumerate(v):
        ax.text(max(val, 0) + 1, i, f"{val:.1f}%", va="center", fontsize=8.5, color=TEXT_2)
    ax.set_yticks(y)
    ax.set_yticklabels(d["factor"])
    ax.set_xlim(0, 105)
    ax.set_xlabel("% of label entropy explained on held-out test items (95% CI)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    savefig(fig, path)


def run():
    ensure_out()
    sp = load_data()
    tr = pd.concat([sp["train"], sp["val"]])
    te = sp["test"]
    t_all = info_table(tr, te, "all items")
    var = lambda d: d[d["slot"].isin(["kha", "ga"])]  # noqa: E731
    t_var = info_table(var(tr), var(te), "kha + ga items")
    t_ga = info_table(tr[tr["slot"] == "ga"], te[te["slot"] == "ga"], "ga items")
    res = pd.concat([t_all, t_var, t_ga])
    res.to_csv(TABLES / "question_form_information.csv", index=False)
    plot_info(t_all, "What carries information about the Bloom level? (all items)", FIGS / "qform_information_all.png")
    plot_info(t_var.assign(**{"% of H(Y) explained": t_var["% of H(Y) explained"]}),
              "...within the slots where the level varies (kha + ga)", FIGS / "qform_information_kha_ga.png")

    # Level distribution of the most frequent question types, split by slot
    alld = pd.concat([tr, te])
    top = alld["q_type"].value_counts().index[:12]
    ga = alld[alld["slot"] == "ga"]
    rows = []
    for qt in top:
        for slot in ["kha", "ga"]:
            d = alld[(alld["q_type"] == qt) & (alld["slot"] == slot)]
            if len(d) >= 15:
                rows.append({"q_type": qt, "gloss": GLOSS.get(qt, qt), "slot": slot, "n": len(d),
                             **{l: 100 * (d["label"] == l).mean() for l in LABELS}})
    qs = pd.DataFrame(rows)
    qs.to_csv(TABLES / "question_type_level_by_slot.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=False)
    for ax, slot in zip(axes, ["kha", "ga"]):
        d = qs[qs["slot"] == slot].sort_values("n", ascending=True)
        left = np.zeros(len(d))
        for l in LABELS:
            ax.barh([f"{g} (n={n})" for g, n in zip(d["gloss"], d["n"])], d[l].values, left=left,
                    color=LEVEL_COLORS[l], label=l, height=0.62, edgecolor="white", linewidth=1.2)
            left += d[l].values
        ax.set_xlim(0, 100)
        ax.set_title(f"Level by question type within slot {slot}")
        ax.set_xlabel("% of items")
        ax.grid(axis="y", visible=False)
    axes[1].legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.25))
    savefig(fig, FIGS / "qtype_level_within_slot.png")

    # The "explain" paradox: same command verb, different level -> what decides?
    ex = ga[ga["q_type"] == "explain"]
    paradox = ex.groupby(["subject_code", "q_refers_stimulus"])["label"].value_counts(normalize=True).unstack().fillna(0).mul(100)
    paradox["n"] = ex.groupby(["subject_code", "q_refers_stimulus"]).size()
    paradox.reset_index().to_csv(TABLES / "explain_paradox_ga.csv", index=False)

    stats = {"cramers_v_qtype_label": cramers_v(alld["q_type"], alld["label"]),
             "cramers_v_slot_label": cramers_v(alld["slot"], alld["label"]),
             "cramers_v_qtype_label_ga": cramers_v(ga["q_type"], ga["label"]),
             "cramers_v_refers_label_ga": cramers_v(ga["q_refers_stimulus"], ga["label"]),
             "H_Y_bits": float(t_all["H(Y) bits"].iloc[0])}
    save_json(stats, TABLES / "question_form_stats.json")
    log.info(f"question-form analysis done: {stats}")
    return res, stats


if __name__ == "__main__":
    run()
