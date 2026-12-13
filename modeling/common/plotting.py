"""Standard figures generated automatically for every model report."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from utils.constants import LABELS, SETTING_DESCRIPTIONS, SUBJECT_ORDER
from utils.plot_style import (CATEGORICAL, GRAY, HIGHLIGHT, LEVEL_COLORS, MUTED, SEQ_CMAP, SUBJECT_COLORS, TEXT,
                              TEXT_2, savefig)

SETTING_COLORS = {"q": CATEGORICAL[0], "q_slot": CATEGORICAL[1], "sq": CATEGORICAL[2], "sq_slot": CATEGORICAL[3],
                  "s_slot": CATEGORICAL[4], "shufs_q_slot": CATEGORICAL[5], "s": CATEGORICAL[6], "shufs_q": CATEGORICAL[7],
                  "slot": GRAY}


def confusion(y, p, title: str, path: Path) -> Path:
    cm = confusion_matrix(y, p, labels=range(len(LABELS)))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))
    for ax, mat, fmt, sub in [(axes[0], cm, "{:,}", "counts"), (axes[1], cmn * 100, "{:.1f}", "row %")]:
        ax.imshow(mat, cmap=SEQ_CMAP, vmin=0, vmax=mat.max() if mat.max() > 0 else 1)
        ax.set_xticks(range(len(LABELS))); ax.set_xticklabels(LABELS)
        ax.set_yticks(range(len(LABELS))); ax.set_yticklabels(LABELS)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.grid(False)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                ax.text(j, i, fmt.format(int(v) if sub == "counts" else v), ha="center", va="center", fontsize=8.5,
                        color="white" if v > 0.55 * mat.max() else TEXT)
        ax.set_title(sub, fontsize=10, color=TEXT_2)
    fig.suptitle(title, x=0.02, ha="left", fontsize=11.5, fontweight="semibold")
    fig.tight_layout()
    return savefig(fig, path)


def per_class_bars(metrics: dict, title: str, path: Path) -> Path:
    pc = metrics["per_class"]
    x = np.arange(len(LABELS))
    w = 0.26
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    for j, (k, c) in enumerate([("precision", CATEGORICAL[0]), ("recall", CATEGORICAL[1]), ("f1", CATEGORICAL[2])]):
        ax.bar(x + (j - 1) * w, [pc[l][k] for l in LABELS], width=w - 0.03, color=c, label=k)
    ax.set_xticks(x); ax.set_xticklabels(LABELS)
    lo = min(min(pc[l][k] for l in LABELS for k in ("precision", "recall", "f1")), 0.9)
    ax.set_ylim(max(0, lo - 0.05), 1.0)
    ax.set_title(title)
    ax.legend(ncol=3, loc="lower right")
    ax.grid(axis="x", visible=False)
    return savefig(fig, path)


def training_curves(history: list[dict], title: str, path: Path) -> Path | None:
    if not history:
        return None
    h = pd.DataFrame(history)
    if "param" in h:  # classical models: validation curve over a hyper-parameter grid
        fig, ax = plt.subplots(figsize=(6, 3.1))
        for key, g in h.groupby("group") if "group" in h else [("", h)]:
            g = g.sort_values("param")
            ax.plot(g["param"], g["val_macro_f1"], marker="o", label=str(key) if key != "" else None)
        b = h["val_macro_f1"].idxmax()
        ax.scatter([h.loc[b, "param"]], [h.loc[b, "val_macro_f1"]], s=90, facecolors="none", edgecolors=TEXT, zorder=5)
        ax.set_xscale("log")
        ax.set_xlabel(str(h["param_name"].iloc[0]) if "param_name" in h else "hyper-parameter")
        ax.set_ylabel("validation macro-F1")
        if "group" in h:
            ax.legend(title=str(h["group_name"].iloc[0]) if "group_name" in h else None)
        ax.set_title(title.replace("training curves", "validation curve"))
        return savefig(fig, path)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1))
    if "train_loss" in h:
        axes[0].plot(h["epoch"], h["train_loss"], color=CATEGORICAL[0], marker="o", label="train")
    if "val_loss" in h:
        axes[0].plot(h["epoch"], h["val_loss"], color=CATEGORICAL[1], marker="o", label="validation")
    axes[0].set_title("Loss"); axes[0].set_xlabel("epoch"); axes[0].legend()
    for col, c, lab in [("val_accuracy", CATEGORICAL[2], "val accuracy"), ("val_macro_f1", CATEGORICAL[0], "val macro-F1")]:
        if col in h:
            axes[1].plot(h["epoch"], h[col], color=c, marker="o", label=lab)
    if "val_macro_f1" in h:
        b = h["val_macro_f1"].idxmax()
        axes[1].scatter([h.loc[b, "epoch"]], [h.loc[b, "val_macro_f1"]], s=90, facecolors="none", edgecolors=TEXT, zorder=5)
        axes[1].annotate("best", (h.loc[b, "epoch"], h.loc[b, "val_macro_f1"]), textcoords="offset points", xytext=(6, -12), fontsize=8, color=TEXT_2)
    axes[1].set_title("Validation metrics"); axes[1].set_xlabel("epoch"); axes[1].legend(loc="lower right")
    for a in axes:
        a.set_xticks(h["epoch"])
    fig.suptitle(title, x=0.02, ha="left", fontsize=11.5, fontweight="semibold")
    fig.tight_layout()
    return savefig(fig, path)


def reliability(y, proba, title: str, path: Path, n_bins: int = 10) -> Path:
    conf, pred = proba.max(1), proba.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    xs, ys, ns = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 5:
            xs.append(conf[m].mean()); ys.append((pred[m] == y[m]).mean()); ns.append(m.sum())
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1)
    ax.plot(xs, ys, color=HIGHLIGHT, marker="o")
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    ax.set_title(title)
    return savefig(fig, path)


def settings_comparison(df: pd.DataFrame, title: str, path: Path, metric: str = "macro_f1") -> Path:
    """Horizontal bars of one metric per setting with bootstrap CI whiskers."""
    d = df.copy()
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(d) + 1.3))
    y = np.arange(len(d))
    vals = d[metric].values
    ax.barh(y, vals, color=[SETTING_COLORS.get(s, HIGHLIGHT) for s in d["setting"]], height=0.55)
    if f"{metric}_ci_lo" in d:
        ax.errorbar(vals, y, xerr=[vals - d[f"{metric}_ci_lo"].values, d[f"{metric}_ci_hi"].values - vals],
                    fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
    for i, v in enumerate(vals):
        ax.text(v, i, f"  {v:.3f}", va="center", fontsize=9, color=TEXT_2)
    ax.set_yticks(y)
    ax.set_yticklabels([SETTING_DESCRIPTIONS.get(s, s) for s in d["setting"]])
    ax.invert_yaxis()
    lo = max(0, np.nanmin(vals) - 0.1)
    ax.set_xlim(lo, 1.03)
    ax.set_xlabel(metric.replace("_", " "))
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    return savefig(fig, path)


def per_subject_bars(df: pd.DataFrame, value_cols: list[str], labels: list[str], title: str, path: Path,
                     colors: list[str] | None = None, ylabel: str = "macro-F1") -> Path:
    """Grouped bars: one group per subject, one bar per value column."""
    subj = [s for s in SUBJECT_ORDER + ["ALL"] if s in set(df["subject"])]
    d = df.set_index("subject").loc[subj]
    x = np.arange(len(subj))
    k = len(value_cols)
    w = 0.8 / k
    colors = colors or CATEGORICAL
    fig, ax = plt.subplots(figsize=(max(7, 1.0 * len(subj) + 2), 3.4))
    for j, (c, lab) in enumerate(zip(value_cols, labels)):
        ax.bar(x + (j - (k - 1) / 2) * w, d[c].values, width=w - 0.03, color=colors[j % len(colors)], label=lab)
    ax.set_xticks(x); ax.set_xticklabels(subj)
    vals = d[value_cols].values.astype(float)
    ax.set_ylim(max(0, np.nanmin(vals) - 0.1), 1.02)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(ncol=min(k, 4), loc="lower right", fontsize=8)
    ax.grid(axis="x", visible=False)
    return savefig(fig, path)
