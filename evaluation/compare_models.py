"""Cross-model comparison: leaderboard, per-subject table, significance tests, LOSO.

Reads every ``modeling/m*/report/`` produced by ``run_suite`` and writes
``evaluation/report/MODEL_COMPARISON.md`` with figures.

Statistics
----------
* 95% CIs: cluster bootstrap over creative questions (sub-questions of one
  stimulus are not independent).
* Paired tests against the best model: exact McNemar on the identical test
  items + cluster-bootstrap CI of the macro-F1 difference.
* Holm-Bonferroni correction across the family of comparisons.

Run:  python -m evaluation.compare_models
"""
from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modeling.common.metrics import core_metrics, mcnemar_test
from utils.constants import LABEL2ID, LABELS, SUBJECT_ORDER
from utils.io import get_logger, md_table, save_json
from utils.paths import EVALUATION_REPORT_DIR, MODELING_DIR, ensure_dir, rel
from utils.plot_style import (CATEGORICAL, GRAY, MUTED, SEQ_CMAP, TEXT, TEXT_2, apply_style,
                              savefig)

log = get_logger("compare")
apply_style()

FIG = EVALUATION_REPORT_DIR / "figures"
HEADLINE_SETTINGS = ["q", "sq_slot"]  # question-only vs full information
SETTING_LABEL = {"slot": "slot only", "q": "question only", "q_slot": "question + slot",
                 "sq": "stimulus + question", "sq_slot": "stimulus + question + slot"}
FAMILY = {
    "m01": "Rule-based", "m02": "Classical ML", "m03": "Classical ML", "m04": "RNN", "m05": "RNN",
    "m06": "Transformer", "m07": "Transformer", "m08": "Transformer", "m09": "Transformer",
    "m10": "Hybrid", "m11": "Proposed",
}


# ----------------------------------------------------------------------------- loading
def discover(report_dirname: str = "report") -> list[dict]:
    out = []
    for d in sorted(MODELING_DIR.glob("m[0-9][0-9]_*")):
        rep = d / report_dirname
        summ = rep / "summary.json"
        if not summ.exists():
            continue
        s = json.loads(summ.read_text(encoding="utf-8"))
        out.append({"key": d.name, "short": d.name[:3], "name": s.get("display_name", d.name),
                    "dir": rep, "summary": s})
    return out


def _read(path):
    return pd.read_csv(path) if path.exists() else None


def leaderboard(models: list[dict]) -> pd.DataFrame:
    rows = []
    for m in models:
        df = _read(m["dir"] / "results_combined.csv")
        if df is None:
            continue
        df = df.groupby("setting", as_index=False).mean(numeric_only=True)
        for _, r in df.iterrows():
            rows.append({"model": m["name"], "key": m["key"], "family": FAMILY.get(m["short"], ""),
                         "setting": r["setting"], **{k: r[k] for k in r.index if k not in ("setting", "seed")}})
    return pd.DataFrame(rows)


def load_predictions(m: dict, setting: str) -> pd.DataFrame | None:
    p = m["dir"] / "predictions" / f"combined_{setting}.csv"
    return pd.read_csv(p) if p.exists() else None


# ----------------------------------------------------------------------------- statistics
def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def paired_bootstrap_diff(y, pa, pb, groups, n_boot=1000, seed=0):
    """CI of macro-F1(a) - macro-F1(b), resampling creative questions."""
    y, pa, pb, groups = map(np.asarray, (y, pa, pb, groups))
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by_g = [np.where(inv == g)[0] for g in range(len(uniq))]
    rng = np.random.RandomState(seed)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([idx_by_g[g] for g in rng.randint(0, len(uniq), len(uniq))])
        diffs.append(core_metrics(y[idx], pa[idx])["macro_f1"] - core_metrics(y[idx], pb[idx])["macro_f1"])
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def significance(models: list[dict], lb: pd.DataFrame, setting: str) -> pd.DataFrame:
    sub = lb[lb.setting == setting].sort_values("macro_f1", ascending=False)
    if sub.empty:
        return pd.DataFrame()
    best_key = sub.iloc[0]["key"]
    best = next(m for m in models if m["key"] == best_key)
    pb = load_predictions(best, setting)
    rows = []
    for _, r in sub.iloc[1:].iterrows():
        m = next(mm for mm in models if mm["key"] == r["key"])
        po = load_predictions(m, setting)
        if pb is None or po is None:
            continue
        j = pb.merge(po[["item_id", "pred"]], on="item_id", suffixes=("_a", "_b"))
        # saved predictions hold label strings ("C1".."C4"); the F1 helper scores integer classes 0..3
        for c in ("true", "pred_a", "pred_b"):
            if j[c].dtype == object:
                j[c] = j[c].map(LABEL2ID)
        mc = mcnemar_test(j["true"], j["pred_a"], j["pred_b"])
        lo, hi = paired_bootstrap_diff(j["true"], j["pred_a"], j["pred_b"], j["qid"])
        rows.append({"best": best["name"], "vs": m["name"], "n": len(j),
                     "delta_macro_f1": float(core_metrics(j["true"].values, j["pred_a"].values)["macro_f1"]
                                             - core_metrics(j["true"].values, j["pred_b"].values)["macro_f1"]),
                     "delta_ci_lo": lo, "delta_ci_hi": hi,
                     "best_only_correct": mc["a_only_correct"], "other_only_correct": mc["b_only_correct"],
                     "mcnemar_p": mc["p_value"]})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["mcnemar_p"].tolist())
        out["significant"] = out["p_holm"] < 0.05
    return out


def per_subject_table(models: list[dict], setting: str) -> pd.DataFrame:
    rows = {}
    for m in models:
        df = _read(m["dir"] / "results_per_subject_eval.csv")
        if df is None or setting not in set(df.setting):
            continue
        d = df[df.setting == setting].groupby("subject")["macro_f1"].mean()
        rows[m["name"]] = d
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows).T
    return t[[s for s in SUBJECT_ORDER + ["ALL"] if s in t.columns]]


def subject_specific_vs_combined(models: list[dict]) -> pd.DataFrame:
    """Does a subject-specific model beat the combined model on its own subject?"""
    rows = []
    for m in models:
        trained = _read(m["dir"] / "results_per_subject_trained.csv")
        evald = _read(m["dir"] / "results_per_subject_eval.csv")
        if trained is None or evald is None:
            continue
        for setting in sorted(set(trained.setting)):
            t = trained[trained.setting == setting].groupby("subject")["macro_f1"].mean()
            e = evald[evald.setting == setting].groupby("subject")["macro_f1"].mean()
            for s in t.index:
                if s in e.index:
                    rows.append({"model": m["name"], "setting": setting, "subject": s,
                                 "subject_specific": t[s], "combined": e[s], "delta": t[s] - e[s]})
    return pd.DataFrame(rows)


def loso_table(models: list[dict]) -> pd.DataFrame:
    rows = []
    for m in models:
        df = _read(m["dir"] / "results_loso.csv")
        if df is None:
            continue
        for (setting, subj), g in df.groupby(["setting", "subject"]):
            rows.append({"model": m["name"], "setting": setting, "subject": subj,
                         "macro_f1": g["macro_f1"].mean(), "accuracy": g["accuracy"].mean(),
                         "n_test": int(g["n"].iloc[0])})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures
def fig_leaderboard(lb: pd.DataFrame, setting: str, path):
    d = lb[lb.setting == setting].sort_values("macro_f1")
    if d.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(d) + 1.2))
    y = np.arange(len(d))
    best = d["macro_f1"].max()
    colors = [CATEGORICAL[0] if v == best else MUTED for v in d["macro_f1"]]
    ax.barh(y, d["macro_f1"], height=0.62, color=colors, zorder=2)
    if "macro_f1_ci_lo" in d:
        f1 = d["macro_f1"].to_numpy(float)
        err = np.vstack([f1 - d["macro_f1_ci_lo"].to_numpy(float), d["macro_f1_ci_hi"].to_numpy(float) - f1])
        ax.errorbar(f1, y, xerr=np.nan_to_num(err).clip(min=0),
                    fmt="none", ecolor=TEXT_2, elinewidth=1, capsize=2.5, zorder=3)
    for yi, v in zip(y, d["macro_f1"]):
        ax.text(v + 0.002, yi, f"{v:.3f}", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(d["model"])
    lo = max(0.0, d["macro_f1"].min() - 0.05)
    ax.set_xlim(lo, min(1.0, best + 0.03))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Test macro-F1 (95% cluster-bootstrap CI)")
    ax.set_title(f"Model leaderboard - input: {SETTING_LABEL.get(setting, setting)}")
    return savefig(fig, path)


def fig_canonical_tradeoff(lb: pd.DataFrame, path):
    """Overall accuracy vs accuracy on the informative non-canonical items."""
    d = lb[lb.setting.isin(["q", "sq_slot", "slot", "q_slot", "sq"])].dropna(subset=["noncanonical_accuracy"])
    if d.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    markers = {"slot": "s", "q": "o", "q_slot": "D", "sq": "^", "sq_slot": "P"}
    fams = list(dict.fromkeys(d["family"]))
    fam_color = {f: CATEGORICAL[i % len(CATEGORICAL)] for i, f in enumerate(fams)}
    for _, r in d.iterrows():
        ax.scatter(r["accuracy"], r["noncanonical_accuracy"], s=46, marker=markers.get(r["setting"], "o"),
                   color=fam_color[r["family"]], edgecolor="white", linewidth=1.2, zorder=3)
    for f in fams:
        ax.scatter([], [], color=fam_color[f], label=f, s=40)
    for s, mk in markers.items():
        if s in set(d.setting):
            ax.scatter([], [], color=GRAY, marker=mk, label=SETTING_LABEL[s], s=40)
    ax.axvline(0.9621, color=GRAY, lw=1, ls="--", zorder=1)
    ax.text(0.9621, 0.98, " slot-only baseline", fontsize=8, color=TEXT_2,
            va="top", transform=ax.get_xaxis_transform())
    ax.set_xlabel("Overall test accuracy")
    ax.set_ylabel("Accuracy on non-canonical items")
    ax.set_title("Overall accuracy vs. the informative minority (non-canonical slot-level items)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    return savefig(fig, path)


def fig_heatmap(t: pd.DataFrame, title: str, path, vmin=None, fmt="{:.3f}"):
    if t.empty:
        return None
    fig, ax = plt.subplots(figsize=(1.0 * t.shape[1] + 3.2, 0.45 * t.shape[0] + 1.4))
    vals = t.values.astype(float)
    vmin = np.nanmin(vals) if vmin is None else vmin
    im = ax.imshow(vals, cmap=SEQ_CMAP, vmin=vmin, vmax=1.0, aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="white" if (v - vmin) / max(1e-9, 1 - vmin) > 0.55 else TEXT)
    ax.set_xticks(range(t.shape[1]))
    ax.set_xticklabels(t.columns)
    ax.set_yticks(range(t.shape[0]))
    ax.set_yticklabels(t.index)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    ax.set_title(title)
    return savefig(fig, path)


def fig_setting_gain(lb: pd.DataFrame, path):
    """Per model: macro-F1 under each input setting (dumbbell)."""
    order = ["q", "q_slot", "sq", "sq_slot"]
    d = lb[lb.setting.isin(order)]
    if d.empty:
        return None
    models = d.groupby("model")["macro_f1"].max().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(7.6, 0.45 * len(models) + 1.4))
    cols = {s: CATEGORICAL[i] for i, s in enumerate(order)}
    for i, mname in enumerate(models):
        r = d[d.model == mname].set_index("setting")["macro_f1"]
        xs = [r[s] for s in order if s in r]
        if xs:
            ax.plot([min(xs), max(xs)], [i, i], color=MUTED, lw=2, zorder=1)
        for s in order:
            if s in r:
                ax.scatter(r[s], i, color=cols[s], s=42, edgecolor="white", linewidth=1.2, zorder=3)
    for s in order:
        ax.scatter([], [], color=cols[s], label=SETTING_LABEL[s], s=40)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Test macro-F1")
    ax.set_title("What each input adds: macro-F1 by input setting")
    ax.legend(loc="upper left", fontsize=8, frameon=False)  # top-left is empty: every model scores > 0.91 with the slot
    return savefig(fig, path)


# ----------------------------------------------------------------------------- report
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-dir", default="report", help="report or report_quick")
    args = ap.parse_args(argv)
    ensure_dir(FIG)
    models = discover(args.report_dir)
    if not models:
        log.warning("no model reports found")
        return
    log.info("found %d model reports: %s", len(models), [m["key"] for m in models])
    lb = leaderboard(models)
    lb.to_csv(EVALUATION_REPORT_DIR / "leaderboard_all_settings.csv", index=False)

    figs = {}
    for s in ["q", "q_slot", "sq", "sq_slot", "slot"]:
        p = fig_leaderboard(lb, s, FIG / f"leaderboard_{s}.png")
        if p:
            figs[f"leaderboard_{s}"] = p
    figs["tradeoff"] = fig_canonical_tradeoff(lb, FIG / "noncanonical_tradeoff.png")
    figs["setting_gain"] = fig_setting_gain(lb, FIG / "setting_gain.png")

    sig = {s: significance(models, lb, s) for s in HEADLINE_SETTINGS}
    for s, t in sig.items():
        if len(t):
            t.to_csv(EVALUATION_REPORT_DIR / f"significance_{s}.csv", index=False)

    subj = {s: per_subject_table(models, s) for s in HEADLINE_SETTINGS}
    for s, t in subj.items():
        if len(t):
            t.to_csv(EVALUATION_REPORT_DIR / f"per_subject_macro_f1_{s}.csv")
            figs[f"subj_{s}"] = fig_heatmap(t, f"Per-subject macro-F1 (combined model, {SETTING_LABEL[s]})",
                                            FIG / f"per_subject_heatmap_{s}.png", vmin=max(0.5, np.nanmin(t.values)))
    ssc = subject_specific_vs_combined(models)
    if len(ssc):
        ssc.to_csv(EVALUATION_REPORT_DIR / "subject_specific_vs_combined.csv", index=False)
    loso = loso_table(models)
    if len(loso):
        loso.to_csv(EVALUATION_REPORT_DIR / "loso.csv", index=False)
        for s in sorted(set(loso.setting)):
            t = loso[loso.setting == s].pivot_table(index="model", columns="subject", values="macro_f1")
            t = t[[c for c in SUBJECT_ORDER if c in t.columns]]
            figs[f"loso_{s}"] = fig_heatmap(t, f"Leave-one-subject-out macro-F1 ({SETTING_LABEL.get(s, s)})",
                                            FIG / f"loso_heatmap_{s}.png", vmin=max(0.3, np.nanmin(t.values)))

    # ---------------- markdown
    cols = ["model", "family", "accuracy", "macro_f1", "macro_f1_ci_lo", "macro_f1_ci_hi", "qwk", "mcc",
            "noncanonical_accuracy", "ece", "train_time_s"]
    md = ["# Model comparison", "",
          "Generated by `python -m evaluation.compare_models` from every `modeling/m*/report/`. "
          "All numbers are on the **same held-out test split** (3,088 sub-questions from 772 creative "
          "questions; near-duplicate stimuli never cross splits). CIs are 95% cluster-bootstrap over creative "
          "questions.", "",
          "**How to read this.** The slot (ক/খ/গ/ঘ) alone already gives ~96.2% accuracy, because the "
          "NCTB template maps ক→C1, খ→C2, গ→C3, ঘ→C4 almost always. Two numbers matter beyond overall accuracy:",
          "",
          "* the **question-only** setting (`q`), which measures how well a model reads the cognitive demand "
          "from the wording alone (the classical Bloom-classification task), and",
          "* **non-canonical accuracy** — accuracy on the ~4% of items whose level departs from the slot "
          "convention (e.g. a খ item that is really C1). These are the only items where text must override "
          "the template.", ""]
    for s in ["sq_slot", "q", "q_slot", "sq", "slot"]:
        d = lb[lb.setting == s].sort_values("macro_f1", ascending=False)
        if d.empty:
            continue
        md += [f"## Leaderboard — {SETTING_LABEL[s]} (`{s}`)", "",
               md_table(d[[c for c in cols if c in d.columns]].reset_index(drop=True)), ""]
        if f"leaderboard_{s}" in figs:
            md += [f"![leaderboard {s}](figures/{figs[f'leaderboard_{s}'].name})", ""]
    if figs.get("setting_gain"):
        md += ["## What each input adds", "",
               "Each row is a model; dots are its macro-F1 under each input setting. Adding the slot "
               "is the largest single jump for every model; adding the stimulus on top of question+slot "
               "changes macro-F1 only marginally.", "", f"![setting gain](figures/{figs['setting_gain'].name})", ""]
    if figs.get("tradeoff"):
        md += ["## Overall accuracy vs. non-canonical items", "",
               "Models that lean on the slot reach high overall accuracy but rarely predict a departure "
               "from the template, so their non-canonical accuracy is low. Question-only models get more "
               "non-canonical items right but lose accuracy on the canonical majority.", "",
               f"![tradeoff](figures/{figs['tradeoff'].name})", ""]
    for s, t in sig.items():
        if len(t):
            md += [f"## Significance vs. best model — `{s}`", "",
                   "Exact McNemar test on paired predictions, Holm-corrected; Δ = macro-F1(best) − macro-F1(other) "
                   "with a paired cluster-bootstrap 95% CI.", "", md_table(t), ""]
    for s, t in subj.items():
        if len(t):
            md += [f"## Per-subject macro-F1 — `{s}`", "", md_table(t.reset_index().rename(columns={"index": "model"})), ""]
            if figs.get(f"subj_{s}"):
                md += [f"![per subject {s}](figures/{figs[f'subj_{s}'].name})", ""]
    if len(ssc):
        piv = ssc.pivot_table(index=["model", "setting"], columns="subject", values="delta").reset_index()
        md += ["## Subject-specific vs. combined training", "",
               "Δ macro-F1 = (model trained only on that subject) − (model trained on all subjects), both "
               "evaluated on that subject's test items. Negative values mean pooling subjects helps.", "",
               md_table(piv), ""]
    if len(loso):
        md += ["## Leave-one-subject-out generalisation", "",
               "Train on six subjects, test on every item of the seventh. This measures transfer of the "
               "question-form → level mapping to an unseen subject's annotation conventions.", ""]
        for s in sorted(set(loso.setting)):
            if figs.get(f"loso_{s}"):
                md += [f"![loso {s}](figures/{figs[f'loso_{s}'].name})", ""]
        piv = loso.pivot_table(index=["model", "setting"], columns="subject", values="macro_f1").reset_index()
        md += [md_table(piv), ""]
    md += ["## Files", "", "| file | content |", "|---|---|",
           "| `leaderboard_all_settings.csv` | every model × setting metric |",
           "| `significance_<setting>.csv` | McNemar + bootstrap Δ vs. best |",
           "| `per_subject_macro_f1_<setting>.csv` | per-subject macro-F1 |",
           "| `subject_specific_vs_combined.csv` | subject-specific training deltas |",
           "| `loso.csv` | leave-one-subject-out results |", ""]
    (EVALUATION_REPORT_DIR / "MODEL_COMPARISON.md").write_text("\n".join(md), encoding="utf-8")

    best = {}
    for s in ["q", "q_slot", "sq", "sq_slot", "slot"]:
        d = lb[lb.setting == s].sort_values("macro_f1", ascending=False)
        if len(d):
            r = d.iloc[0]
            best[s] = {"model": r["model"], "macro_f1": float(r["macro_f1"]), "accuracy": float(r["accuracy"])}
    save_json({"best_per_setting": best, "n_models": len(models)}, EVALUATION_REPORT_DIR / "comparison_summary.json")
    log.info("wrote %s", rel(EVALUATION_REPORT_DIR / "MODEL_COMPARISON.md"))
    log.info("best per setting: %s", best)


if __name__ == "__main__":
    main()
