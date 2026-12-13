"""Q: "How do changes in the Uddipok drive changes in the cognitive level?" (interventional view)

Counterfactual stimulus interventions on trained stimulus-aware models
(BanglaBERT cross-encoders `sq` and `sq_slot`, and the proposed SAGT). Each
test item is re-scored with its stimulus *edited* while the question is held
fixed:

    original        the real stimulus
    empty           stimulus removed
    swap_same_subj  stimulus of another creative question of the same subject
    swap_other_subj stimulus from a different subject
    truncate_25/50/75  only the first x% of stimulus words kept (dose-response)
    deanchor        words shared with the question (names, entities) deleted
                    from the stimulus - cuts the explicit question->stimulus link

Effects: accuracy / macro-F1 change, prediction flip rate, mean shift of the
expected level E[level] = sum_k k p_k, Jensen-Shannon divergence between
predicted distributions, level-transition matrices, and (SAGT) the change in
the learned stimulus gate.

    python -m analysis.stimulus_effect.counterfactual_stimulus
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from analysis.stimulus_effect.common import FIGS, TABLES, cluster_bootstrap_mean, ensure_out
from modeling.common.data import load_split
from modeling.common.hf_models import HFClassifier
from preprocessing.tokenizer import content_tokens, light_stem
from utils import paths
from utils.constants import LABELS, SLOTS
from utils.io import get_logger, save_json
from utils.plot_style import CATEGORICAL, GRAY, LEVEL_COLORS, MUTED, SEQ_CMAP, TEXT, TEXT_2, savefig

log = get_logger("counterfactual")
INTERVENTIONS = ["original", "empty", "swap_same_subj", "swap_other_subj", "truncate_75", "truncate_50", "truncate_25", "deanchor"]
LEVELS = np.arange(1, 5)


def make_counterfactuals(te: pd.DataFrame, seed: int = 0) -> dict[str, pd.Series]:
    rng = np.random.RandomState(seed)
    cq = te.drop_duplicates("qid")[["qid", "subject_code", "stimulus"]].reset_index(drop=True)
    same, other = {}, {}
    for subj, d in cq.groupby("subject_code"):
        q = d["qid"].tolist()
        s = d["stimulus"].tolist()
        order = rng.permutation(len(q))  # each question receives the next one's stimulus (a derangement)
        for i, j in zip(order, np.roll(order, 1)):
            same[q[i]] = s[j]
        pool = cq[cq["subject_code"] != subj]["stimulus"].tolist()
        for qq in q:
            other[qq] = pool[rng.randint(len(pool))]
    out = {"original": te["stimulus"], "empty": pd.Series([""] * len(te), index=te.index),
           "swap_same_subj": te["qid"].map(same), "swap_other_subj": te["qid"].map(other)}
    for frac in (75, 50, 25):
        out[f"truncate_{frac}"] = te["stimulus"].map(lambda s: " ".join(s.split()[: max(1, int(len(s.split()) * frac / 100))]))

    def deanchor(row):
        shared = content_tokens(row["question"])
        return " ".join(w for w in row["stimulus"].split() if light_stem(w.strip("।?!,;:'\"")) not in shared)

    out["deanchor"] = te.apply(deanchor, axis=1)
    return out


def score(model, te, cf, setting, gate=False):
    res = {}
    for name in INTERVENTIONS:
        d = te.assign(stimulus=cf[name].values)
        if gate:
            p, g = model.predict_with_gate(d, setting)
            res[name] = (p, g)
        else:
            res[name] = (model.predict_proba(d, setting), None)
    return res


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Row-wise Jensen-Shannon divergence in bits. Computed directly (not as scipy's distance squared)
    because the distance takes a square root of values that rounding can push slightly below zero."""
    p = np.clip(p, 1e-12, 1); p = p / p.sum(1, keepdims=True)
    q = np.clip(q, 1e-12, 1); q = q / q.sum(1, keepdims=True)
    m = 0.5 * (p + q)
    js = 0.5 * (p * np.log2(p / m)).sum(1) + 0.5 * (q * np.log2(q / m)).sum(1)
    return np.clip(js, 0, 1)


def effects(te, res, model_name):
    y = te["label_id"].to_numpy()
    p0 = res["original"][0]
    pred0 = p0.argmax(1)
    e0 = p0 @ LEVELS
    rows, per_slot, trans = [], [], {}
    for name in INTERVENTIONS:
        p, g = res[name]
        pred = p.argmax(1)
        el = p @ LEVELS
        js = js_divergence(p0, p)
        flip = (pred != pred0).astype(float)
        m_flip, lo_f, hi_f, _ = cluster_bootstrap_mean(flip, te["qid"].to_numpy(), n_boot=300)
        row = {"model": model_name, "intervention": name, "accuracy": float((pred == y).mean()),
               "macro_f1": float(f1_score(y, pred, average="macro")), "flip_rate": float(m_flip),
               "flip_ci_lo": float(lo_f), "flip_ci_hi": float(hi_f), "mean_level_shift": float((el - e0).mean()),
               "mean_abs_level_shift": float(np.abs(el - e0).mean()), "mean_js_divergence": float(js.mean()),
               "up_shift_rate": float((pred > pred0).mean()), "down_shift_rate": float((pred < pred0).mean())}
        if g is not None:
            row["mean_gate"] = float(g.mean())
        rows.append(row)
        for s in SLOTS:
            m = (te["slot"] == s).to_numpy()
            per_slot.append({"model": model_name, "intervention": name, "slot": s, "flip_rate": float(flip[m].mean()),
                             "accuracy": float((pred[m] == y[m]).mean()), "mean_level_shift": float((el - e0)[m].mean()),
                             "mean_gate": float(g[m].mean()) if g is not None else np.nan})
        trans[name] = pd.crosstab(pd.Series([LABELS[i] for i in pred0], name="original prediction"),
                                  pd.Series([LABELS[i] for i in pred], name=f"{name} prediction")).reindex(index=LABELS, columns=LABELS).fillna(0)
    return pd.DataFrame(rows), pd.DataFrame(per_slot), trans


def run(n_max: int | None = None):
    ensure_out()
    te = load_split("test")
    if n_max:
        te = te.sample(n_max, random_state=0).reset_index(drop=True)
    cf = make_counterfactuals(te)
    all_rows, all_slot, all_trans = [], [], {}
    models = []
    for setting in ("sq", "sq_slot"):
        ck = paths.CHECKPOINT_DIR / "m06_banglabert" / setting
        if (ck / "model.pt").exists():
            models.append((f"BanglaBERT-{setting}", HFClassifier.load(ck), setting, False))
    ck = paths.CHECKPOINT_DIR / "m11_stimulus_aware_gated_transformer" / "sq_slot"
    if (ck / "model.pt").exists():
        from modeling.m11_stimulus_aware_gated_transformer.model import SAGTClassifier

        models.append(("SAGT-sq_slot", SAGTClassifier.load(ck), "sq_slot", True))
    if not models:
        log.info("no stimulus-aware checkpoints found - train m06 / m11 first")
        return
    for name, model, setting, gate in models:
        log.info(f"scoring {name} under {len(INTERVENTIONS)} interventions on {len(te)} items")
        res = score(model, te, cf, setting, gate)
        r, s, t = effects(te, res, name)
        all_rows.append(r)
        all_slot.append(s)
        all_trans[name] = t
        del model
    eff = pd.concat(all_rows)
    eff_slot = pd.concat(all_slot)
    eff.to_csv(TABLES / "counterfactual_effects.csv", index=False)
    eff_slot.to_csv(TABLES / "counterfactual_effects_by_slot.csv", index=False)
    save_json({k: {kk: vv.to_dict() for kk, vv in v.items()} for k, v in all_trans.items()}, TABLES / "counterfactual_transitions.json")

    # figure 1: flip rate and accuracy per intervention per model
    names = list(eff["model"].unique())
    ints = [i for i in INTERVENTIONS if i != "original"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.9))
    w = 0.8 / len(names)
    x = np.arange(len(ints))
    for j, n in enumerate(names):
        d = eff[eff["model"] == n].set_index("intervention").loc[ints]
        axes[0].bar(x + (j - (len(names) - 1) / 2) * w, 100 * d["flip_rate"], width=w - 0.03, color=CATEGORICAL[j], label=n)
        o = eff[(eff["model"] == n) & (eff["intervention"] == "original")]["macro_f1"].iloc[0]
        axes[1].bar(x + (j - (len(names) - 1) / 2) * w, d["macro_f1"] - o, width=w - 0.03, color=CATEGORICAL[j], label=n)
    for a in axes:
        a.set_xticks(x)
        a.set_xticklabels([i.replace("_", "\n") for i in ints], fontsize=8.5)
        a.grid(axis="x", visible=False)
    axes[0].set_ylabel("% predictions that change")
    axes[0].set_title("Prediction flip rate under stimulus interventions")
    axes[1].axhline(0, color=MUTED, lw=1)
    axes[1].set_ylabel("change in macro-F1 vs original")
    axes[1].set_title("Effect on test macro-F1")
    axes[0].legend(fontsize=8)
    savefig(fig, FIGS / "counterfactual_effects.png")

    # figure 2: flip rate by slot (heatmap per model)
    # One colour scale for all panels so that the models can be compared by eye.
    vmax = max(10.0, float(eff_slot[eff_slot["intervention"].isin(ints)]["flip_rate"].max() * 100))
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names) + 1.2, 3.6), squeeze=False, sharey=True)
    for j, (ax, n) in enumerate(zip(axes[0], names)):
        m = eff_slot[eff_slot["model"] == n].pivot(index="intervention", columns="slot", values="flip_rate").loc[ints][SLOTS] * 100
        ax.imshow(m.values, cmap=SEQ_CMAP, vmin=0, vmax=vmax, aspect="auto")
        ax.set_xticks(range(4)); ax.set_xticklabels(SLOTS)
        ax.set_yticks(range(len(ints)))
        if j == 0:
            ax.set_yticklabels(ints)
        ax.grid(False)
        for i in range(m.shape[0]):
            for k in range(m.shape[1]):
                v = m.values[i, k]
                ax.text(k, i, f"{v:.1f}", ha="center", va="center", fontsize=8, color="white" if v > 0.55 * vmax else TEXT)
        ax.set_title(n)
    fig.suptitle("Prediction flip rate (%) by slot under each stimulus edit (shared colour scale)", y=1.03)
    savefig(fig, FIGS / "counterfactual_flip_by_slot.png")

    # figure 3: dose-response
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    xs = [0, 25, 50, 75, 100]
    for j, n in enumerate(names):
        d = eff[eff["model"] == n].set_index("intervention")
        ys = [d.loc["empty", "flip_rate"], d.loc["truncate_25", "flip_rate"], d.loc["truncate_50", "flip_rate"],
              d.loc["truncate_75", "flip_rate"], 0.0]
        ax.plot(xs, 100 * np.array(ys), marker="o", color=CATEGORICAL[j], label=n)
    ax.set_xlabel("% of stimulus words kept")
    ax.set_ylabel("% predictions changed")
    ax.set_title("Dose-response: how much stimulus is needed?")
    ax.legend(fontsize=8)
    savefig(fig, FIGS / "counterfactual_dose_response.png")

    # figure 4: transition matrices for the most disruptive intervention of the slot-blind model
    key = names[0]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, name in zip(axes, ["empty", "swap_same_subj", "deanchor"]):
        m = all_trans[key][name]
        mn = m.div(m.sum(1).replace(0, 1), axis=0) * 100
        ax.imshow(mn.values, cmap=SEQ_CMAP, vmin=0, vmax=100)
        ax.set_xticks(range(4)); ax.set_xticklabels(LABELS)
        ax.set_yticks(range(4)); ax.set_yticklabels(LABELS)
        ax.set_xlabel(f"prediction after '{name}'"); ax.set_ylabel("original prediction")
        ax.grid(False)
        for i in range(4):
            for k in range(4):
                ax.text(k, i, f"{mn.values[i, k]:.0f}", ha="center", va="center", fontsize=8, color="white" if mn.values[i, k] > 55 else TEXT)
        ax.set_title(name)
    fig.suptitle(f"{key}: level transitions under stimulus edits (row %)", x=0.02, ha="left", fontweight="semibold")
    savefig(fig, FIGS / "counterfactual_transitions.png")
    log.info(f"\n{eff.round(4).to_string()}")
    return eff


if __name__ == "__main__":
    run()
