"""Q: "By how much does the cognitive level depend on the Uddipok vs the question?"

Method: predictive **V-usable information** (Xu et al., ICLR 2020; Ethayarajh et
al., ICML 2022) with an additive **Shapley decomposition** across feature groups.

* Feature groups G = {SLOT, QFORM, QTEXT, STIM, META}
    SLOT  - one-hot sub-question slot
    QFORM - question-type cues (interrogative, directive, type, stimulus-reference)
    QTEXT - question word + char TF-IDF (full wording)
    STIM  - stimulus word TF-IDF + stimulus properties + question/stimulus overlap
    META  - subject, class level, source type
* For every subset S of G a multinomial logistic regression is trained
  (C tuned on validation log-loss); its held-out cross-entropy gives
  v(S) = H(Y) - H_V(Y|S)  (bits of usable information).
* Shapley value phi_g = average marginal gain of adding g over all orders, so
  sum_g phi_g = v(G). phi_STIM is the share attributable to the stimulus.
* Conditional V-information of the stimulus given everything else:
  I_V(STIM -> Y | rest) = v(G) - v(G \\ STIM).
* 95% CIs by cluster bootstrap over creative questions (models fixed).
* Run on (a) all items and (b) the variable slots (খ, গ) only.

    python -m analysis.stimulus_effect.information_decomposition
"""
from __future__ import annotations

import itertools
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from analysis.stimulus_effect.common import FIGS, TABLES, K, cluster_bootstrap_mean, ensure_out, load_data
from modeling.common.classical import _word_analyzer
from utils.io import get_logger, save_json
from utils.plot_style import CATEGORICAL, GRAY, TEXT, TEXT_2, savefig

log = get_logger("vinfo")
GROUPS = ["SLOT", "QFORM", "QTEXT", "STIM", "META"]
GROUP_COLORS = {"SLOT": GRAY, "QFORM": CATEGORICAL[1], "QTEXT": CATEGORICAL[0], "STIM": CATEGORICAL[2], "META": CATEGORICAL[4]}
GROUP_LABEL = {"SLOT": "Slot (ka/kha/ga/gha)", "QFORM": "Question form (cue type)", "QTEXT": "Question wording (full text)",
               "STIM": "Stimulus (Uddipok)", "META": "Metadata (subject/class/source)"}
STIM_NUM = ["s_n_words", "s_n_sentences", "s_type_token_ratio", "s_mean_word_len", "s_numeric_density", "s_has_person",
            "s_has_quote", "s_has_table_or_data", "s_multi_part", "qs_overlap_ratio", "qs_jaccard", "qs_n_shared"]


class GroupFeaturizer:
    def fit(self, df):
        self.slot = OneHotEncoder(handle_unknown="ignore").fit(df[["slot"]])
        self.qform = OneHotEncoder(handle_unknown="ignore", min_frequency=5).fit(
            df[["q_interrogative", "q_directive", "q_type", "q_refers_stimulus"]].astype(str))
        self.qw = TfidfVectorizer(analyzer=_word_analyzer, ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000).fit(df["question"])
        self.qc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=60000).fit(df["question"])
        self.sw = TfidfVectorizer(analyzer=_word_analyzer, ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000).fit(df["stimulus"].drop_duplicates())
        self.snum = StandardScaler().fit(df[STIM_NUM])
        self.meta = OneHotEncoder(handle_unknown="ignore").fit(df[["subject_code", "class_level", "source_type"]].astype(str))
        return self

    def transform(self, df) -> dict:
        return {
            "SLOT": self.slot.transform(df[["slot"]]),
            "QFORM": self.qform.transform(df[["q_interrogative", "q_directive", "q_type", "q_refers_stimulus"]].astype(str)),
            "QTEXT": sp.hstack([self.qw.transform(df["question"]), self.qc.transform(df["question"])]).tocsr(),
            "STIM": sp.hstack([self.sw.transform(df["stimulus"]), sp.csr_matrix(self.snum.transform(df[STIM_NUM]) * 0.3)]).tocsr(),
            "META": self.meta.transform(df[["subject_code", "class_level", "source_type"]].astype(str)),
        }


def per_item_bits(clf, X, y):
    p = np.clip(clf.predict_proba(X), 1e-9, 1)
    full = np.zeros((len(y), K))
    full[:, clf.classes_] = p
    full = full / full.sum(1, keepdims=True)
    return -np.log2(full[np.arange(len(y)), y])


def fit_subset(F_tr, F_va, F_te, ytr, yva, yte, subset, Cs=(0.3, 1.0, 3.0, 10.0)):
    if not subset:
        prior = (np.bincount(ytr, minlength=K) + 0.5) / (len(ytr) + 0.5 * K)
        return -np.log2(prior[yte]), None
    Xtr = sp.hstack([F_tr[g] for g in subset]).tocsr()
    Xva = sp.hstack([F_va[g] for g in subset]).tocsr()
    Xte = sp.hstack([F_te[g] for g in subset]).tocsr()
    best = (np.inf, None)
    for C in Cs:
        clf = LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr)
        ll = per_item_bits(clf, Xva, yva).mean()
        if ll < best[0]:
            best = (ll, clf)
    return per_item_bits(best[1], Xte, yte), best[1].C


def shapley(v: dict, groups) -> dict:
    n = len(groups)
    phi = {}
    for g in groups:
        others = [x for x in groups if x != g]
        tot = 0.0
        for r in range(n):
            for S in itertools.combinations(others, r):
                w = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
                tot += w * (v[frozenset(S) | {g}] - v[frozenset(S)])
        phi[g] = tot
    return phi


def decompose(tr, va, te, label: str):
    log.info(f"[{label}] featurising ({len(tr)} train / {len(te)} test)")
    fz = GroupFeaturizer().fit(tr)
    F_tr, F_va, F_te = fz.transform(tr), fz.transform(va), fz.transform(te)
    ytr, yva, yte = (d["label_id"].to_numpy() for d in (tr, va, te))
    bits, Cs = {}, {}
    for r in range(len(GROUPS) + 1):
        for S in itertools.combinations(GROUPS, r):
            bits[frozenset(S)], Cs[frozenset(S)] = fit_subset(F_tr, F_va, F_te, ytr, yva, yte, list(S))
    H = bits[frozenset()]
    subsets = list(bits.keys())
    # per-item usable information of each subset: H_item - CE_item(S)
    mat = np.stack([H - bits[S] for S in subsets], 1)
    mean, lo, hi, boots = cluster_bootstrap_mean(mat, te["qid"].to_numpy(), n_boot=500)
    idx = {S: i for i, S in enumerate(subsets)}
    v = {S: float(mean[idx[S]]) for S in subsets}
    phi = shapley(v, GROUPS)
    phi_boot = np.array([[shapley({S: b[idx[S]] for S in subsets}, GROUPS)[g] for g in GROUPS] for b in boots[:300]])
    full = frozenset(GROUPS)
    total = v[full]
    rows = []
    for j, g in enumerate(GROUPS):
        rows.append({"subset": label, "group": g, "shapley_bits": phi[g], "ci_lo": float(np.percentile(phi_boot[:, j], 2.5)),
                     "ci_hi": float(np.percentile(phi_boot[:, j], 97.5)), "share_of_explained_%": 100 * phi[g] / total,
                     "share_of_label_entropy_%": 100 * phi[g] / float(H.mean()),
                     "conditional_bits_given_rest": v[full] - v[full - {g}],
                     "alone_bits": v[frozenset([g])]})
    sub_rows = [{"subset": label, "features": "+".join(sorted(S)) or "(none)", "usable_info_bits": v[S],
                 "ci_lo": float(lo[idx[S]]), "ci_hi": float(hi[idx[S]]), "test_ce_bits": float(bits[S].mean()),
                 "C": Cs[S]} for S in subsets]
    # conditional stimulus information with bootstrap CI
    j_full, j_nostim = idx[full], idx[full - {"STIM"}]
    cond = boots[:, j_full] - boots[:, j_nostim]
    j_qs, j_q = idx[frozenset({"SLOT", "QFORM", "QTEXT", "STIM"})], idx[frozenset({"SLOT", "QFORM", "QTEXT"})]
    cond2 = boots[:, j_qs] - boots[:, j_q]
    extra = {"subset": label, "H_Y_bits": float(H.mean()), "total_usable_bits": total,
             "stim_given_all_bits": float(v[full] - v[full - {'STIM'}]),
             "stim_given_all_ci": [float(np.percentile(cond, 2.5)), float(np.percentile(cond, 97.5))],
             "stim_given_question_and_slot_bits": float(v[frozenset({'SLOT', 'QFORM', 'QTEXT', 'STIM'})] - v[frozenset({'SLOT', 'QFORM', 'QTEXT'})]),
             "stim_given_question_and_slot_ci": [float(np.percentile(cond2, 2.5)), float(np.percentile(cond2, 97.5))],
             "stim_alone_bits": v[frozenset({'STIM'})], "qtext_alone_bits": v[frozenset({'QTEXT'})],
             "slot_alone_bits": v[frozenset({'SLOT'})]}
    # per-item stimulus gain (for subject / slot breakdown)
    te_gain = te[["item_id", "qid", "subject_code", "slot", "label", "is_canonical"]].copy()
    te_gain["stim_gain_bits"] = bits[full - {"STIM"}] - bits[full]
    return pd.DataFrame(rows), pd.DataFrame(sub_rows), extra, te_gain


def plot_shapley(df: pd.DataFrame, path):
    subsets = list(df["subset"].unique())
    fig, axes = plt.subplots(1, len(subsets), figsize=(5.0 * len(subsets) + 1.6, 3.6), squeeze=False, sharey=True)
    xmax = 0
    for ax, s in zip(axes[0], subsets):
        d = df[df["subset"] == s].set_index("group").loc[GROUPS]
        y = np.arange(len(GROUPS))
        v = d["share_of_label_entropy_%"].values
        H = (d["shapley_bits"] / (d["share_of_label_entropy_%"] / 100)).iloc[0]
        lo, hi = 100 * d["ci_lo"].values / H, 100 * d["ci_hi"].values / H
        ax.barh(y, v, color=[GROUP_COLORS[g] for g in GROUPS], height=0.6)
        ax.errorbar(v, y, xerr=[np.maximum(v - lo, 0), np.maximum(hi - v, 0)], fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
        for i, (val, h) in enumerate(zip(v, hi)):
            ax.text(max(val, h) + 0.8, i, f"{val:.1f}%", va="center", fontsize=8.5, color=TEXT_2)
        ax.set_xlabel("Shapley share of label entropy (%)")
        ax.set_title(f"{s} (H(Y) = {H:.2f} bits)")
        ax.grid(axis="y", visible=False)
        xmax = max(xmax, hi.max())
    axes[0][0].set_yticks(np.arange(len(GROUPS)))
    axes[0][0].set_yticklabels([GROUP_LABEL[g] for g in GROUPS])
    axes[0][0].invert_yaxis()
    for ax in axes[0]:
        ax.set_xlim(0, xmax * 1.18 + 2)
    fig.suptitle("V-information Shapley decomposition: who carries the information about the Bloom level?",
                 x=0.01, ha="left", fontsize=11.5, fontweight="semibold")
    fig.subplots_adjust(wspace=0.08, top=0.8)
    savefig(fig, path)


def run():
    ensure_out()
    sp_ = load_data()
    tr, va, te = sp_["train"], sp_["val"], sp_["test"]
    shap_all, sub_all, ex_all, gain_all = decompose(tr, va, te, "all items")
    var = lambda d: d[d["slot"].isin(["kha", "ga"])].reset_index(drop=True)  # noqa: E731
    shap_var, sub_var, ex_var, gain_var = decompose(var(tr), var(va), var(te), "kha + ga items")
    shap = pd.concat([shap_all, shap_var])
    shap.to_csv(TABLES / "vinfo_shapley.csv", index=False)
    pd.concat([sub_all, sub_var]).to_csv(TABLES / "vinfo_subsets.csv", index=False)
    gain_all.to_csv(TABLES / "vinfo_stimulus_gain_per_item.csv", index=False)
    save_json({"all": ex_all, "kha_ga": ex_var}, TABLES / "vinfo_summary.json")
    plot_shapley(shap, FIGS / "vinfo_shapley.png")
    by_subj = gain_all.groupby("subject_code")["stim_gain_bits"].mean()
    log.info(f"Stimulus conditional bits (all): {ex_all['stim_given_all_bits']:.4f} {ex_all['stim_given_all_ci']}")
    log.info(f"Stimulus conditional bits (kha+ga): {ex_var['stim_given_all_bits']:.4f} {ex_var['stim_given_all_ci']}")
    log.info(f"per-subject mean stimulus gain (bits): {by_subj.round(4).to_dict()}")
    return shap


if __name__ == "__main__":
    run()
