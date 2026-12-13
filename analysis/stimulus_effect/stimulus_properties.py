"""Q: "How do changes in the Uddipok drive changes in the cognitive level?" (observational view)

1. **Stimulus-property regression.** Within a slot whose level varies, model
   P(template level) with a logistic regression on standardised stimulus
   properties (length, numeric density, scenario markers, quotations,
   multi-part stimulus, data/table cues), question-stimulus overlap and whether
   the question references the stimulus, with subject fixed effects.
   Standard errors are cluster-robust by stimulus group. Reported as odds
   ratios (forest plot).

2. **Matched pairs (natural experiment).** Pairs of sub-questions in the same
   slot whose *question wording is nearly identical* (char-TF-IDF cosine >= 0.9)
   but which come with *different* stimuli. If level depended only on wording,
   such pairs would always share a label. We estimate the label-disagreement
   rate and test whether it grows as the two stimuli become less similar
   (logistic regression of disagreement on stimulus cosine, same-subject control).

    python -m analysis.stimulus_effect.stimulus_properties
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from analysis.stimulus_effect.common import FIGS, TABLES, ensure_out
from modeling.common.data import load_all
from utils.io import get_logger, save_json
from utils.plot_style import CATEGORICAL, GRAY, HIGHLIGHT, MUTED, TEXT, TEXT_2, savefig

log = get_logger("stimprops")

PREDICTORS = {
    "s_n_words": "stimulus length (words)",
    "s_numeric_density": "numeric density",
    "s_has_person": "scenario with named person (জনাব ...)",
    "s_has_quote": "contains quotation",
    "s_has_table_or_data": "table / data / money cues",
    "s_multi_part": "multi-part stimulus (ঘটনা-১/২)",
    "s_type_token_ratio": "lexical diversity (TTR)",
    "qs_overlap_ratio": "question-stimulus word overlap",
    "q_refers_stimulus": "question explicitly refers to stimulus",
    "q_n_words": "question length (words)",
}


def logit_by_slot(df: pd.DataFrame, slot: str, positive: str):
    d = df[df["slot"] == slot].copy()
    d["y"] = (d["label"] == positive).astype(int)
    # keep subjects where both outcomes occur (>= 5 each) - otherwise subject fixed
    # effects are perfectly separated (HOM/AGR/ISL never deviate from the template)
    cnt = d.groupby("subject_code")["y"].agg(["sum", "size"])
    keep = cnt[(cnt["sum"] >= 5) & (cnt["size"] - cnt["sum"] >= 5)].index
    d = d[d["subject_code"].isin(keep)]
    X = d[list(PREDICTORS)].astype(float)
    X = (X - X.mean()) / X.std().replace(0, 1)
    ref = d["subject_code"].value_counts().index[0]
    subj = pd.get_dummies(d["subject_code"], prefix="subj", dtype=float).drop(columns=f"subj_{ref}")
    X = sm.add_constant(pd.concat([X, subj], axis=1))
    groups = pd.factorize(d["group_id"])[0]
    model = sm.GLM(d["y"], X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": groups})
    ci = model.conf_int()
    out = pd.DataFrame({"term": model.params.index, "coef": model.params.values, "se": model.bse.values,
                        "p_value": model.pvalues.values, "odds_ratio": np.exp(model.params.values),
                        "or_lo": np.exp(ci[0].values), "or_hi": np.exp(ci[1].values)})
    out["slot"], out["outcome"], out["n"], out["n_positive"] = slot, f"P(label={positive})", len(d), int(d["y"].sum())
    out["subjects"] = ",".join(sorted(keep))
    out["reference_subject"] = ref
    return out


def forest(res: pd.DataFrame, path):
    panels = list(res["slot"].unique())
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.4), squeeze=False, sharey=True)
    terms = list(PREDICTORS)
    for ax, slot in zip(axes[0], panels):
        d = res[(res["slot"] == slot) & (res["term"].isin(terms))].set_index("term").loc[terms]
        y = np.arange(len(terms))
        sig = d["p_value"] < 0.05
        ax.axvline(1, color=MUTED, lw=1)
        ax.errorbar(d["odds_ratio"], y, xerr=[d["odds_ratio"] - d["or_lo"], d["or_hi"] - d["odds_ratio"]], fmt="none",
                    ecolor=GRAY, elinewidth=1.2, capsize=2)
        ax.scatter(d["odds_ratio"], y, s=36, color=[HIGHLIGHT if s else GRAY for s in sig], zorder=3)
        ax.set_xscale("log")
        ax.set_yticks(y)
        ax.set_yticklabels([PREDICTORS[t] for t in terms])
        ax.invert_yaxis()
        ax.set_xlabel("odds ratio per 1 SD (log scale, 95% cluster-robust CI)")
        ax.set_title(f"slot {slot}: {d['outcome'].iloc[0]}  (n={d['n'].iloc[0]:,})")
        ax.grid(axis="y", visible=False)
    fig.text(0.01, -0.02, "Blue = p < 0.05. Subject fixed effects included; SE clustered by stimulus group.",
             fontsize=8.5, color=TEXT_2)
    savefig(fig, path)


def matched_pairs(df: pd.DataFrame, q_thresh: float = 0.9):
    rows = []
    for slot in ["kha", "ga"]:
        d = df[df["slot"] == slot].reset_index(drop=True)
        vq = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True).fit(d["question"])
        Xq = vq.transform(d["question"])
        vs = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(d["stimulus"])
        Xs = vs.transform(d["stimulus"])
        nn = NearestNeighbors(n_neighbors=8, metric="cosine").fit(Xq)
        dist, idx = nn.kneighbors(Xq)
        seen = set()
        for i in range(len(d)):
            for dd, j in zip(dist[i], idx[i]):
                if j == i or (min(i, j), max(i, j)) in seen or 1 - dd < q_thresh:
                    continue
                if d.loc[i, "group_id"] == d.loc[j, "group_id"]:
                    continue  # same (or near-duplicate) stimulus - not a stimulus contrast
                seen.add((min(i, j), max(i, j)))
                rows.append({"slot": slot, "q_cos": 1 - dd, "stim_cos": float(Xs[i].multiply(Xs[j]).sum()),
                             "same_subject": int(d.loc[i, "subject_code"] == d.loc[j, "subject_code"]),
                             "same_question_text": int(d.loc[i, "question"] == d.loc[j, "question"]),
                             "subject_i": d.loc[i, "subject_code"], "subject_j": d.loc[j, "subject_code"],
                             "label_i": d.loc[i, "label"], "label_j": d.loc[j, "label"],
                             "disagree": int(d.loc[i, "label"] != d.loc[j, "label"]),
                             "question_i": d.loc[i, "question"], "question_j": d.loc[j, "question"]})
    return pd.DataFrame(rows)


def run():
    ensure_out()
    df = load_all()
    res = pd.concat([logit_by_slot(df, "ga", "C3"), logit_by_slot(df, "kha", "C2")])
    res.to_csv(TABLES / "stimulus_property_logit.csv", index=False)
    forest(res, FIGS / "stimulus_property_forest.png")

    mp = matched_pairs(df)
    mp.to_csv(TABLES / "matched_pairs.csv", index=False)
    summary = {"n_pairs": len(mp)}
    if len(mp) > 30:
        mp["stim_dissimilarity"] = 1 - mp["stim_cos"]
        X = sm.add_constant(mp[["stim_dissimilarity", "same_subject"]].astype(float))
        try:
            m = sm.Logit(mp["disagree"], X).fit(disp=0)
            summary["logit_disagree_on_stim_dissimilarity"] = {"coef": float(m.params["stim_dissimilarity"]),
                                                               "p_value": float(m.pvalues["stim_dissimilarity"]),
                                                               "same_subject_coef": float(m.params["same_subject"]),
                                                               "same_subject_p": float(m.pvalues["same_subject"])}
        except Exception as e:  # perfect separation etc.
            summary["logit_error"] = str(e)
        summary["disagreement_rate"] = float(mp["disagree"].mean())
        summary["disagreement_rate_identical_text"] = float(mp.loc[mp["same_question_text"] == 1, "disagree"].mean()) if mp["same_question_text"].any() else None
        summary["n_identical_text_pairs"] = int(mp["same_question_text"].sum())
        summary["disagreement_by_slot"] = mp.groupby("slot")["disagree"].mean().to_dict()
        summary["disagreement_same_vs_cross_subject"] = mp.groupby("same_subject")["disagree"].mean().to_dict()
        bins = pd.cut(mp["stim_cos"], [0, 0.2, 0.3, 0.4, 0.6, 1.0], include_lowest=True)
        tab = mp.groupby(bins, observed=True)["disagree"].agg(["mean", "count"]).reset_index()
        tab["stim_cos"] = tab["stim_cos"].astype(str)
        tab.to_csv(TABLES / "matched_pairs_by_stimulus_similarity.csv", index=False)
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        ax.bar(tab["stim_cos"], 100 * tab["mean"], color=HIGHLIGHT, width=0.6)
        for i, (m_, c) in enumerate(zip(tab["mean"], tab["count"])):
            ax.text(i, 100 * m_, f"{100*m_:.1f}%\n(n={c})", ha="center", va="bottom", fontsize=8, color=TEXT_2)
        ax.set_xlabel("similarity of the two stimuli (char-TF-IDF cosine)")
        ax.set_ylabel("% pairs with different level")
        ax.set_title("Same question wording, different stimulus:\nhow often does the level change?")
        ax.set_ylim(0, max(5, 100 * tab["mean"].max() * 1.4))
        ax.grid(axis="x", visible=False)
        savefig(fig, FIGS / "matched_pairs_disagreement.png")
    save_json(summary, TABLES / "matched_pairs_summary.json")
    log.info(f"stimulus properties + matched pairs done: {summary}")
    return res, summary


if __name__ == "__main__":
    run()
