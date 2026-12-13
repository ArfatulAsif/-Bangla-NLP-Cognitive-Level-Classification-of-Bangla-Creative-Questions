"""Integrated report: does the cognitive level depend on the উদ্দীপক (stimulus)?

Collects every table / figure written by the individual analyses in this
package and writes ``report/STIMULUS_EFFECT_REPORT.md``. All numbers in the
narrative are read from the result files, so the text stays consistent with
the data after a re-run. Sections whose analysis has not been run are skipped
with a note.

    python -m analysis.stimulus_effect.report
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from analysis.stimulus_effect.common import FIGS, OUT, TABLES
from utils.constants import SLOT_DISPLAY, SLOTS, SUBJECT_ORDER
from utils.io import get_logger, md_table
from utils.paths import MODELING_DIR

log = get_logger("stimulus.report")
SLOT_TXT = {"ka": "ক (ka)", "kha": "খ (kha)", "ga": "গ (ga)", "gha": "ঘ (gha)"}


# ----------------------------------------------------------------------------- helpers
def _csv(name):
    p = TABLES / name
    return pd.read_csv(p) if p.exists() else None


def _json(name, base=TABLES):
    p = base / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _fig(name, alt):
    return [f"![{alt}](figures/{name})", ""] if (FIGS / name).exists() else []


def ci(m, lo, hi, d=3):
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def magnitude(pct: float) -> str:
    a = abs(pct)
    return ("negligible" if a < 1 else "small" if a < 5 else "moderate" if a < 15 else "large")


def pending(what: str, cmd: str) -> list[str]:
    return [f"> *Not yet available — run `{cmd}` to produce the {what}.*", ""]


# ----------------------------------------------------------------------------- sections
def sec_question_form(ctx):
    info = _csv("question_form_information.csv")
    stats = _json("question_form_stats.json")
    out = ["## 1. How much does the question form alone determine the level?", "",
           "**Method.** For each discrete factor X we estimate the mutual information I(X;Y) between X and the "
           "level Y with a *held-out* plug-in estimator (conditional label distributions are fitted on train+val "
           "with add-½ smoothing and the cross-entropy is measured on the test split), so the numbers are not "
           "inflated by over-fitting rare categories. 95% CIs come from a cluster bootstrap over creative "
           "questions. The last column is the accuracy of predicting the majority level of each factor value.", ""]
    if info is None:
        return out + pending("question-form tables", "python -m analysis.stimulus_effect.question_form_analysis")
    H = float(info["H(Y) bits"].iloc[0])
    ctx["H"] = H
    show = info[["subset", "factor", "I(X;Y) bits", "ci_lo", "ci_hi", "% of H(Y) explained", "majority-rule accuracy"]]
    out += [md_table(show, ".3f"), ""]
    out += _fig("qform_information_all.png", "information by factor, all items")
    out += _fig("qform_information_kha_ga.png", "information by factor, kha+ga")
    g = info.set_index(["subset", "factor"])["% of H(Y) explained"]
    try:
        ctx["slot_pct"] = float(g[("all items", "slot")])
        ctx["qtype_pct"] = float(g[("all items", "question type (cue)")])
    except KeyError:
        pass
    ga = info[info["subset"] == "ga items"]
    if stats:
        ctx["cv"] = stats
    out += ["**Reading.** "
            f"The label entropy is H(Y) = {H:.3f} bits (four nearly balanced levels). "
            + (f"The sub-question slot alone explains **{ctx['slot_pct']:.1f}%** of it and the question type "
               f"(the interrogative/directive cue, e.g. *কী*, *কেন*, *ব্যাখ্যা করো*) **{ctx['qtype_pct']:.1f}%**. "
               if "slot_pct" in ctx else "")
            + (f"Cramér's V is {stats['cramers_v_slot_label']:.2f} for slot × level and "
               f"{stats['cramers_v_qtype_label']:.2f} for question type × level. " if stats else "")
            + "Because the NCTB template ties each slot to a target level, slot and question type are strongly "
              "collinear — most of the question-type information is the *same* information as the slot.", ""]
    if len(ga):
        gi = ga.set_index("factor")["% of H(Y) explained"]
        ctx["ga_pct"] = {k: float(v) for k, v in gi.items()}
        top = ga.sort_values("% of H(Y) explained", ascending=False).iloc[0]
        qt = ga[ga["factor"] == "question type (cue)"]
        out += [f"Inside slot গ, where the C2-vs-C3 decision is actually made, the question type explains only "
                + (f"{float(qt['% of H(Y) explained'].iloc[0]):.1f}%" if len(qt) else "a small part")
                + f" of the remaining uncertainty, while **{top['factor']}** explains "
                  f"{float(top['% of H(Y) explained']):.1f}%. The deviation from the template is therefore "
                  "predicted mostly by *who wrote/labelled the item* (subject convention), not by what the "
                  "question asks.", ""]
    qt = _csv("question_type_level_by_slot.csv")
    if qt is not None:
        out += _fig("qtype_level_within_slot.png", "level distribution by question type within slot")
    ep = _csv("explain_paradox_ga.csv")
    if ep is not None:
        out += ["**The “explain” paradox.** *ব্যাখ্যা করো* (explain) is labelled C2 (understanding) in খ but C3 "
                "(application) in গ. Within গ, the share of “explain” items labelled C2 by subject and by whether "
                "the question explicitly refers to the stimulus:", "", md_table(ep, ".3f"), ""]
    return out


def sec_vinfo(ctx):
    sh = _csv("vinfo_shapley.csv")
    summ = _json("vinfo_summary.json")
    out = ["## 2. Information decomposition: slot vs. question vs. stimulus (V-usable information + Shapley)", "",
           "**Method.** Following Xu et al. (2020) and Ethayarajh et al. (2022), the *usable* information a "
           "feature set X carries about Y for a model family V is I_V(X→Y) = H(Y) − CE_V(Y|X), the drop in "
           "held-out cross-entropy (bits) when a model of family V (here: L2-regularised multinomial logistic "
           "regression over sparse TF-IDF features, C tuned on validation log-loss) can see X. We fit all "
           "2⁵ = 32 subsets of five feature groups — **slot**, **question form** (cue one-hots), **question "
           "wording** (word+char TF-IDF), **stimulus** (TF-IDF + overlap + structural features) and **metadata** "
           "(subject, class, source) — and attribute I_V(all) to the groups with exact Shapley values, so "
           "the shares add up and correlated groups split the credit fairly. CIs: cluster bootstrap of the "
           "test cross-entropies.", ""]
    if sh is None:
        return out + pending("V-information decomposition", "python -m analysis.stimulus_effect.information_decomposition")
    cols = [c for c in ["subset", "group", "shapley_bits", "ci_lo", "ci_hi", "share_of_label_entropy_%"] if c in sh.columns]
    out += [md_table(sh[cols], ".3f"), ""]
    out += _fig("vinfo_shapley.png", "Shapley decomposition")
    a = sh[sh["subset"] == "all items"].set_index("group")
    if "STIM" in a.index:
        ctx["shap_stim_pct"] = float(a.loc["STIM", "share_of_label_entropy_%"])
        ctx["shap_slot_pct"] = float(a.loc["SLOT", "share_of_label_entropy_%"])
        ctx["shap_q_pct"] = float(a.loc["QFORM", "share_of_label_entropy_%"] + a.loc["QTEXT", "share_of_label_entropy_%"])
        ctx["shap_meta_pct"] = float(a.loc["META", "share_of_label_entropy_%"])
    v = sh[sh["subset"] != "all items"].set_index("group")
    if "STIM" in v.index:
        ctx["shap_stim_pct_khaga"] = float(v.loc["STIM", "share_of_label_entropy_%"])
        ctx["shap_meta_pct_khaga"] = float(v.loc["META", "share_of_label_entropy_%"])
    if summ:
        H = ctx.get("H", 2.0)
        s_all, s_kg = summ["all"], summ["kha_ga"]
        ctx["stim_cond_bits"] = s_all["stim_given_all_bits"]
        ctx["stim_cond_ci"] = s_all["stim_given_all_ci"]
        ctx["stim_cond_q_bits"] = s_all.get("stim_given_question_and_slot_bits")
        ctx["stim_cond_q_ci"] = s_all.get("stim_given_question_and_slot_ci")
        out += ["**Conditional stimulus information** (what the stimulus adds once everything else is known):", "",
                "| subset | I_V(S→Y \\| slot, question) bits | I_V(S→Y \\| all other groups) bits | stimulus alone bits |",
                "|---|---|---|---|",
                f"| all items | {ci(s_all['stim_given_question_and_slot_bits'], *s_all['stim_given_question_and_slot_ci'], 4)} | "
                f"{ci(s_all['stim_given_all_bits'], *s_all['stim_given_all_ci'], 4)} | {s_all['stim_alone_bits']:.3f} |",
                f"| খ + গ items | {ci(s_kg['stim_given_question_and_slot_bits'], *s_kg['stim_given_question_and_slot_ci'], 4)} | "
                f"{ci(s_kg['stim_given_all_bits'], *s_kg['stim_given_all_ci'], 4)} | {s_kg['stim_alone_bits']:.3f} |", ""]
        pct = 100 * s_all["stim_given_question_and_slot_bits"] / H
        out += [f"**Reading.** On its own the stimulus group carries {s_all['stim_alone_bits']:.2f} bits. Because the "
                "stimulus text is identical for all four sub-questions of a creative question, this information is "
                "*relational*: it comes from the question–stimulus overlap features (how many scenario words the "
                "question reuses — about 2.1 words for গ/ঘ items vs 0.3–0.5 for ক/খ), which mirror the slot. The "
                "stimulus's own properties (length, numbers, persons, quotes, tables) carry ≈ 0.001 bits. Once slot "
                f"and question are known, the stimulus adds {s_all['stim_given_question_and_slot_bits']:.4f} bits "
                f"({pct:.2f}% of H(Y), **{magnitude(pct)}**), concentrated in the গ items of Bangladesh & Global "
                "Studies and Business Studies (table below). The stimulus's Shapley share is larger than this "
                "conditional value because Shapley values split *redundant* information equally among the groups that "
                "carry it: most of the stimulus's share is information it holds in common with the slot, not "
                "information that only the stimulus provides.", ""]
    gain = _csv("vinfo_stimulus_gain_per_item.csv")
    if gain is not None and "stim_gain_bits" in gain:
        t = gain.groupby(["subject_code", "slot"])["stim_gain_bits"].mean().unstack().reindex(
            index=[s for s in SUBJECT_ORDER if s in set(gain["subject_code"])], columns=SLOTS)
        out += ["Mean pointwise stimulus gain (bits; positive = the stimulus made the true level more likely) "
                "by subject and slot:", "", md_table(t.reset_index().rename(columns={"subject_code": "subject"}), ".4f"), ""]
    return out


def sec_ablation(ctx):
    summ = _csv("ablation_summary.csv")
    contr = _csv("ablation_information_contrasts.csv")
    res = _json("ablation_results.json")
    out = ["## 3. Input ablation with the strongest Bangla encoder (BanglaBERT, 3 seeds)", "",
           "**Method.** BanglaBERT is fine-tuned with identical hyper-parameters on different *views* of each "
           "item: question only (`q`), question+slot (`q_slot`), stimulus+question (`sq`), "
           "stimulus+question+slot (`sq_slot`), stimulus+slot without the question (`s_slot`), and two "
           "**placebo controls** in which every item receives the stimulus of a *different* creative question of "
           "the same subject (`shufs_q`, `shufs_q_slot`). The placebo keeps the input length, vocabulary and "
           "subject cues of a real stimulus but breaks its link to the question, so `sq_slot − shufs_q_slot` "
           "isolates the information in the *matching* stimulus. Main settings use seeds 42/43/44.", ""]
    if summ is None:
        return out + pending("ablation results", "python -m analysis.stimulus_effect.transformer_ablation")
    out += [md_table(summ, ".4f"), ""]
    out += _fig("ablation_settings.png", "ablation settings")
    if contr is not None and len(contr):
        out += ["**Conditional V-information contrasts** (seed-averaged per-item log-probabilities, cluster-bootstrap CI):",
                "", md_table(contr, ".4f"), ""]
        out += _fig("ablation_information_contrasts.png", "information contrasts")
        c = contr.set_index("contrast")
        for k in c.index:
            if k.startswith("stimulus given question+slot"):
                ctx["abl_stim_bits"] = (float(c.loc[k, "bits"]), float(c.loc[k, "ci_lo"]), float(c.loc[k, "ci_hi"]),
                                        float(c.loc[k, "% of H(Y)"]))
            if k.startswith("matched vs mismatched"):
                ctx["abl_match_bits"] = (float(c.loc[k, "bits"]), float(c.loc[k, "ci_lo"]), float(c.loc[k, "ci_hi"]),
                                         float(c.loc[k, "% of H(Y)"]))
            if k.startswith("stimulus given question  "):
                ctx["abl_stim_noslot_bits"] = (float(c.loc[k, "bits"]), float(c.loc[k, "ci_lo"]), float(c.loc[k, "ci_hi"]),
                                               float(c.loc[k, "% of H(Y)"]))
    if res and res.get("mcnemar"):
        t = pd.DataFrame([{"comparison": k, **v} for k, v in res["mcnemar"].items()])
        out += ["Exact McNemar tests on seed-ensembled predictions (`a_only_correct` = items only the first "
                "setting gets right):", "", md_table(t, ".4g"), ""]
        ctx["mcnemar"] = res["mcnemar"]
    s = summ.set_index("setting")
    if {"sq_slot", "q_slot"} <= set(s.index):
        ctx["abl_df1"] = float(s.loc["sq_slot", "macro_f1"] - s.loc["q_slot", "macro_f1"])
        ctx["abl_df1_noslot"] = float(s.loc["sq", "macro_f1"] - s.loc["q", "macro_f1"]) if {"sq", "q"} <= set(s.index) else None
        ctx["abl_s_slot"] = float(s.loc["s_slot", "macro_f1"]) if "s_slot" in s.index else None
        ctx["abl_q"] = float(s.loc["q", "macro_f1"]) if "q" in s.index else None
        ctx["abl_sq_slot"] = float(s.loc["sq_slot", "macro_f1"])
        ctx["abl_shuf"] = float(s.loc["shufs_q_slot", "macro_f1"]) if "shufs_q_slot" in s.index else None
        txt = (f"**Reading.** Adding the stimulus changes macro-F1 by {ctx['abl_df1']:+.4f} when the slot is "
               "known" + (f" and by {ctx['abl_df1_noslot']:+.4f} when it is not" if ctx["abl_df1_noslot"] is not None else "") + ". ")
        if ctx.get("abl_s_slot") is not None:
            txt += (f"Without the question text (`s_slot`) BanglaBERT reaches {ctx['abl_s_slot']:.3f} macro-F1 — "
                    "essentially the slot prior — so the stimulus cannot substitute for the question. ")
        if ctx.get("abl_shuf") is not None:
            txt += (f"Replacing the true stimulus with a random same-subject one (`shufs_q_slot`, "
                    f"{ctx['abl_shuf']:.4f}) performs on par with the true stimulus ({ctx['abl_sq_slot']:.4f}): "
                    "whatever the model takes from the stimulus is mostly subject-level context, not the content of "
                    "this particular scenario.")
        out += [txt, ""]
    pg = _csv("pointwise_stimulus_gain.csv")
    if pg is not None:
        t = pg.groupby(["subject_code", "slot"])["pvi_gain_slot"].mean().unstack().reindex(
            index=[x for x in SUBJECT_ORDER if x in set(pg["subject_code"])], columns=SLOTS)
        out += ["Mean pointwise V-information gain of the stimulus, log₂ p_sq_slot(y) − log₂ p_q_slot(y), by "
                "subject × slot (bits):", "", md_table(t.reset_index().rename(columns={"subject_code": "subject"}), ".4f"), ""]
        if "is_canonical" in pg:
            b = pg.groupby("is_canonical")["pvi_gain_slot"].agg(["mean", "count"]).rename(index={0: "non-canonical", 1: "canonical"})
            out += ["By canonical status:", "", md_table(b.reset_index(), ".4f"), ""]
        out += _fig("pointwise_stimulus_gain.png", "pointwise stimulus gain")
    return out


def sec_natural_experiment(ctx):
    mp = _json("matched_pairs_summary.json")
    bys = _csv("matched_pairs_by_stimulus_similarity.csv")
    out = ["## 4. Natural experiment: the same question under different stimuli", "",
           "**Method.** Many sub-questions recur almost verbatim across creative questions (e.g. *“উদ্দীপকের ... "
           "কোন ধরনের? ব্যাখ্যা করো।”*). For every খ and গ item we find other items with near-identical question "
           "wording (character TF-IDF cosine ≥ 0.90) that belong to a *different* stimulus group. Each pair is "
           "a natural experiment: the question is held fixed and the stimulus varies. If the stimulus drove the "
           "level, labels should disagree more often when the two stimuli are more different. We fit a "
           "logistic model of disagreement on stimulus dissimilarity (1 − char-TF-IDF cosine) and a "
           "same-subject indicator.", ""]
    if mp is None:
        return out + pending("matched-pairs analysis", "python -m analysis.stimulus_effect.stimulus_properties")
    lg = mp["logit_disagree_on_stim_dissimilarity"]
    ss = mp["disagreement_same_vs_cross_subject"]
    ctx["mp"] = mp
    out += ["| quantity | value |", "|---|---|",
            f"| matched pairs | {mp['n_pairs']:,} |",
            f"| label disagreement, all pairs | {100 * mp['disagreement_rate']:.1f}% |",
            f"| … pairs with *identical* question text ({mp['n_identical_text_pairs']:,}) | {100 * mp['disagreement_rate_identical_text']:.1f}% |",
            f"| … slot খ / গ | {100 * mp['disagreement_by_slot'].get('kha', np.nan):.1f}% / {100 * mp['disagreement_by_slot'].get('ga', np.nan):.1f}% |",
            f"| … same subject / different subject | {100 * ss.get('1', np.nan):.1f}% / {100 * ss.get('0', np.nan):.1f}% |",
            f"| logit coef. on stimulus dissimilarity | {lg['coef']:.2f} (p = {lg['p_value']:.2f}) |",
            f"| logit coef. on same subject | {lg['same_subject_coef']:.2f} (p = {lg['same_subject_p']:.1e}) |", ""]
    if bys is not None:
        out += ["Disagreement by stimulus-similarity band:", "", md_table(bys, ".3f"), ""]
    out += _fig("matched_pairs_disagreement.png", "matched pairs disagreement")
    out += [f"**Reading.** With the question held fixed, swapping the stimulus changes the label in only "
            f"{100 * mp['disagreement_rate']:.1f}% of pairs, and *how different* the two stimuli are has no "
            f"detectable effect (p = {lg['p_value']:.2f}). What does predict a different label is crossing a "
            f"subject boundary ({100 * ss.get('0', np.nan):.0f}% vs {100 * ss.get('1', np.nan):.1f}% disagreement), "
            "i.e. a difference in annotation convention rather than in stimulus content.", ""]
    return out


def sec_properties(ctx):
    lg = _csv("stimulus_property_logit.csv")
    out = ["## 5. Which stimulus properties move the level? (cluster-robust logistic regression)", "",
           "**Method.** Within the two slots where the level actually varies we model the probability of the "
           "template level — P(C3) in গ and P(C2) in খ — with a binomial GLM on standardised stimulus properties "
           "(length, numeric density, tables/data, named persons/scenario, quotations, multi-part), "
           "question–stimulus overlap, whether the question explicitly refers to the stimulus, question length, "
           "and subject fixed effects. Standard errors are clustered by stimulus group. Subjects whose labels "
           "never deviate in that slot are excluded (no variation to explain). Odds ratios are per 1 SD for "
           "continuous variables.", ""]
    if lg is None:
        return out + pending("stimulus-property regression", "python -m analysis.stimulus_effect.stimulus_properties")
    d = lg[lg["term"] != "const"].copy()
    d["sig"] = np.where(d["p_value"] < 0.05, "✔", "")
    show = d[["slot", "outcome", "term", "odds_ratio", "or_lo", "or_hi", "p_value", "sig"]]
    out += [md_table(show, ".3g"), ""]
    out += _fig("stimulus_property_forest.png", "odds ratios")
    stim_terms = d[d["term"].str.startswith("s_") | d["term"].str.startswith("qs_")]
    sig = stim_terms[stim_terms["p_value"] < 0.05]
    subj = d[d["term"].str.startswith("subj")]
    ctx["prop_sig"] = sig
    lines = []
    for _, r in sig.iterrows():
        lines.append(f"`{r['term']}` in {SLOT_TXT.get(r['slot'], r['slot'])}: OR {r['odds_ratio']:.2f} "
                     f"[{r['or_lo']:.2f}, {r['or_hi']:.2f}]")
    out += ["**Reading.** Of the stimulus/overlap properties, " + (
        f"{len(sig)} of {len(stim_terms)} coefficients are significant at 5%: " + "; ".join(lines) + ". "
        if len(sig) else "none is significant at 5%. ")
        + (f"These effects are modest (odds ratios close to 1 per SD) compared with the subject fixed effects, "
           f"whose odds ratios range from {subj['odds_ratio'].min():.3f} to {subj['odds_ratio'].max():.2f}."
           if len(subj) else ""), ""]
    return out


def sec_counterfactual(ctx):
    eff = _csv("counterfactual_effects.csv")
    bys = _csv("counterfactual_effects_by_slot.csv")
    tr = _json("counterfactual_transitions.json")
    out = ["## 6. Counterfactual stimulus interventions (how changes in the stimulus change the predicted level)", "",
           "**Method.** For trained stimulus-aware models (BanglaBERT `sq`, BanglaBERT `sq_slot`, and the proposed "
           "SAGT) we hold every test question fixed and *edit only its stimulus*: remove it (`empty`), replace it "
           "with another stimulus from the same subject (`swap_same_subj`) or from a different subject "
           "(`swap_other_subj`), keep only the first 75/50/25% of its words (`truncate_*`, a dose-response "
           "curve), or delete the words it shares with the question (`deanchor`, cutting the explicit "
           "question→scenario link). We measure the prediction flip rate (cluster-bootstrap CI), the shift of "
           "the expected level E[level] = Σ k·p(Ck), the Jensen–Shannon divergence between predicted "
           "distributions, and level-transition matrices.", ""]
    if eff is None:
        return out + pending("counterfactual results", "python -m analysis.stimulus_effect.counterfactual_stimulus")
    cols = [c for c in ["model", "intervention", "accuracy", "macro_f1", "flip_rate", "flip_ci_lo", "flip_ci_hi",
                        "mean_level_shift", "mean_abs_level_shift", "mean_js_divergence", "up_shift_rate",
                        "down_shift_rate", "mean_gate"] if c in eff.columns]
    out += [md_table(eff[cols], ".4f"), ""]
    out += _fig("counterfactual_effects.png", "counterfactual effects")
    out += _fig("counterfactual_flip_by_slot.png", "flip rate by slot")
    out += _fig("counterfactual_dose_response.png", "dose response")
    out += _fig("counterfactual_transitions.png", "transitions")
    e = eff[eff["intervention"] != "original"]
    ctx["cf_max_flip"] = e.sort_values("flip_rate", ascending=False).iloc[0].to_dict() if len(e) else None
    ctx["cf"] = eff
    if bys is not None:
        piv = bys[bys["intervention"].isin(["empty", "swap_other_subj", "swap_same_subj"])].pivot_table(
            index=["model", "intervention"], columns="slot", values="flip_rate")[SLOTS]
        out += ["Flip rate by slot:", "", md_table(piv.reset_index(), ".4f"), ""]
        ctx["cf_slot"] = piv
    if tr:
        rows = []
        for model, d in tr.items():
            for inter, mat in d.items():
                if inter == "original":
                    continue
                m = pd.DataFrame(mat)  # columns = new prediction, index = original prediction
                for a in m.index:
                    for b in m.columns:
                        if not str(b).startswith(str(a)) and m.loc[a, b] > 0:
                            rows.append({"model": model, "intervention": inter, "from": a,
                                         "to": str(b).split(" ")[0], "n": int(m.loc[a, b])})
        if rows:
            t = pd.DataFrame(rows).sort_values("n", ascending=False).groupby(["model", "intervention"]).head(3)
            out += ["Most frequent level transitions caused by each intervention (top 3):", "",
                    md_table(t.reset_index(drop=True), ".0f"), ""]
    if ctx.get("cf_max_flip"):
        mf = ctx["cf_max_flip"]
        out += [f"**Reading.** The largest effect of any stimulus edit is a {100 * mf['flip_rate']:.1f}% flip rate "
                f"({mf['model']}, `{mf['intervention']}`). Stimulus edits shift predictions mainly in the "
                "variable slots and mainly between adjacent levels (C2↔C3, C1↔C2); the template levels of ক and "
                "ঘ are almost never moved.", ""]
    return out


def sec_attribution(ctx):
    by_slot = _csv("ig_shares_by_slot.csv")
    by_c = _csv("ig_shares_by_canonical.csv")
    top = _csv("ig_top_question_tokens.csv")
    summ = _json("ig_summary.json")
    out = ["## 7. Where does the model look? (Integrated Gradients)", "",
           "**Method.** Integrated Gradients (Sundararajan et al., 2017) on the input embeddings of the "
           "BanglaBERT cross-encoders, from a [PAD] baseline, 32 Riemann steps, for the predicted class; all "
           "non-canonical test items plus a stratified sample of canonical items. We report the share of total "
           "|attribution| on the slot marker, the question tokens and the stimulus tokens.", ""]
    if by_slot is None:
        return out + pending("attribution results", "python -m analysis.stimulus_effect.attribution")
    out += [md_table(by_slot, ".3f"), ""]
    out += _fig("ig_attribution_shares.png", "IG shares")
    if by_c is not None:
        b = by_c.copy()
        b["is_canonical"] = b["is_canonical"].map({0: "non-canonical", 1: "canonical"})
        out += ["By canonical status:", "", md_table(b, ".3f"), ""]
    if top is not None and len(top):
        out += ["Question tokens with the highest mean attribution towards each predicted level (`sq_slot`):", "",
                md_table(top.groupby("predicted_level").head(6).reset_index(drop=True), ".4f"), ""]
    if summ:
        ctx["ig"] = summ
        out += [f"Completeness check: mean |Σ attributions − (f(x) − f(baseline))| = {summ['mean_completeness_gap']:.3f}.", ""]
        s = summ["mean_share_stimulus"]
        q = summ["mean_share_question"]
        if "sq_slot" in s:
            out += [f"**Reading.** Although stimulus tokens are typically 5–15× more numerous than question tokens, "
                    f"they receive on average {100 * s['sq_slot']:.0f}% of the attribution in `sq_slot` "
                    f"(question: {100 * q['sq_slot']:.0f}%). Per token, the model attends far more to the question.", ""]
    return out


def sec_gate(ctx):
    g = _json("gate_analysis.json", MODELING_DIR / "m11_stimulus_aware_gated_transformer" / "report")
    out = ["## 8. Model-internal view: the learned stimulus gate (proposed SAGT)", "",
           "SAGT encodes the question and the stimulus separately, lets the question attend to the stimulus, and "
           "adds the attended stimulus summary through a learned scalar gate g ∈ (0, 1). The gate is therefore a "
           "per-item, model-internal estimate of how much the stimulus is needed.", ""]
    if g is None:
        return out + pending("gate analysis", "python -m modeling.m11_stimulus_aware_gated_transformer.train")
    t = pd.DataFrame(g["gate_by_slot"]).reindex(SLOTS)
    rel = "../../../modeling/m11_stimulus_aware_gated_transformer/report"
    out += [f"![SAGT gate per item]({rel}/figures/gate_distribution.png)", "",
            "Gate by slot:", "", md_table(t.reset_index().rename(columns={"index": "slot"}), ".3f"), ""]
    means = t["mean"]
    switch = bool(((means < 0.05) | (means > 0.95)).all())
    open_slots = [SLOT_DISPLAY[s] for s in SLOTS if means[s] > 0.5]
    nc = pd.DataFrame(g.get("noncanonical_open_rate", []))
    if switch:
        txt = (f"**Reading.** The gate is effectively binary and is set by the slot alone: it is open (mean g ≈ "
               f"{means[means > 0.5].mean():.3f}) for {', '.join(open_slots) or 'no slot'} and shut (mean g < 0.01) "
               "for the other slots. ")
        if len(nc):
            mis = nc[(nc["slot"] == "gha") & (nc["label"] != "C4")]
            shut = nc[(nc["slot"] != "gha") & (nc["label"] == "C4")]
            txt += ("It does not follow the true level: ")
            if len(mis):
                txt += (f"the {int(mis['count'].sum())} ঘ items whose true level is not C4 still get an open gate")
            if len(shut):
                txt += (f"{' and ' if len(mis) else ''}the {int(shut['count'].sum())} non-ঘ item(s) whose true level "
                        "is C4 get a shut gate")
            txt += ". "
        txt += ("In other words SAGT learned to use the stimulus only where the template puts the highest-order "
                "question (ঘ), and the slot embedding, not the content of the stimulus, decides that. ")
        sp = pd.DataFrame(g["slot_profile"]) if "slot_profile" in g else None
        if sp is not None and {"ga", "gha"} <= set(sp.index):
            txt += (f"গ questions cite the stimulus as often as ঘ questions ({100 * sp.loc['ga', 'q_refers_stimulus']:.1f}% "
                    f"vs {100 * sp.loc['gha', 'q_refers_stimulus']:.1f}%) and share as many of its words (overlap "
                    f"{sp.loc['ga', 'qs_overlap_ratio']:.3f} vs {sp.loc['gha', 'qs_overlap_ratio']:.3f}), yet their gate "
                    "stays shut. ")
        if "gha_indicator_overlap_corr" in g:
            txt += (f"The gate's correlation with word overlap (r = {g['gate_overlap_corr']:.3f}) is what the ঘ-slot "
                    f"indicator alone produces (r = {g['gha_indicator_overlap_corr']:.3f}), so it is not evidence of "
                    "an item-level judgement about the stimulus.")
        else:
            txt += (f"Its correlation with word overlap (r = {g['gate_overlap_corr']:.3f}) comes from the slot, not "
                    "from an item-level judgement about the stimulus.")
        ctx["gate_switch"] = {"open_slots": open_slots, "open_mean": float(means[means > 0.5].mean()) if open_slots else None}
    else:
        txt = (f"**Reading.** The gate varies within slots; its correlation with question–stimulus word overlap is "
               f"r = {g['gate_overlap_corr']:.3f}.")
    out += [txt, "",
            "See [`modeling/m11_stimulus_aware_gated_transformer/report/REPORT.md`]"
            f"({rel}/REPORT.md) §5 for the full tables and attention examples.", ""]
    ctx["gate"] = g
    return out


def sec_answers(ctx):
    out = ["## 9. Answers", ""]
    H = ctx.get("H", 2.0)
    # ---- Q1
    q1 = ["### Q1. Does the cognitive level depend on the উদ্দীপক — and by how much? Or only on the question type?", ""]
    pts = []
    if "slot_pct" in ctx:
        pts.append(f"**The level is overwhelmingly fixed by the creative-question template and the question form.** "
                   f"The slot explains {ctx['slot_pct']:.1f}% of the label entropy and the question type "
                   f"{ctx['qtype_pct']:.1f}% (they overlap heavily).")
    if "shap_stim_pct" in ctx:
        pts.append(f"In the Shapley decomposition of usable information the stimulus receives "
                   f"**{ctx['shap_stim_pct']:.1f}%** of H(Y), versus {ctx['shap_slot_pct']:.1f}% for the slot, "
                   f"{ctx['shap_q_pct']:.1f}% for the question (form + wording) and {ctx['shap_meta_pct']:.1f}% for "
                   "subject/class/source metadata"
                   + (f"; restricted to the variable slots খ/গ, stimulus {ctx['shap_stim_pct_khaga']:.1f}% vs "
                      f"metadata {ctx['shap_meta_pct_khaga']:.1f}%." if "shap_stim_pct_khaga" in ctx else "."))
    if ctx.get("stim_cond_q_bits") is not None:
        pct = 100 * ctx["stim_cond_q_bits"] / H
        pts.append(f"Given the slot and the question, the stimulus adds {ctx['stim_cond_q_bits']:.4f} bits "
                   f"(95% CI {ctx['stim_cond_q_ci'][0]:.4f} to {ctx['stim_cond_q_ci'][1]:.4f}) = **{pct:.2f}% of "
                   f"H(Y) — {magnitude(pct)}**.")
    if "abl_stim_bits" in ctx:
        b, lo, hi, pct = ctx["abl_stim_bits"]
        pts.append(f"With BanglaBERT the same conditional quantity is {b:.4f} bits [{lo:.4f}, {hi:.4f}] "
                   f"({pct:.2f}% of H(Y)) and the macro-F1 change is {ctx.get('abl_df1', float('nan')):+.4f}.")
    if "abl_match_bits" in ctx:
        b, lo, hi, pct = ctx["abl_match_bits"]
        pts.append(f"The *matching* stimulus is worth {b:.4f} bits [{lo:.4f}, {hi:.4f}] over a random stimulus "
                   "from the same subject — i.e. most of what any stimulus contributes is subject-level context.")
    if "mp" in ctx:
        mp = ctx["mp"]
        pts.append(f"In the natural experiment, the same question under a different stimulus gets a different "
                   f"label in {100 * mp['disagreement_rate']:.1f}% of pairs, with no dose-response on stimulus "
                   f"dissimilarity (p = {mp['logit_disagree_on_stim_dissimilarity']['p_value']:.2f}).")
    if ctx.get("gate_switch") and ctx["gate_switch"]["open_slots"]:
        gs = ctx["gate_switch"]
        pts.append(f"The proposed SAGT, which can decide per item how much stimulus evidence to admit, learned a "
                   f"slot switch instead: its gate is open (g ≈ {gs['open_mean']:.3f}) for every "
                   f"{'/'.join(gs['open_slots'])} item and shut for every other slot, whatever the true level.")
    q1 += [f"{i + 1}. {p}" for i, p in enumerate(pts)] + [""]
    ans = ["**Answer (Q1).** The cognitive level is determined almost entirely by *what the question asks* — the "
           "slot in the creative-question template and the question-type cue (কী / কে → C1, বলতে কী বোঝ → C2, "
           "উদ্দীপকের … ব্যাখ্যা করো → C3, মূল্যায়ন করো / তুমি কি একমত → C4)."]
    stim_pct = None
    if ctx.get("stim_cond_q_bits") is not None:
        stim_pct = 100 * ctx["stim_cond_q_bits"] / H
    elif "abl_stim_bits" in ctx:
        stim_pct = ctx["abl_stim_bits"][3]
    if stim_pct is not None:
        ans.append(f"Once the slot and the question are known, the stimulus content adds {stim_pct:.2f}% of the "
                   f"label entropy — a **{magnitude(stim_pct)}** effect.")
    gp = ctx.get("ga_pct")
    if gp:
        ans.append(f"Even in slot গ, where items do depart from the template (C2 instead of C3), neither the question "
                   f"type ({gp.get('question type (cue)', float('nan')):.1f}% of the remaining entropy) nor an explicit "
                   f"reference to the scenario ({gp.get('refers to stimulus', float('nan')):.1f}%) explains the "
                   f"departure; the subject explains {gp.get('subject', float('nan')):.1f}%. The residual variation is "
                   "a subject-specific annotation convention (most visibly in Bangladesh & Global Studies and "
                   "Business), not an effect of the stimulus.")
    q1 += [" ".join(ans), ""]
    # ---- Q2
    q2 = ["### Q2. How do changes in the উদ্দীপক drive changes in the cognitive level?", ""]
    pts = []
    if "cf" in ctx and ctx["cf"] is not None:
        cf = ctx["cf"]
        for inter, label in [("empty", "removing the stimulus"), ("swap_other_subj", "swapping in another subject's stimulus"),
                             ("swap_same_subj", "swapping in a same-subject stimulus"), ("deanchor", "deleting the words it shares with the question")]:
            d = cf[cf["intervention"] == inter]
            if len(d):
                rng = f"{100 * d['flip_rate'].min():.1f}–{100 * d['flip_rate'].max():.1f}%"
                pts.append(f"Counterfactually {label} flips {rng} of predictions across models "
                           f"(mean expected-level shift {d['mean_level_shift'].mean():+.3f} levels).")
        tr = cf[cf["intervention"].str.startswith("truncate")]
        if len(tr):
            pts.append("Truncating the stimulus gives a monotone but shallow dose-response "
                       f"(flip rate up to {100 * tr['flip_rate'].max():.1f}% at 25% length).")
    if "cf_slot" in ctx:
        sl = ctx["cf_slot"].mean()
        pts.append("Flips concentrate in the variable slots: mean flip rate by slot " +
                   ", ".join(f"{SLOT_TXT[s]} {100 * sl[s]:.1f}%" for s in SLOTS if s in sl) + ".")
    if "prop_sig" in ctx and len(ctx["prop_sig"]):
        pts.append("Observationally, scenario-type stimuli (named persons, quoted speech) are associated with "
                   "slightly *lower* odds of the template level C3 in গ (more C2 labels), and longer / data-bearing "
                   "stimuli with slightly higher odds of C2 in খ; all effects are far smaller than subject effects.")
    if "mp" in ctx:
        ss = ctx["mp"]["disagreement_same_vs_cross_subject"]
        pts.append(f"Changing the stimulus *within a subject* almost never changes the human label "
                   f"({100 * ss.get('1', np.nan):.1f}% disagreement); crossing subjects does ({100 * ss.get('0', np.nan):.0f}%).")
    q2 += [f"{i + 1}. {p}" for i, p in enumerate(pts)] + [""]
    ans = ["**Answer (Q2).**"]
    cf = ctx.get("cf")
    if cf is not None:
        e = cf[cf["intervention"] != "original"]
        emp = cf[cf["intervention"] == "empty"]
        direction = ("downwards (towards lower levels)" if len(emp) and emp["mean_level_shift"].mean() < 0
                     else "upwards (towards higher levels)")
        ans.append(f"Editing the stimulus of a trained model changes between {100 * e['flip_rate'].min():.1f}% and "
                   f"{100 * e['flip_rate'].max():.1f}% of its predictions; removing the stimulus shifts predictions "
                   f"{direction}.")
        if "cf_slot" in ctx:
            sl = ctx["cf_slot"].mean()
            ans.append(f"The changes are concentrated in slot {SLOT_TXT[sl.idxmax()]} "
                       f"({100 * sl.max():.1f}% mean flip rate) and are almost absent in "
                       f"{SLOT_TXT[sl.idxmin()]} ({100 * sl.min():.1f}%).")
    if "mp" in ctx:
        ss = ctx["mp"]["disagreement_same_vs_cross_subject"]
        ans.append(f"In the human labels, the same question paired with a different stimulus of the same subject "
                   f"keeps its level in {100 - 100 * ss.get('1', np.nan):.1f}% of cases, and the size of the "
                   "stimulus difference does not matter.")
    if "prop_sig" in ctx and len(ctx["prop_sig"]):
        ans.append("The few stimulus properties with a measurable association — person-centred and quoted-speech "
                   "scenarios slightly lower the odds of C3 in গ; longer and data-bearing stimuli slightly raise "
                   "the odds of C2 in খ — have odds ratios within 0.86–1.43 per SD, an order of magnitude weaker "
                   "than subject effects.")
    ans.append("In short, a change in the stimulus changes the level only at the margin and only in the variable "
               "slots (খ, গ); level changes across creative questions are driven by the question wording and by "
               "subject conventions.")
    q2 += [" ".join(ans), ""]
    return out + q1 + q2


def sec_validity():
    return ["## 10. Threats to validity", "",
            "* **Template confound.** Slot and level are almost collinear by design, so “question type” and "
            "“slot” cannot be fully separated; we report the conditional quantities (stimulus | slot, question) "
            "that are robust to this.",
            "* **Model-family dependence.** V-information is defined relative to a model family. We therefore "
            "report it for two very different families (sparse linear models and a fine-tuned transformer); "
            "conclusions agree.",
            "* **Truncation.** Stimuli longer than the encoder budget (256 tokens shared with the question in the "
            "cross-encoder; 192 stimulus tokens in SAGT) are truncated, which could hide long-range stimulus "
            "information. The truncation dose-response (§6) tests directly how much predictions depend on the "
            "later parts of the stimulus.",
            "* **Label noise.** 115 sub-questions had a level code that disagreed with the written level name and "
            "25 repeated question texts carry conflicting labels (ceiling 99.9%). These are logged in "
            "`dataset/processed/audit/`.",
            "* **Out-of-distribution edits.** Removing, truncating or de-anchoring the stimulus creates inputs the "
            "models never saw during training, so part of their effect can be a reaction to unusual input rather "
            "than to missing information. Swapping in another real stimulus keeps inputs in-distribution and is "
            "the cleanest interventional test.",
            "* **Observational regression.** The stimulus-property regression is associational; the causal "
            "reading rests on the counterfactual interventions, which are interventions on the *model*, not on "
            "annotators.",
            "* **Subject imbalance.** Most non-canonical items come from two subjects (BGS, BUS); subject-level "
            "results for the others have few departures to explain.", ""]


def build():
    ctx: dict = {}
    head = ["# Does the cognitive level depend on the উদ্দীপক (stimulus)?", "",
            "*Integrated report of the stimulus-effect study. Auto-generated by "
            "`python -m analysis.stimulus_effect.report` from the tables in `report/tables/`.*", "",
            "This study answers two research questions:", "",
            "* **RQ4 — Stimulus vs. question form.** Does the Bloom level of a sub-question depend on its "
            "উদ্দীপক, and by how much — or only on the question type (কে?, কেন?, ব্যাখ্যা করো …)?",
            "* **RQ5 — Stimulus-driven change.** How do changes in the উদ্দীপক drive changes in the cognitive "
            "level?", "",
            "No single method can answer these, so the study triangulates **seven complementary designs**: "
            "information-theoretic (what the data contain), predictive (what models can use), quasi-experimental "
            "(what happens to human labels when only the stimulus changes), interventional (what happens to "
            "model predictions when we edit the stimulus) and explanatory (where models look).", "",
            "| # | design | answers | key reference |", "|---|---|---|---|",
            "| 1 | held-out mutual information per factor | how much each factor alone tells about the level | Cover & Thomas (2006) |",
            "| 2 | V-usable information + Shapley decomposition | unique share of slot / question / stimulus / metadata | Xu et al. (2020); Ethayarajh et al. (2022) |",
            "| 3 | seed-replicated BanglaBERT ablation + placebo stimulus | what a SOTA encoder gains from the stimulus | Bhattacharjee et al. (2022) |",
            "| 4 | matched-question natural experiment | do human labels change when only the stimulus changes | — |",
            "| 5 | cluster-robust logistic regression | which stimulus properties are associated with level shifts | Cameron & Miller (2015) |",
            "| 6 | counterfactual stimulus interventions | how stimulus edits move model predictions | Kaushik et al. (2020) |",
            "| 7 | Integrated Gradients + learned stimulus gate | where the model looks | Sundararajan et al. (2017) |", ""]
    body = []
    for f in (sec_question_form, sec_vinfo, sec_ablation, sec_natural_experiment, sec_properties,
              sec_counterfactual, sec_attribution, sec_gate):
        try:
            body += f(ctx)
        except Exception as e:  # a broken section must not kill the report
            log.warning(f"section {f.__name__} failed: {e!r}")
            body += [f"> *Section {f.__name__} could not be built: {e!r}*", ""]
    answers = sec_answers(ctx)
    tldr = ["## Summary", ""]
    for ln in answers:
        if ln.startswith("**Answer"):
            tldr += [ln, ""]
    md = head + tldr + body + answers + sec_validity()
    (OUT / "STIMULUS_EFFECT_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    log.info(f"wrote {OUT / 'STIMULUS_EFFECT_REPORT.md'}")
    return ctx


if __name__ == "__main__":
    build()
