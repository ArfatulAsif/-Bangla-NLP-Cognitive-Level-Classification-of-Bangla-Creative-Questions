"""Experiment protocol + automatic report generation shared by all models.

Every model folder only defines *how to fit and predict*; this module defines
*what is run and how it is reported*, so results are comparable by construction.

Scopes
------
combined     train on all subjects (train split), early-stop on val split,
             test on the test split -> overall metrics + per-subject breakdown
per_subject  train/val/test restricted to one subject (subject-specific model)
loso         leave-one-subject-out: train on the other subjects, test on ALL
             items of the held-out subject (cross-domain generalisation)

Every run is cached in ``artifacts/predictions/<model>/<scope>/<subset>/<setting>/seed<k>.npz``
so reports can be regenerated (``--report-only``) and analyses can reuse runs.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from modeling.common import plotting
from modeling.common.data import load_split
from modeling.common.metrics import cluster_bootstrap_ci, compute_metrics
from utils import paths
from utils.constants import LABELS, MAIN_SETTINGS, SETTING_DESCRIPTIONS, SUBJECT_NAME, SUBJECT_ORDER
from utils.io import get_logger, inject_markdown, md_table, save_json, set_seed

log = get_logger("experiment")


class BaseClassifier:
    """Interface every model implements."""

    name = "base"

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame, setting: str) -> dict:
        raise NotImplementedError

    def predict_proba(self, df: pd.DataFrame, setting: str) -> np.ndarray:
        raise NotImplementedError

    def save(self, path: Path) -> None:  # optional
        pass

    def hyperparameters(self) -> dict:
        return {}


@dataclass
class SuiteConfig:
    model_key: str
    display_name: str
    settings: list = field(default_factory=lambda: list(MAIN_SETTINGS))
    scopes: list = field(default_factory=lambda: ["combined", "per_subject", "loso"])
    per_subject_settings: list | None = None
    loso_settings: list | None = None
    min_subject_train_items: int = 0
    seeds: list = field(default_factory=lambda: [42])
    save_checkpoint_settings: list = field(default_factory=list)
    quick: bool = False
    force: bool = False
    report_only: bool = False
    description: str = ""

    @property
    def model_dir(self) -> Path:
        return paths.MODELING_DIR / self.model_key

    @property
    def report_dir(self) -> Path:
        return self.model_dir / ("report_quick" if self.quick else "report")


def add_common_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--settings", nargs="+", default=None, help=f"subset of {MAIN_SETTINGS}")
    ap.add_argument("--scopes", nargs="+", default=None, help="combined per_subject loso")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="tiny subsample smoke test (writes report_quick/)")
    ap.add_argument("--force", action="store_true", help="ignore cached predictions and retrain")
    ap.add_argument("--report-only", action="store_true", help="only rebuild the report from cached runs")
    return ap


def apply_args(cfg: SuiteConfig, a) -> SuiteConfig:
    if a.settings:
        cfg.settings = a.settings
    if a.scopes:
        cfg.scopes = a.scopes
    if a.seeds:
        cfg.seeds = a.seeds
    cfg.quick, cfg.force, cfg.report_only = a.quick, a.force, a.report_only
    return cfg


# ----------------------------------------------------------------------------- runs
def _cache_path(cfg: SuiteConfig, scope: str, subset: str, setting: str, seed: int) -> Path:
    root = paths.PREDICTION_CACHE_DIR / ("quick" if cfg.quick else "full")
    return root / cfg.model_key / scope / subset / setting / f"seed{seed}.npz"


def _subsample(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    if len(df) <= n:
        return df
    q = df["qid"].drop_duplicates().sample(frac=1, random_state=seed)
    keep, tot = [], 0
    sizes = df.groupby("qid").size()
    for qid in q:
        keep.append(qid)
        tot += sizes[qid]
        if tot >= n:
            break
    return df[df["qid"].isin(keep)].reset_index(drop=True)


def _unit_data(scope: str, subset: str, splits: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tr, va, te = splits["train"], splits["val"], splits["test"]
    if scope == "combined":
        return tr, va, te
    if scope == "per_subject":
        f = lambda d: d[d["subject_code"] == subset].reset_index(drop=True)  # noqa: E731
        return f(tr), f(va), f(te)
    if scope == "loso":
        o = lambda d: d[d["subject_code"] != subset].reset_index(drop=True)  # noqa: E731
        held = pd.concat([tr, va, te])
        return o(tr), o(va), held[held["subject_code"] == subset].reset_index(drop=True)
    raise ValueError(scope)


def run_unit(cfg, factory, scope, subset, setting, seed, splits) -> dict | None:
    cp = _cache_path(cfg, scope, subset, setting, seed)
    meta_path = cp.with_suffix(".json")
    if cp.exists() and meta_path.exists() and not cfg.force:
        z = np.load(cp, allow_pickle=True)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {"test_ids": list(z["test_ids"]), "proba": z["proba"], "val_ids": list(z["val_ids"]),
                "val_proba": z["val_proba"], **meta}
    if cfg.report_only:
        return None
    tr, va, te = _unit_data(scope, subset, splits)
    if cfg.quick:
        tr, va, te = _subsample(tr, 800, seed), _subsample(va, 300, seed), _subsample(te, 300, seed)
    if len(tr) == 0 or len(te) == 0:
        return None
    set_seed(seed)
    model = factory(seed)
    log.info(f"[{cfg.model_key}] scope={scope} subset={subset} setting={setting} seed={seed} "
             f"n_train={len(tr)} n_val={len(va)} n_test={len(te)}")
    t0 = time.time()
    fit_out = model.fit(tr, va, setting) or {}
    train_time = time.time() - t0
    t1 = time.time()
    proba = model.predict_proba(te, setting)
    infer_time = time.time() - t1
    val_proba = model.predict_proba(va, setting) if len(va) else np.zeros((0, len(LABELS)))
    if scope == "combined" and setting in cfg.save_checkpoint_settings and not cfg.quick and seed == cfg.seeds[0]:
        ck = paths.ensure_dir(paths.CHECKPOINT_DIR / cfg.model_key / setting)
        model.save(ck)
        log.info(f"  checkpoint saved -> {ck}")
    meta = {"history": fit_out.get("history", []), "info": fit_out.get("info", {}), "train_time_s": train_time,
            "inference_time_s": infer_time, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
            "hyperparameters": model.hyperparameters()}
    cp.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cp, test_ids=np.array(te["item_id"]), proba=proba, val_ids=np.array(va["item_id"]),
                        val_proba=val_proba)
    meta_path.write_text(json.dumps(meta, default=float, ensure_ascii=False), encoding="utf-8")
    del model
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass
    return {"test_ids": list(te["item_id"]), "proba": proba, "val_ids": list(va["item_id"]), "val_proba": val_proba, **meta}


# ----------------------------------------------------------------------------- reporting helpers
def _evaluate(res: dict, lookup: pd.DataFrame, with_ci: bool = True) -> tuple[dict, pd.DataFrame]:
    d = lookup.loc[res["test_ids"]]
    y = d["label_id"].to_numpy()
    proba = np.asarray(res["proba"])
    pred = proba.argmax(1)
    m = compute_metrics(y, pred, proba, slots=d["slot"].tolist())
    if with_ci:
        m.update(cluster_bootstrap_ci(y, pred, d["qid"].to_numpy(), n_boot=1000))
    pred_df = pd.DataFrame({"item_id": res["test_ids"], "qid": d["qid"].values, "subject": d["subject_code"].values,
                            "slot": d["slot"].values, "true": [LABELS[i] for i in y],
                            "pred": [LABELS[i] for i in pred], **{f"p_{l}": proba[:, i] for i, l in enumerate(LABELS)}})
    return m, pred_df


def _row(setting, seed, m, extra=None):
    r = {"setting": setting, "seed": seed, "n": m["n"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
         "weighted_f1": m["weighted_f1"], "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
         "mcc": m["mcc"], "qwk": m["qwk"], "mae_level": m["mae_level"], "log_loss": m.get("log_loss", np.nan),
         "ece": m.get("ece", np.nan), "n_noncanonical": m.get("n_noncanonical", 0),
         "noncanonical_accuracy": m.get("noncanonical_accuracy", np.nan),
         "canonical_accuracy": m.get("canonical_accuracy", np.nan)}
    if "macro_f1_ci" in m:
        r["macro_f1_ci_lo"], r["macro_f1_ci_hi"] = m["macro_f1_ci"]
        r["accuracy_ci_lo"], r["accuracy_ci_hi"] = m["accuracy_ci"]
    for l in LABELS:
        r[f"f1_{l}"] = m["per_class"][l]["f1"]
    if extra:
        r.update(extra)
    return r


def _fmt_ci(r):
    if "macro_f1_ci_lo" in r and not pd.isna(r.get("macro_f1_ci_lo")):
        return f"{r['macro_f1']:.4f} [{r['macro_f1_ci_lo']:.3f}, {r['macro_f1_ci_hi']:.3f}]"
    return f"{r['macro_f1']:.4f}"


# ----------------------------------------------------------------------------- main entry
def run_suite(cfg: SuiteConfig, factory: Callable[[int], BaseClassifier], readme_intro_check: bool = True) -> dict:
    splits = {s: load_split(s) for s in ("train", "val", "test")}
    lookup = pd.concat(splits.values()).set_index("item_id")
    rep = paths.ensure_dir(cfg.report_dir)
    figs = paths.ensure_dir(rep / "figures")
    preds_dir = paths.ensure_dir(rep / "predictions")
    subjects = [s for s in SUBJECT_ORDER if s in set(lookup["subject_code"])]
    ps_settings = cfg.per_subject_settings or cfg.settings
    loso_settings = cfg.loso_settings or cfg.settings

    combined_rows, subj_eval_rows, ps_rows, loso_rows = [], [], [], []
    best_runs: dict[str, dict] = {}
    train_info: dict[str, dict] = {}

    # ---------------- combined
    if "combined" in cfg.scopes:
        for setting in cfg.settings:
            for seed in cfg.seeds:
                res = run_unit(cfg, factory, "combined", "ALL", setting, seed, splits)
                if res is None:
                    continue
                m, pdf = _evaluate(res, lookup)
                combined_rows.append(_row(setting, seed, m, {"train_time_s": res["train_time_s"],
                                                            "inference_time_s": res["inference_time_s"]}))
                if seed == cfg.seeds[0]:
                    best_runs[setting] = {"res": res, "metrics": m, "pred": pdf}
                    train_info[setting] = {k: res[k] for k in ("history", "info", "train_time_s", "n_train", "n_val",
                                                               "n_test", "hyperparameters")}
                    pdf.to_csv(preds_dir / f"combined_{setting}.csv", index=False, encoding="utf-8")
                    for subj in subjects + ["ALL"]:
                        sd = pdf if subj == "ALL" else pdf[pdf["subject"] == subj]
                        if not len(sd):
                            continue
                        ys = sd["true"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
                        ps = sd["pred"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
                        sm = compute_metrics(ys, ps, sd[[f"p_{l}" for l in LABELS]].to_numpy(), slots=sd["slot"].tolist())
                        subj_eval_rows.append(_row(setting, seed, sm, {"subject": subj}))

    # ---------------- per subject
    if "per_subject" in cfg.scopes:
        for setting in ps_settings:
            for subj in subjects:
                n_train = int((splits["train"]["subject_code"] == subj).sum())
                if n_train < cfg.min_subject_train_items:
                    log.info(f"  skip per-subject {subj} ({n_train} < {cfg.min_subject_train_items} train items)")
                    continue
                res = run_unit(cfg, factory, "per_subject", subj, setting, cfg.seeds[0], splits)
                if res is None:
                    continue
                m, _ = _evaluate(res, lookup, with_ci=False)
                ps_rows.append(_row(setting, cfg.seeds[0], m, {"subject": subj, "n_train": res["n_train"]}))

    # ---------------- leave-one-subject-out
    if "loso" in cfg.scopes:
        for setting in loso_settings:
            for subj in subjects:
                res = run_unit(cfg, factory, "loso", subj, setting, cfg.seeds[0], splits)
                if res is None:
                    continue
                m, _ = _evaluate(res, lookup, with_ci=False)
                loso_rows.append(_row(setting, cfg.seeds[0], m, {"subject": subj, "n_train": res["n_train"]}))

    combined = pd.DataFrame(combined_rows)
    subj_eval = pd.DataFrame(subj_eval_rows)
    ps = pd.DataFrame(ps_rows)
    loso = pd.DataFrame(loso_rows)
    for name, df in [("results_combined", combined), ("results_per_subject_eval", subj_eval),
                     ("results_per_subject_trained", ps), ("results_loso", loso)]:
        if len(df):
            df.to_csv(rep / f"{name}.csv", index=False)

    summary = build_report(cfg, combined, subj_eval, ps, loso, best_runs, train_info, figs, rep)
    return summary


def _agg_seeds(combined: pd.DataFrame) -> pd.DataFrame:
    if combined.empty:
        return combined
    num = combined.drop(columns=["seed"]).groupby("setting", sort=False)
    mean = num.mean(numeric_only=True)
    if combined["seed"].nunique() > 1:
        std = num.std(numeric_only=True)
        mean["macro_f1_std"] = std["macro_f1"]
        mean["accuracy_std"] = std["accuracy"]
        mean["n_seeds"] = combined.groupby("setting")["seed"].nunique()
    return mean.reset_index()


def build_report(cfg, combined, subj_eval, ps, loso, best_runs, train_info, figs, rep) -> dict:
    agg = _agg_seeds(combined)
    md = [f"# {cfg.display_name} - Training & Testing Report",
          f"_Auto-generated by `python -m modeling.{cfg.model_key}.train` on {time.strftime('%Y-%m-%d %H:%M')}"
          f"{' (QUICK smoke-test subsample)' if cfg.quick else ''}._", ""]
    if cfg.description:
        md += [cfg.description, ""]

    # ---- training report
    md += ["## 1. Training report", ""]
    if train_info:
        first = next(iter(train_info.values()))
        md += [f"* Training items: **{first['n_train']:,}**, validation items: **{first['n_val']:,}**, "
               f"test items: **{first['n_test']:,}** (split by stimulus group; see `preprocessing/README.md`).",
               f"* Seeds: {cfg.seeds}.", "", "**Hyper-parameters**", "", "```json",
               json.dumps(first["hyperparameters"], indent=2, ensure_ascii=False, default=str), "```", ""]
        rows = []
        for s, ti in train_info.items():
            h = ti["history"]
            best = max(h, key=lambda r: r.get("val_macro_f1", -1)) if h else {}
            rows.append({"setting": s, "train_time_s": ti["train_time_s"], "epochs_run": len(h) if h else "-",
                         "best_epoch": best.get("epoch", "-"), "best_val_macro_f1": best.get("val_macro_f1", np.nan),
                         **{k: v for k, v in (ti.get("info") or {}).items() if isinstance(v, (int, float, str))}})
        md += [md_table(pd.DataFrame(rows), ".4f"), ""]
        for s, ti in train_info.items():
            p = plotting.training_curves(ti["history"], f"{cfg.display_name} - training curves ({s})",
                                         figs / f"training_curves_{s}.png")
            if p:
                md += [f"![curves {s}](figures/{p.name})", ""]

    # ---- testing report
    md += ["## 2. Testing report (combined model, all subjects)", ""]
    if len(agg):
        show = agg.copy()
        show["macro_f1 [95% CI]"] = [_fmt_ci(r) for _, r in show.iterrows()]
        cols = ["setting", "accuracy", "macro_f1 [95% CI]", "weighted_f1", "qwk", "mae_level", "log_loss",
                "noncanonical_accuracy", "canonical_accuracy"]
        if "macro_f1_std" in show:
            cols.insert(3, "macro_f1_std")
        md += ["Settings: " + "; ".join(f"`{s}` = {SETTING_DESCRIPTIONS[s]}" for s in show["setting"]), "",
               md_table(show[cols], ".4f"), "",
               "`noncanonical_accuracy` = accuracy on the items whose label differs from the NCTB slot template "
               "(the hard, informative cases); `canonical_accuracy` = accuracy on template-following items.", ""]
        plotting.settings_comparison(agg, f"{cfg.display_name}: macro-F1 by input setting (95% cluster-bootstrap CI)",
                                     figs / "settings_macro_f1.png")
        md += ["![settings](figures/settings_macro_f1.png)", ""]
        if agg["noncanonical_accuracy"].notna().any():
            plotting.settings_comparison(agg, f"{cfg.display_name}: accuracy on non-canonical items",
                                         figs / "settings_noncanonical.png", metric="noncanonical_accuracy")
            md += ["![noncanonical](figures/settings_noncanonical.png)", ""]

    for s, br in best_runs.items():
        m, pdf = br["metrics"], br["pred"]
        y = pdf["true"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
        p = pdf["pred"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
        plotting.confusion(y, p, f"{cfg.display_name} - confusion matrix ({s})", figs / f"confusion_{s}.png")
        plotting.per_class_bars(m, f"Per-class precision / recall / F1 ({s})", figs / f"per_class_{s}.png")
        plotting.reliability(y, pdf[[f"p_{l}" for l in LABELS]].to_numpy(), f"Calibration ({s})", figs / f"calibration_{s}.png")
        pc = pd.DataFrame(m["per_class"]).T.reset_index().rename(columns={"index": "level"})
        dep_rate, dep_prec = m.get("pred_departure_rate", 0) or 0, m.get("departure_precision")
        if dep_rate > 0 and dep_prec is not None and np.isfinite(dep_prec):
            departure = (f"the model departs from the slot template on {100*dep_rate:.2f}% of items "
                         f"and is right {100*dep_prec:.1f}% of those times.")
        else:
            departure = "the model never departs from the slot template."
        md += [f"### Setting `{s}` - {SETTING_DESCRIPTIONS[s]}", "",
               f"Accuracy **{m['accuracy']:.4f}**, macro-F1 **{m['macro_f1']:.4f}** "
               f"(95% CI {m['macro_f1_ci'][0]:.3f}-{m['macro_f1_ci'][1]:.3f}), QWK {m['qwk']:.4f}, MCC {m['mcc']:.4f}, "
               f"log-loss {m.get('log_loss', float('nan')):.4f}, ECE {m.get('ece', float('nan')):.4f}. "
               f"Non-canonical items: {m.get('n_noncanonical', 0)}, accuracy on them "
               f"{m.get('noncanonical_accuracy', float('nan')):.4f}; {departure}",
               "", md_table(pc, ".4f"), "",
               f"![cm](figures/confusion_{s}.png)", "", f"![pc](figures/per_class_{s}.png)", "",
               f"![cal](figures/calibration_{s}.png)", ""]

    # ---- per subject (combined model)
    if len(subj_eval):
        md += ["## 3. Per-subject results", "", "### 3.1 Combined model evaluated on each subject's test items", ""]
        piv = subj_eval.pivot_table(index="subject", columns="setting", values="macro_f1").reindex(
            [s for s in SUBJECT_ORDER + ["ALL"] if s in set(subj_eval["subject"])])
        piv = piv[[s for s in cfg.settings if s in piv.columns]]
        md += ["Macro-F1:", "", md_table(piv.reset_index(), ".4f"), ""]
        piva = subj_eval.pivot_table(index="subject", columns="setting", values="accuracy").reindex(piv.index)[piv.columns]
        md += ["Accuracy:", "", md_table(piva.reset_index(), ".4f"), ""]
        nn = subj_eval[subj_eval["setting"] == piv.columns[-1]][["subject", "n", "n_noncanonical", "noncanonical_accuracy"]]
        md += [f"Non-canonical items per subject (setting `{piv.columns[-1]}`):", "", md_table(nn, ".4f"), ""]
        plotting.per_subject_bars(piv.reset_index(), list(piv.columns), [SETTING_DESCRIPTIONS[c] for c in piv.columns],
                                  f"{cfg.display_name}: macro-F1 per subject (combined model)", figs / "per_subject_macro_f1.png",
                                  colors=[plotting.SETTING_COLORS[c] for c in piv.columns])
        md += ["![per-subject](figures/per_subject_macro_f1.png)", ""]
    if len(ps):
        md += ["### 3.2 Subject-specific models (trained and tested within one subject)", ""]
        md += [md_table(ps[["subject", "setting", "n_train", "n", "accuracy", "macro_f1", "qwk", "noncanonical_accuracy"]], ".4f"), ""]
        for s in ps["setting"].unique():
            a = ps[ps["setting"] == s][["subject", "macro_f1"]].rename(columns={"macro_f1": "subject-specific"})
            if len(subj_eval):
                b = subj_eval[subj_eval["setting"] == s][["subject", "macro_f1"]].rename(columns={"macro_f1": "combined"})
                a = a.merge(b, on="subject", how="left")
                plotting.per_subject_bars(a, ["combined", "subject-specific"], ["combined model", "subject-specific model"],
                                          f"Combined vs subject-specific training ({s})", figs / f"combined_vs_subject_{s}.png")
                md += [f"![cvs](figures/combined_vs_subject_{s}.png)", ""]
    if len(loso):
        md += ["### 3.3 Leave-one-subject-out (cross-subject generalisation)", "",
               "Model trained on all *other* subjects and tested on every item of the held-out subject.", "",
               md_table(loso[["subject", "setting", "n_train", "n", "accuracy", "macro_f1", "qwk", "noncanonical_accuracy"]], ".4f"), ""]
        for s in loso["setting"].unique():
            a = loso[loso["setting"] == s][["subject", "macro_f1"]].rename(columns={"macro_f1": "loso"})
            if len(subj_eval):
                b = subj_eval[subj_eval["setting"] == s][["subject", "macro_f1"]].rename(columns={"macro_f1": "in-domain"})
                a = a.merge(b, on="subject", how="left")
                plotting.per_subject_bars(a, ["in-domain", "loso"], ["in-domain (combined)", "held-out subject (LOSO)"],
                                          f"In-domain vs unseen-subject performance ({s})", figs / f"loso_{s}.png",
                                          colors=[plotting.CATEGORICAL[0], plotting.CATEGORICAL[1]])
                md += [f"![loso](figures/loso_{s}.png)", ""]

    md += ["## 4. Files", "", "* `results_combined.csv` - one row per (setting, seed)",
           "* `results_per_subject_eval.csv` - combined model broken down by subject",
           "* `results_per_subject_trained.csv`, `results_loso.csv` - subject-specific and LOSO runs",
           "* `predictions/combined_<setting>.csv` - per-item predictions and class probabilities", ""]
    (rep / "REPORT.md").write_text("\n".join(md), encoding="utf-8")

    # ---- README injection + machine-readable summary
    summary = {"model_key": cfg.model_key, "display_name": cfg.display_name, "quick": cfg.quick,
               "combined": agg.to_dict(orient="records") if len(agg) else [],
               "per_subject_eval": subj_eval.to_dict(orient="records") if len(subj_eval) else [],
               "per_subject_trained": ps.to_dict(orient="records") if len(ps) else [],
               "loso": loso.to_dict(orient="records") if len(loso) else []}
    save_json(summary, rep / "summary.json")
    if not cfg.quick and len(agg):
        rd = "report"
        lines = ["## Results (auto-generated)", "",
                 f"Full training & testing report: [`{rd}/REPORT.md`]({rd}/REPORT.md)", ""]
        t = agg[["setting", "accuracy", "macro_f1", "qwk", "noncanonical_accuracy"]].copy()
        t["macro_f1 [95% CI]"] = [_fmt_ci(r) for _, r in agg.iterrows()]
        lines += [md_table(t[["setting", "accuracy", "macro_f1 [95% CI]", "qwk", "noncanonical_accuracy"]], ".4f"), ""]
        if len(subj_eval):
            last = [s for s in cfg.settings if s in set(subj_eval["setting"])]
            piv = subj_eval.pivot_table(index="subject", columns="setting", values="macro_f1").reindex(
                [s for s in SUBJECT_ORDER + ["ALL"] if s in set(subj_eval["subject"])])[last]
            lines += ["Per-subject macro-F1 (combined model):", "", md_table(piv.reset_index(), ".4f"), ""]
        lines += [f"![settings]({rd}/figures/settings_macro_f1.png)", ""]
        if (cfg.report_dir / "figures" / "per_subject_macro_f1.png").exists():
            lines += [f"![per-subject]({rd}/figures/per_subject_macro_f1.png)", ""]
        inject_markdown(cfg.model_dir / "README.md", "\n".join(lines))
    log.info(f"report -> {paths.rel(rep / 'REPORT.md')}")
    return summary
