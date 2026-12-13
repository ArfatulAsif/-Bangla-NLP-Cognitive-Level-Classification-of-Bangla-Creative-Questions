"""Predict Bloom cognitive levels (C1-C4) for new Bangla creative questions.

Examples
--------
Single creative question from the command line::

    python -m inference.predict --stimulus "রহিম সাহেব একটি ছোট ব্যবসা শুরু করেন ..." \
        --ka "ব্যবসায় কী?" --kha "একমালিকানা ব্যবসায় বলতে কী বোঝ?" \
        --ga "উদ্দীপকের রহিম সাহেবের ব্যবসায়টি কোন ধরনের? ব্যাখ্যা করো।" \
        --gha "রহিম সাহেবের সিদ্ধান্তটি কতটা যৌক্তিক? মূল্যায়ন করো।"

A batch file (CSV/XLSX/JSON with columns ``stimulus, ka, kha, ga, gha``)::

    python -m inference.predict --input my_questions.csv --output predictions.csv

The text is normalised with exactly the same pipeline used for training
(``preprocessing.cleaning``), so raw copy-pasted text is fine.

Models (``--model``):
  * ``banglabert`` (default) - fine-tuned BanglaBERT, setting ``sq_slot``.
  * ``sagt``       - Stimulus-Aware Gated Transformer; also reports the stimulus gate.
  * ``rule``       - no checkpoint needed: slot prior + question-cue rules.
Use ``--checkpoint DIR`` to point to any directory written by ``save()``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing.cleaning import clean_question, clean_stimulus
from preprocessing.question_cues import GLOSS, extract_cues
from utils.constants import LABELS, SLOT_BN, SLOT_CANONICAL_LABEL, SLOTS
from utils.paths import CHECKPOINT_DIR

DEFAULT_CKPT = {
    "banglabert": CHECKPOINT_DIR / "m06_banglabert" / "sq_slot",
    "sagt": CHECKPOINT_DIR / "m11_stimulus_aware_gated_transformer" / "sq_slot",
}


def to_frame(records: list[dict]) -> pd.DataFrame:
    """Wide records (stimulus + ka..gha) -> long frame in the training schema."""
    rows = []
    for i, r in enumerate(records):
        stim = clean_stimulus(str(r.get("stimulus", "") or ""))
        for k, slot in enumerate(SLOTS):
            q = r.get(slot)
            if q is None or (isinstance(q, float) and np.isnan(q)) or not str(q).strip():
                continue
            rows.append({"qid": f"Q{i + 1}", "item_id": f"Q{i + 1}_{slot}", "slot": slot, "slot_idx": k,
                         "question": clean_question(str(q)), "stimulus": stim, "label_id": 0,
                         "subject_code": r.get("subject", "NA")})
    if not rows:
        sys.exit("no sub-questions found: give at least one of --ka/--kha/--ga/--gha")
    return pd.DataFrame(rows)


def read_records(args) -> list[dict]:
    if args.input:
        p = Path(args.input)
        if p.suffix.lower() == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else [data]
        df = pd.read_excel(p) if p.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(p)
        return df.to_dict("records")
    return [{"stimulus": args.stimulus or "", "ka": args.ka, "kha": args.kha, "ga": args.ga, "gha": args.gha}]


def predict(df: pd.DataFrame, model: str, checkpoint: Path | None) -> pd.DataFrame:
    gates = None
    if model == "rule":
        proba = np.zeros((len(df), 4))
        from modeling.m01_rule_based_question_type.model import slot_rule
        for i, r in enumerate(df.itertuples()):
            proba[i, LABELS.index(slot_rule(r.question, r.slot))] = 1.0
    else:
        ckpt = Path(checkpoint or DEFAULT_CKPT[model])
        if not (ckpt / "meta.json").exists():
            sys.exit(f"checkpoint not found: {ckpt}\nTrain it first (see README) or use --model rule.")
        meta = json.loads((ckpt / "meta.json").read_text(encoding="utf-8"))
        setting = meta["setting"]
        if meta.get("arch") == "SAGT":
            from modeling.m11_stimulus_aware_gated_transformer.model import SAGTClassifier
            clf = SAGTClassifier.load(ckpt)
            proba, gates = clf.predict_with_gate(df, setting)
        else:
            from modeling.common.hf_models import HFClassifier
            clf = HFClassifier.load(ckpt)
            proba = clf.predict_proba(df, setting)
    out = df[["qid", "slot", "question"]].copy()
    out["slot"] = out["slot"].map(lambda s: SLOT_BN[s])
    out["predicted_level"] = [LABELS[i] for i in proba.argmax(1)]
    out["confidence"] = proba.max(1).round(3)
    for j, lab in enumerate(LABELS):
        out[f"p_{lab}"] = proba[:, j].round(3)
    canon = df["slot"].map(SLOT_CANONICAL_LABEL)
    out["template_level"] = canon.values
    out["departs_from_template"] = out["predicted_level"].values != canon.values
    cues = [extract_cues(q) for q in df["question"]]
    out["question_type"] = [GLOSS.get(c.qtype, c.qtype) for c in cues]
    out["refers_to_stimulus"] = [c.refers_stimulus for c in cues]
    if gates is not None:
        out["stimulus_gate"] = np.round(gates, 3)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stimulus", help="উদ্দীপক text")
    for s in SLOTS:
        ap.add_argument(f"--{s}", help=f"sub-question {SLOT_BN[s]}")
    ap.add_argument("--input", help="CSV / XLSX / JSON with columns stimulus, ka, kha, ga, gha")
    ap.add_argument("--output", help="write predictions to this CSV")
    ap.add_argument("--model", choices=["banglabert", "sagt", "rule"], default="banglabert")
    ap.add_argument("--checkpoint", help="override checkpoint directory")
    args = ap.parse_args(argv)

    df = to_frame(read_records(args))
    res = predict(df, args.model, args.checkpoint)
    if args.output:
        res.to_csv(args.output, index=False, encoding="utf-8-sig")
        print(f"wrote {len(res)} predictions -> {args.output}")
    show = ["qid", "slot", "predicted_level", "confidence", "template_level", "departs_from_template",
            "question_type"] + (["stimulus_gate"] if "stimulus_gate" in res else [])
    with pd.option_context("display.width", 160, "display.max_colwidth", 60):
        print(res[show].to_string(index=False))


if __name__ == "__main__":
    main()
