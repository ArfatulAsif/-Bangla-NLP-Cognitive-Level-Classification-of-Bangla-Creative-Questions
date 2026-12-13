"""Assemble research_publish/PAPER.md from sections/ and copy the figures it uses.

    python -m research_publish.build_paper

Figures are referenced in the sections as ``figures/<name>.png``; this script
looks each one up in the report folders of the pipeline and copies it into
``research_publish/figures/`` so the paper folder is self-contained.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from utils.paths import ROOT

HERE = Path(__file__).resolve().parent
SECTIONS = HERE / "sections"
FIG_OUT = HERE / "figures"
SEARCH = [
    ROOT / "dataset" / "report" / "figures",
    ROOT / "preprocessing" / "report" / "figures",
    ROOT / "analysis" / "stimulus_effect" / "report" / "figures",
    ROOT / "evaluation" / "report" / "figures",
    *sorted((ROOT / "modeling").glob("m*/report/figures")),
]
# figures whose file name is ambiguous across folders: paper name -> source path
ALIASES = {
    "m06_confusion_sq_slot.png": ROOT / "modeling/m06_banglabert/report/figures/confusion_sq_slot.png",
    "m06_confusion_q.png": ROOT / "modeling/m06_banglabert/report/figures/confusion_q.png",
    "m11_confusion_sq_slot.png": ROOT / "modeling/m11_stimulus_aware_gated_transformer/report/figures/confusion_sq_slot.png",
    "m11_gate_distribution.png": ROOT / "modeling/m11_stimulus_aware_gated_transformer/report/figures/gate_distribution.png",
}


def find(name: str) -> Path | None:
    if name in ALIASES:
        return ALIASES[name] if ALIASES[name].exists() else None
    for d in SEARCH:
        p = d / name
        if p.exists():
            return p
    return None


def main():
    FIG_OUT.mkdir(exist_ok=True)
    parts = [p.read_text(encoding="utf-8").strip() for p in sorted(SECTIONS.glob("*.md"))]
    text = "\n\n".join(parts) + "\n"
    missing = []
    for name in sorted(set(re.findall(r"\(figures/([^)]+\.png)\)", text))):
        src = find(name)
        if src is None:
            missing.append(name)
            continue
        shutil.copy2(src, FIG_OUT / name)
    (HERE / "PAPER.md").write_text(text, encoding="utf-8")
    print(f"wrote {HERE / 'PAPER.md'} ({len(text.split()):,} words); figures copied: "
          f"{len(set(re.findall(r'figures/([^)]+[.]png)', text))) - len(missing)}")
    if missing:
        print("missing figures:", ", ".join(missing))


if __name__ == "__main__":
    main()
