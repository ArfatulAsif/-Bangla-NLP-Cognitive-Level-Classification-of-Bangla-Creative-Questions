"""Project-wide constants: label space, sub-question slots, subject registry."""
from __future__ import annotations

# Revised Bloom's Taxonomy levels used by the NCTB Srijonshil format (ordinal).
LABELS = ["C1", "C2", "C3", "C4"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
LABEL_NAMES = {
    "C1": "Remember",
    "C2": "Understand",
    "C3": "Apply",
    "C4": "Analyze",
}

# Sub-question slots (ক, খ, গ, ঘ) and the level the NCTB convention assigns to each.
SLOTS = ["ka", "kha", "ga", "gha"]
SLOT_BN = {"ka": "ক", "kha": "খ", "ga": "গ", "gha": "ঘ"}
SLOT_DISPLAY = {"ka": "ka (ক)", "kha": "kha (খ)", "ga": "ga (গ)", "gha": "gha (ঘ)"}
SLOT_CANONICAL_LABEL = {"ka": "C1", "kha": "C2", "ga": "C3", "gha": "C4"}

# Each workbook tab is one subject domain. Matching is keyword-based so that
# renamed tabs ("BGS 8,7,9,SSC,6" -> "BGS") still resolve.
SUBJECTS = {
    # code: (sheet keyword, English name, Bangla name)
    "BGS": ("BGS", "Bangladesh & Global Studies", "বাংলাদেশ ও বিশ্বপরিচয়"),
    "BAN": ("Bangla", "Bangla 1st Paper", "বাংলা ১ম পত্র"),
    "BUS": ("Business", "Business Studies", "ব্যবসায় শিক্ষা"),
    "CIV": ("Civics", "Civics & Good Governance", "পৌরনীতি ও সুশাসন"),
    "HOM": ("Home", "Home Science & Work-Life Education", "গার্হস্থ্য বিজ্ঞান"),
    "AGR": ("Agri", "Agriculture Studies", "কৃষিশিক্ষা"),
    "ISL": ("Islam", "Islamic Studies", "ইসলাম শিক্ষা"),
}
SUBJECT_ORDER = ["BGS", "BAN", "BUS", "CIV", "HOM", "AGR", "ISL"]
SUBJECT_NAME = {k: v[1] for k, v in SUBJECTS.items()}

# Sub-subjects that share a workbook tab.
SUB_SUBJECT_MAP = {
    "ব্যবসায় উদ্যোগ": "Entrepreneurship",
    "ব্যবসায় সংগঠন ও ব্যবস্থাপনা": "Business Organization & Management",
    "ফিন্যান্স ও ব্যাংকিং": "Finance & Banking",
    "Work and Life-Oriented Education": "Work & Life-Oriented Education",
    "Home Science": "Home Science",
}

CLASS_ORDER = ["6", "7", "8", "9", "SSC", "HSC"]

# Input configurations ("settings") used across all models.
#   q       : sub-question text only (slot-blind)  -> pure linguistic signal
#   q_slot  : slot marker + sub-question
#   sq      : stimulus + sub-question (slot-blind)
#   sq_slot : stimulus + slot + sub-question      -> full Srijonshil context
# Analysis-only controls:
#   s_slot        : stimulus + slot, no question text
#   shufs_q_slot  : question + slot + a *mismatched* stimulus (permutation control)
#   slot          : slot only (structural prior)
MAIN_SETTINGS = ["q", "q_slot", "sq", "sq_slot"]
SETTING_DESCRIPTIONS = {
    "q": "Question only (slot-blind)",
    "q_slot": "Slot + question",
    "sq": "Stimulus + question (slot-blind)",
    "sq_slot": "Stimulus + slot + question (full context)",
    "s_slot": "Stimulus + slot (no question text)",
    "s": "Stimulus only",
    "shufs_q_slot": "Mismatched stimulus + slot + question (control)",
    "shufs_q": "Mismatched stimulus + question (control)",
    "slot": "Slot only (structural prior)",
}

SEED = 42
