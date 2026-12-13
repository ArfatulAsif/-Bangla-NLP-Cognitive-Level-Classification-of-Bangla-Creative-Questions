"""Question-form cue extraction ("question type").

Answers the practical question *"is the cognitive level just a function of the
question word / command verb (কে? কেন? ব্যাখ্যা করো ...)?"* by turning every
sub-question into an interpretable question-type signature:

* ``interrogative`` - first wh-type cue (কী, কে, কেন, কীভাবে, বলতে কী বোঝ ...)
* ``directive``     - last imperative/command cue (লেখ, ব্যাখ্যা করো,
                      বিশ্লেষণ করো, মূল্যায়ন করো, তুমি কি একমত ...)
* ``qtype``         - directive if present, else interrogative, else "other"
* ``refers_stimulus`` - the question explicitly points at the Uddipok
                      (উদ্দীপক, ঘটনা-১, দৃশ্যকল্প, ছক, চিত্র, অনুচ্ছেদ ...)

Each cue carries an English gloss (used in figures - matplotlib cannot shape
Bangla) and the Bloom level that textbook Bloom-verb tables associate with it
(``prior``), used by the rule-based baseline.
Patterns are matched on NFC-normalised text (see text_normalizer).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


def _n(s: str) -> str:
    return unicodedata.normalize("NFC", s)


# (key, gloss, prior level, regex). Order matters inside each list: the most
# specific pattern must come first.
INTERROGATIVES = [
    ("bolte_ki_bojh", "what is meant by", "C2", r"বলতে\s*কী\s*বো[ঝু]|বলতে\s*কি\s*বো[ঝু]|কী\s*বোঝা(য়|নো)|কী\s*বুঝ"),
    ("kake_bole", "what is called (definition)", "C1", r"কাকে\s*বলে|কী\s*নামে|কাদের\s*বলে"),
    ("kibhabe", "how", "C2", r"কী\s*ভাবে|কীভাবে|কিভাবে|কেমন\s*করে"),
    ("keno", "why", "C2", r"\bকেন\b|কেন\s*[?।]|কেন$|কী\s*কারণে"),
    ("koto", "how many / how much", "C1", r"\bকত\b|কতটি|কতজন|কয়টি|কত\s*সালে|কত\s*তারিখে"),
    ("kokhon", "when", "C1", r"কখন|কবে|কোন\s*সালে"),
    ("kothay", "where", "C1", r"কোথায়|কোথা\s*থেকে"),
    ("ke", "who", "C1", r"(?:^|\s)কে(?:\s|\?|$)|কারা|কাকে(?!\s*বলে)|কার\s|কাদের(?!\s*বলে)"),
    ("kon", "which", "C1", r"কোনটি|কোন(?:\s|টি|গুলো)|কোন্"),
    ("ki", "what", "C1", r"(?:^|\s)কী(?:\s|\?|$)|(?:^|\s)কি(?:\s|\?|$)|কী\?|কি\?"),
]

DIRECTIVES = [
    ("agree", "do you agree / give your opinion", "C4", r"(তুমি|আপনি)\s*কি\s*একমত|একমত\s*(কি|হও)|মতামত\s*(দাও|দিন|দাও।)|তোমার\s*মত(ামত)?|সহমত"),
    ("evaluate", "evaluate / assess", "C4", r"মূল্যায়ন\s*কর|যথার্থতা|যৌক্তিকতা|যথার্থ\s*কি|যুক্তিযুক্ত|সার্থক(তা)?|সঠিক\s*কি|যথোপযুক্ত|প্রাসঙ্গিকতা|গ্রহণযোগ্য"),
    ("analyze", "analyse", "C4", r"বিশ্লেষণ\s*কর|বিশ্লেষণ|পর্যালোচনা\s*কর|বিচার\s*কর"),
    ("justify", "give reasons / justify", "C4", r"যুক্তি\s*(দাও|দেখাও|দিন)|যুক্তিসহ|পক্ষে\s*যুক্তি|প্রমাণ\s*কর|মন্তব্য\s*কর"),
    ("compare", "compare / contrast", "C4", r"তুলনা\s*কর|তুলনামূলক|সাদৃশ্য\s*ও\s*বৈসাদৃশ্য|বৈসাদৃশ্য|পার্থক্য\s*(নিরূপণ|আলোচনা)"),
    ("recommend", "suggest / recommend", "C4", r"পরামর্শ\s*(দাও|দিন)|সুপারিশ|করণীয়\s*(নির্ধারণ|উল্লেখ)|সমাধান\s*(দাও|কর)"),
    ("whole_theme", "reflects the whole theme (literature)", "C4", r"সমগ্র\s*ভাব|সম্পূর্ণ\s*ভাব|মূলভাব(কে)?\s*ধারণ|সবটুকু|পুরোপুরি|আংশিক"),
    ("discuss", "discuss", "C4", r"আলোচনা\s*কর"),
    ("calculate", "calculate / determine", "C3", r"নির্ণয়\s*কর|হিসাব\s*কর|পরিমাণ\s*নির্ণয়|সমাধান\s*কর|বের\s*কর|দেখাও"),
    ("identify_in_stimulus", "identify / indicate in the stimulus", "C3", r"নির্দেশ\s*কর|ইঙ্গিত|প্রতিফলিত|প্রতিফলন|ফুটে\s*উঠেছে|সাদৃশ্য(পূর্ণ)?|মিল\s*(আছে|রয়েছে|খুঁজে)|চিহ্নিত\s*কর|শনাক্ত\s*কর|উপস্থাপিত|প্রকাশ\s*পেয়েছে"),
    ("explain_own_words", "explain in own words", "C2", r"বুঝিয়ে\s*(লেখ|লিখ|বল|দাও)|বুঝিয়ে|নিজের\s*ভাষায়|তাৎপর্য|উক্তিটি\s*(ব্যাখ্যা|বুঝিয়ে)"),
    ("explain", "explain", "C2", r"ব্যাখ্যা\s*কর|ব্যাখ্যা\s*দাও|ব্যাখ্যা"),
    ("describe", "describe", "C2", r"বর্ণনা\s*কর|বর্ণনা\s*দাও|বর্ণনা"),
    ("distinguish", "distinguish / differentiate", "C2", r"পার্থক্য|পৃথক\s*কর"),
    ("mention_list", "mention / list", "C1", r"উল্লেখ\s*কর|তালিকা|নাম\s*(লেখ|লিখ|বল)|লিখ(ো)?\s*[।?]?$|লেখ(ো)?\s*[।?]?$|সংজ্ঞা\s*(দাও|লেখ)|সংজ্ঞা|পূর্ণরূপ|পূর্ণ\s*রূপ"),
]

STIMULUS_REF = _n(
    r"উদ্দীপক|উদ্দীপকে|ঘটনা\s*[-–]?\s*[০-৯0-9১২৩]|দৃশ্যকল্প|ছক|চিত্র|সারণি|অনুচ্ছেদ|কবিতাংশ|"
    r"অংশটুকু|উল্লিখিত|উক্ত\s|বর্ণিত|উপরের|নিচের|প্রদত্ত|প্রেক্ষিতে|আলোকে|জনাব|মি\.|মিসেস"
)

_INT = [(k, g, p, re.compile(_n(rx))) for k, g, p, rx in INTERROGATIVES]
_DIR = [(k, g, p, re.compile(_n(rx))) for k, g, p, rx in DIRECTIVES]
_STIM = re.compile(STIMULUS_REF)

GLOSS = {k: g for k, g, _, _ in INTERROGATIVES + DIRECTIVES}
GLOSS["other"] = "no recognised cue"
PRIOR = {k: p for k, _, p, _ in INTERROGATIVES + DIRECTIVES}
CUE_KEYS = [k for k, *_ in DIRECTIVES] + [k for k, *_ in INTERROGATIVES]


@dataclass
class QuestionCues:
    interrogative: str
    directive: str
    qtype: str
    refers_stimulus: bool
    n_sentences: int


def _first_match(text: str, table) -> str:
    for key, _, _, rx in table:
        if rx.search(text):
            return key
    return "none"


def _last_directive(text: str) -> str:
    """The directive that appears *last* in the question is the operative task
    (e.g. "... কোন দিক নির্দেশ করে? ব্যাখ্যা করো।" -> the final verb sets the task
    but the earlier one tells us it is stimulus-anchored). We return the
    highest-priority directive among those found, where priority follows the
    order of DIRECTIVES (higher-order verbs first)."""
    return _first_match(text, _DIR)


def extract_cues(question: str) -> QuestionCues:
    q = question or ""
    inter = _first_match(q, _INT)
    direc = _last_directive(q)
    qtype = direc if direc != "none" else (inter if inter != "none" else "other")
    n_sent = max(1, len(re.findall(r"[?।!]", q)))
    return QuestionCues(inter, direc, qtype, bool(_STIM.search(q)), n_sent)


def rule_based_level(question: str) -> str:
    """Bloom-verb rule: map the question-type cue to its textbook level."""
    c = extract_cues(question)
    if c.qtype in PRIOR:
        level = PRIOR[c.qtype]
        # An identification/explanation question anchored on the stimulus is
        # an application of textbook knowledge to a new situation (C3).
        if c.refers_stimulus and level in {"C1", "C2"}:
            return "C3"
        return level
    return "C3" if c.refers_stimulus else "C1"
