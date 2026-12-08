"""
Intent matcher: Whisper transcript -> request class and score.

Keyword lists cover English, Urdu script, Roman Urdu and Hindi
(Devanagari), because Whisper sometimes writes spoken Urdu in Devanagari.
Exact keyword matches score 1.0. Close spellings (e.g. "paanii") are
matched with RapidFuzz; short words are only matched exactly, so that
e.g. "pain" is not mistaken for "pani".
"""
import re
import unicodedata

from rapidfuzz import fuzz

INTENTS = ["water", "food", "nurse", "urgent"]

KEYWORDS = {
    "water": [
        "water", "drink", "thirsty",
        "paani", "pani", "pyas", "pyaas", "piyas",
        "پانی", "پیاس",
        "पानी", "प्यास",
    ],
    "food": [
        "food", "eat", "hungry", "meal",
        "khana", "khaana", "bhook", "bhuk", "bhookh",
        "کھانا", "بھوک",
        "खाना", "भूख",
    ],
    "nurse": [
        "nurse", "doctor", "attendant", "sister",
        "nars", "daktar", "doktor",
        "نرس", "ڈاکٹر",
        "नर्स", "डॉक्टर", "डाक्टर",
    ],
    "urgent": [
        "help", "emergency", "urgent", "ambulance",
        "madad", "bachao", "bachaao", "emerjency",
        "مدد", "بچاؤ", "بچاو", "ایمرجنسی",
        "मदद", "बचाओ", "इमरजेंसी",
    ],
}

FUZZY_MIN_LEN = 5        # only words this long are fuzzy-matched
FUZZY_MIN_RATIO = 85     # 0..100


def normalize(text):
    text = unicodedata.normalize("NFKC", text or "").lower()
    # Urdu: unify yeh / kaf variants that Whisper may mix
    text = text.replace("ي", "ی").replace("ك", "ک")
    # drop punctuation and symbols but keep letters AND combining marks
    # (Devanagari vowel signs are marks, \w would split the word)
    text = "".join(
        " " if unicodedata.category(ch)[0] in ("P", "S") else ch
        for ch in text
    )
    return re.sub(r"\s+", " ", text).strip()


def _keyword_score(tokens, keyword):
    kw = normalize(keyword)
    if " " in kw:                       # multi-word keyword
        joined = " ".join(tokens)
        return 1.0 if kw in joined else 0.0
    best = 0.0
    for tok in tokens:
        if tok == kw:
            return 1.0
        if len(tok) >= FUZZY_MIN_LEN and len(kw) >= FUZZY_MIN_LEN:
            r = fuzz.ratio(tok, kw)
            if r >= FUZZY_MIN_RATIO:
                best = max(best, r / 100.0)
    return best


class IntentMatcher:
    def __init__(self, keywords=None):
        self.keywords = keywords or KEYWORDS

    def scores(self, text):
        tokens = normalize(text).split()
        result = {}
        for intent, words in self.keywords.items():
            result[intent] = max((_keyword_score(tokens, w) for w in words),
                                 default=0.0)
        return result

    def match(self, text, threshold=0.75):
        """Return (intent, score). intent is 'none' below threshold.

        If 'urgent' passes the threshold it always wins (rule R5).
        """
        s = self.scores(text)
        if s.get("urgent", 0.0) >= threshold:
            return "urgent", round(s["urgent"], 2)
        intent = max(s, key=s.get)
        score = s[intent]
        if score < threshold:
            return "none", round(score, 2)
        return intent, round(score, 2)
