"""Clinical input validation to keep greetings and healthy check-ins out of triage/RAG SLM."""

from __future__ import annotations

import re

from src.schema import PatientVitals

NON_CLINICAL_WORDS: frozenset[str] = frozenset({
    "hi", "hey", "hello", "namaste", "namaskar", "good", "morning", "afternoon",
    "evening", "night", "how", "are", "you", "doing", "today", "there", "here",
    "am", "is", "was", "were", "be", "been", "being", "fine", "well", "ok",
    "okay", "alright", "thanks", "thank", "welcome", "please", "sorry", "who",
    "what", "can", "do", "for", "i", "me", "my", "the", "a", "an", "and", "or",
    "but", "not", "no", "none", "nothing", "anything", "something", "everything",
    "healthy", "problem", "issue", "symptoms", "symptom", "wrong", "just",
    "checking", "testing", "test", "main", "hum", "aap", "tum", "theek", "thik",
    "sab", "accha", "achha", "badhiya", "kaisa", "kaisi", "kaise", "haal",
    "chaal", "hu", "hoon", "hai", "hain", "koi", "nahi", "नमस्ते", "ठीक", "अच्छा",
})

WELLNESS_PHRASES: tuple[str, ...] = (
    "i am fine", "i'm fine", "im fine", "am fine", "feeling fine", "feeling good",
    "feeling well", "doing fine", "doing well", "doing good", "all good", "all well",
    "i am ok", "i'm ok", "i am okay", "i'm okay", "nothing wrong", "no problem",
    "no symptoms", "no complaints", "healthy", "sab theek", "sab thik", "main theek",
    "mai theek", "सब ठीक", "मैं ठीक", "कोई समस्या नहीं", "कोई दिक्कत नहीं",
)

GREETING_PHRASES: tuple[str, ...] = (
    "how are you", "how r u", "how do you do", "who are you", "what can you do",
    "good morning", "good afternoon", "good evening", "good night",
    "hello", "hi", "hey", "namaste", "namaskar", "thank you", "thanks", "नमस्ते",
)


def has_abnormal_vitals(vitals: PatientVitals | None) -> bool:
    """Return True if any entered vital reading is outside healthy resting limits."""
    if vitals is None:
        return False
    if vitals.temp_c is not None and (vitals.temp_c < 35.8 or vitals.temp_c >= 37.8):
        return True
    if vitals.spo2 is not None and vitals.spo2 <= 93:
        return True
    if vitals.heart_rate is not None and (vitals.heart_rate > 110 or vitals.heart_rate < 50):
        return True
    if vitals.resp_rate is not None and (vitals.resp_rate > 24 or vitals.resp_rate < 12):
        return True
    if vitals.systolic_bp is not None and (vitals.systolic_bp < 95 or vitals.systolic_bp >= 140):
        return True
    return False


def classify_non_clinical_input(text: str, vitals: PatientVitals | None = None) -> str | None:
    """Return 'wellness', 'greeting', or None when clinical assessment should proceed."""
    cleaned = re.sub(r"[^\w\s\u0900-\u097F']+", " ", text.lower()).strip()
    if not cleaned:
        return "greeting"
    # Never bypass triage if vitals themselves indicate abnormality (e.g. silent hypoxia)
    if has_abnormal_vitals(vitals):
        return None

    tokens = re.findall(r"[\w\u0900-\u097F']+", cleaned)
    if not tokens:
        return "greeting"

    # Only short-circuit when ALL tokens are non-clinical conversational/wellness words
    if not all(tok.strip("'") in NON_CLINICAL_WORDS for tok in tokens):
        return None

    joined = " ".join(tokens)
    if any(p in joined for p in WELLNESS_PHRASES):
        return "wellness"
    if any(p in joined for p in GREETING_PHRASES) or len(tokens) <= 4:
        return "greeting"
    return "greeting"
