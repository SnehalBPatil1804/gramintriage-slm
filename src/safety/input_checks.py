"""Clinical input validation to keep casual chat and healthy check-ins out of triage/RAG SLM."""

from __future__ import annotations

import re

from src.schema import PatientVitals

NON_CLINICAL_WORDS: frozenset[str] = frozenset({
    "hi", "hii", "hiii", "hey", "heyy", "hello", "helo", "namaste", "namaskar",
    "good", "morning", "afternoon", "evening", "night", "gm", "gn", "ge", "ga",
    "how", "are", "is", "was", "were", "be", "been", "being", "am", "you", "your",
    "yours", "r", "u", "doing", "going", "today", "there", "here", "fine", "well",
    "great", "awesome", "cool", "super", "happy", "nice", "meet", "ok", "okay", "alright",
    "thanks", "thank", "thx", "ty", "tq", "welcome", "please", "sorry", "who",
    "what", "whats", "what's", "up", "sup", "can", "do", "does", "did", "will",
    "for", "i", "im", "i'm", "me", "my", "we", "our", "us", "the", "a", "an",
    "and", "or", "but", "not", "no", "none", "nothing", "anything", "something",
    "everything", "healthy", "problem", "issue", "symptoms", "symptom", "complaints",
    "wrong", "just", "checking", "testing", "test", "name", "app", "bot", "slm",
    "ai", "gramintriage", "made", "built", "created", "tell", "say", "talk", "chat",
    "joke", "weather", "time", "bye", "goodbye", "see", "later", "take", "care",
    "bro", "friend", "sir", "madam", "maam", "yes", "yeah", "yep", "nope", "nah",
    "lol", "haha", "hehe", "hmm", "hm",
    "main", "hum", "aap", "tum", "theek", "thik", "accha", "achha", "badhiya",
    "sab", "haal", "chaal", "hu", "hoon", "hai", "hain", "ho", "koi", "nahi",
    "kaisa", "kaisi", "kaise", "kya", "kaun", "naam", "नमस्ते", "ठीक", "अच्छा",
})

UNWELL_NEGATIONS: tuple[str, ...] = (
    "not fine", "not well", "not good", "not feeling", "not ok", "not okay",
    "not healthy", "theek nahi", "thik nahi", "अच्छा नहीं", "ठीक नहीं",
)

WELLNESS_PHRASES: tuple[str, ...] = (
    "i am fine", "i'm fine", "im fine", "am fine", "feeling fine", "feeling good",
    "feeling well", "feeling great", "doing fine", "doing well", "doing good",
    "all good", "all well", "i am good", "i'm good", "i am great", "i am ok",
    "i'm ok", "i am okay", "i'm okay", "nothing wrong", "no problem", "no symptoms",
    "no complaints", "healthy", "sab theek", "sab thik", "main theek", "mai theek",
    "सब ठीक", "मैं ठीक", "कोई समस्या नहीं", "कोई दिक्कत नहीं",
)

GREETING_PHRASES: tuple[str, ...] = (
    "how are you", "how r u", "how do you do", "who are you", "what can you do",
    "what is your name", "whats your name", "what's your name", "whats up",
    "what's up", "nice to meet you", "who made you", "who built you",
    "who created you", "tell me a joke", "good morning", "good afternoon",
    "good evening", "good night", "good job", "hello", "hi", "hey", "namaste",
    "namaskar", "thank you", "thanks", "bye", "goodbye", "see you", "take care",
    "नमस्ते",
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

    # Normalize elongated casual letters like "hiiii" -> "hi", "hellooo" -> "hello"
    tokens_raw = re.findall(r"[\w\u0900-\u097F']+", cleaned)
    if not tokens_raw:
        return "greeting"

    joined_raw = " ".join(tok.strip("'") for tok in tokens_raw)
    # Never treat negated wellness ("I am not feeling well", "not fine") as healthy!
    if any(neg in joined_raw for neg in UNWELL_NEGATIONS):
        return None

    def _norm_tok(t: str) -> str:
        t = t.strip("'")
        if t in NON_CLINICAL_WORDS:
            return t
        squashed = re.sub(r"(.)\1{2,}", r"\1", t)
        return squashed

    tokens = [_norm_tok(t) for t in tokens_raw]
    if not all(tok in NON_CLINICAL_WORDS or tok.isdigit() for tok in tokens):
        return None

    joined = " ".join(tokens)
    if any(p in joined for p in WELLNESS_PHRASES):
        return "wellness"
    if any(p in joined for p in GREETING_PHRASES) or len(tokens) <= 6:
        return "greeting"
    return "greeting"
