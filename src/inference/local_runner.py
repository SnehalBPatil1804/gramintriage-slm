"""Unified offline inference runner for GraminTriage-SLM.

Supports:
  1. Real on-device/CPU GGUF inference via `llama-cpp-python`
  2. Real CLI GGUF inference via `llama-cli` subprocess
  3. Deterministic WHO/NHM protocol fallback engine (clearly tagged) when no GGUF
     weights are downloaded yet, ensuring the UI and safety pipeline remain testable.
"""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from src.safety.first_aid import get_first_aid_cards
from src.safety.guardrails import apply_safety_guardrail, evaluate_deterministic_rules
from src.safety.input_checks import classify_non_clinical_input
from src.schema import (
    FIRST_AID_SYSTEM_PROMPT,
    PatientVitals,
    TriageLevel,
    TriageRequest,
    TriageResponse,
    format_chatml_messages,
    format_first_aid_chatml,
    format_triage_user_prompt,
    parse_triage_json,
    SYSTEM_PROMPT,
)


class LocalTriageEngine:
    """Offline triage inference wrapper with upward-only clinical safety guardrail."""

    def __init__(
        self,
        gguf_path: str | Path | None = None,
        n_ctx: int = 1024,
        n_threads: int = 4,
        use_grammar: bool = True,
    ) -> None:
        self.gguf_path = Path(gguf_path) if gguf_path else None
        self.n_ctx = n_ctx
        self.n_threads = n_threads
        self.use_grammar = use_grammar
        self.grammar_path = Path(__file__).resolve().with_name("triage_json.gbnf")
        self._slm: Any = None
        self._grammar: Any = None
        self.backend = self._detect_backend()

    def _find_llama_cli(self) -> str | None:
        root = Path(__file__).resolve().parents[2]
        candidates = [
            root / "tools" / "llama-cpp-win" / "llama-completion.exe",
            root / "tools" / "llama-cpp-win" / "llama-cli.exe",
        ]
        for c in candidates:
            if c.exists():
                return str(c)
        return shutil.which("llama-completion") or shutil.which("llama-cli")

    def _detect_backend(self) -> str:
        if self.gguf_path and self.gguf_path.exists():
            try:
                import llama_cpp  # noqa: F401
                return "llama_cpp_python"
            except ImportError:
                pass
            if self._find_llama_cli():
                return "llama_cli"
        return "protocol_fallback"

    def _ensure_loaded(self) -> None:
        if self.backend == "llama_cpp_python" and self._slm is None and self.gguf_path:
            from llama_cpp import Llama, LlamaGrammar  # type: ignore

            self._slm = Llama(
                model_path=str(self.gguf_path),
                n_ctx=self.n_ctx,
                n_threads=self.n_threads,
                verbose=False,
            )
            if self.use_grammar and self.grammar_path.exists():
                self._grammar = LlamaGrammar.from_file(str(self.grammar_path))

    def predict(self, req: TriageRequest, enable_guardrail: bool = True) -> tuple[TriageResponse, dict[str, Any]]:
        """Run triage prediction and return (TriageResponse, metadata)."""
        t0 = time.perf_counter()
        non_clinical = classify_non_clinical_input(req.symptoms, req.vitals)
        if non_clinical == "wellness":
            resp = TriageResponse(
                triage_level=TriageLevel.SELF_CARE,
                red_flags_detected=[],
                clinical_reasoning="Patient reports feeling well and entered vital signs are within normal resting limits.",
                recommended_actions_en=[
                    "No medical intervention or PHC booking needed right now.",
                    "Enter specific symptoms and re-run triage if any discomfort develops later.",
                ],
                recommended_actions_hi=[
                    "मरीज सामान्य महसूस कर रहा है और वाइटल्स सामान्य हैं। अभी अस्पताल जाने की आवश्यकता नहीं है।",
                    "यदि बाद में कोई लक्षण दिखे तो दर्ज करके पुनः जांच करें।",
                ],
                follow_up_questions=[],
                raw_slm_level=TriageLevel.SELF_CARE.value,
                json_valid=True,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            return resp, {
                "backend": "clinical_input_check",
                "non_clinical_kind": "wellness",
                "gguf_path": str(self.gguf_path) if self.gguf_path else None,
                "raw_output": "",
            }
        if non_clinical == "greeting":
            resp = TriageResponse(
                triage_level=TriageLevel.SELF_CARE,
                red_flags_detected=[],
                clinical_reasoning="Conversational greeting or non-clinical text entered without patient symptoms.",
                recommended_actions_en=[
                    "Please enter actual patient symptoms (e.g., fever, cough, chest pain, snakebite) before running triage.",
                ],
                recommended_actions_hi=[
                    "कृपया ट्रायज चलाने से पहले वास्तविक लक्षण लिखें (जैसे: बुखार, खांसी, सीने में दर्द, सांप का काटना)।",
                ],
                follow_up_questions=[],
                raw_slm_level=TriageLevel.SELF_CARE.value,
                json_valid=True,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            return resp, {
                "backend": "clinical_input_check",
                "non_clinical_kind": "greeting",
                "gguf_path": str(self.gguf_path) if self.gguf_path else None,
                "raw_output": "",
            }

        raw_output = ""

        if self.backend == "llama_cpp_python":
            self._ensure_loaded()
            messages = format_chatml_messages(req, target=None)
            kwargs: dict[str, Any] = {
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 320,
            }
            if self._grammar is not None:
                kwargs["grammar"] = self._grammar
            res = self._slm.create_chat_completion(**kwargs)
            raw_output = res["choices"][0]["message"]["content"]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            tokens = res.get("usage", {}).get("completion_tokens", max(1, len(raw_output) // 4))
            resp, json_valid = parse_triage_json(raw_output)
            resp.latency_ms = round(elapsed_ms, 2)
            resp.tokens_per_sec = round(tokens / max(0.001, elapsed_ms / 1000.0), 2)
            resp.json_valid = json_valid

        elif self.backend == "llama_cli" and self.gguf_path:
            cli_bin = self._find_llama_cli() or "llama-cli"
            prompt = (
                f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n{format_triage_user_prompt(req)}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
                tf.write(prompt)
                prompt_file = tf.name
            try:
                cmd = [
                    cli_bin,
                    "-m",
                    str(self.gguf_path),
                    "-f",
                    prompt_file,
                    "-c",
                    str(self.n_ctx),
                    "-n",
                    "320",
                    "--temp",
                    "0",
                    "-t",
                    str(self.n_threads),
                    "-no-cnv",
                    "--no-display-prompt",
                ]
                if self.use_grammar and self.grammar_path.exists():
                    cmd.extend(["--grammar-file", str(self.grammar_path)])
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=120,
                    check=False,
                )
            finally:
                Path(prompt_file).unlink(missing_ok=True)
            raw_output = proc.stdout.replace("[end of text]", "").strip()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            resp, json_valid = parse_triage_json(raw_output)
            resp.latency_ms = round(elapsed_ms, 2)
            resp.tokens_per_sec = round(max(1, len(raw_output) // 4) / max(0.001, elapsed_ms / 1000.0), 2)
            resp.json_valid = json_valid

        else:
            resp = self._protocol_fallback_predict(req)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            resp.latency_ms = round(elapsed_ms, 2)
            raw_output = resp.to_target_json()

        if enable_guardrail:
            resp = apply_safety_guardrail(resp, req)

        meta = {
            "backend": self.backend,
            "gguf_path": str(self.gguf_path) if self.gguf_path else None,
            "raw_output": raw_output,
        }
        return resp, meta

    def _protocol_fallback_predict(self, req: TriageRequest) -> TriageResponse:
        """Deterministic WHO/NHM protocol fallback when GGUF weights are not mounted."""
        hits = evaluate_deterministic_rules(req)
        if hits:
            highest = max(hits, key=lambda h: h.target_level.severity_rank).target_level
            return TriageResponse(
                triage_level=highest,
                red_flags_detected=[h.reason_en for h in hits],
                clinical_reasoning="Protocol fallback matched clinical red-flag thresholds.",
                recommended_actions_en=[h.reason_en for h in hits],
                recommended_actions_hi=[h.reason_hi for h in hits],
                follow_up_questions=["Check consciousness, breathing, and referral transport availability."],
                raw_slm_level=highest.value,
                json_valid=True,
            )

        text = req.symptoms.lower()
        v = req.vitals
        # Routine vs Self-Care clinical heuristic
        if (
            (v.temp_c is not None and v.temp_c >= 37.8)
            or (v.systolic_bp is not None and v.systolic_bp >= 140)
            or req.duration_days >= 3.0
            or any(k in text for k in ["ear", "rash", "itching", "कान", "दाने", "खुजली", "tablet", "दवा"])
        ):
            return TriageResponse(
                triage_level=TriageLevel.ROUTINE,
                red_flags_detected=[],
                clinical_reasoning="No immediate red flags; persistent or sub-acute symptoms warrant PHC OPD review.",
                recommended_actions_en=[
                    "Schedule Sub-Center / PHC OPD visit within 1-2 days.",
                    "Maintain oral hydration and monitor temperature twice daily.",
                ],
                recommended_actions_hi=[
                    "1-2 दिन में उप-स्वास्थ्य केंद्र या PHC OPD में जांच कराएं।",
                    "पर्याप्त पानी पिएं और दिन में दो बार तापमान जांचें।",
                ],
                follow_up_questions=["Have symptoms worsened over the past 24 hours?"],
                raw_slm_level=TriageLevel.ROUTINE.value,
                json_valid=True,
            )

        return TriageResponse(
            triage_level=TriageLevel.SELF_CARE,
            red_flags_detected=[],
            clinical_reasoning="Mild acute symptoms with stable vital signs and no WHO/NHM danger signs.",
            recommended_actions_en=[
                "Supportive home care with rest, oral fluids, and symptom monitoring for 48 hours.",
                "Seek PHC care immediately if high fever, breathing difficulty, or worsening pain develops.",
            ],
            recommended_actions_hi=[
                "घर पर आराम करें, पर्याप्त तरल पदार्थ लें और 48 घंटे निगरानी करें।",
                "तेज बुखार, सांस की तकलीफ या दर्द बढ़ने पर तुरंत PHC जाएं।",
            ],
            follow_up_questions=["Are symptoms improving after 48 hours of home care?"],
            raw_slm_level=TriageLevel.SELF_CARE.value,
            json_valid=True,
        )


def discover_gguf_models(search_dirs: list[Path] | None = None) -> list[Path]:
    """Find available .gguf model files in workspace artifacts."""
    root = Path(__file__).resolve().parents[2]
    dirs = search_dirs or [root / "artifacts" / "gguf", root / "models", Path(os.getcwd())]
    found: list[Path] = []
    for d in dirs:
        if d.exists():
            found.extend(sorted(d.glob("*.gguf")))
    return found


FIRST_AID_STOPWORDS = {
    "the", "and", "for", "with", "what", "when", "how", "why", "who", "should", "could",
    "would", "can", "you", "your", "help", "first", "aid", "treat", "treatment", "care",
    "person", "patient", "someone", "anyone", "they", "them", "this", "that", "have",
    "has", "had", "are", "was", "were", "will", "from", "into", "about", "give", "take",
    "make", "step", "steps", "stage", "main", "symptoms", "do", "not", "does",
    # Hinglish / conversational words
    "mein", "me", "meri", "mera", "mere", "inko", "isko", "unko", "usse", "unhe", "kaise",
    "karu", "kare", "karen", "karna", "kya", "madad", "batao", "bataye", "bataiye",
    "hai", "hain", "tha", "thi", "gaya", "gayi", "gaye", "liye", "aur", "par", "nahi",
    "koi", "agar", "jab", "toh", "abhi", "bahut", "lag", "hua", "hui", "raha", "rahi",
    "being", "been", "fine", "well", "good", "bad", "great", "awesome", "cool", "super", "happy",
    "okay", "ok", "hello", "hii", "hey", "namaste", "thanks", "thank", "thx", "welcome",
    "morning", "evening", "afternoon", "night", "doing", "going", "tell", "something",
    "anything", "nothing", "everything", "there", "here", "just", "very", "much", "more",
    "most", "some", "any", "only", "know", "want", "need", "used", "using", "name", "whats",
    "bye", "goodbye", "joke", "weather", "meet", "nice", "take",
    "mild", "minor", "slight", "little", "normal", "healthy", "right", "now", "today", "yesterday",
    "after", "before", "during", "again", "really", "still", "already", "since", "got", "feel", "feeling",
    "dinner", "lunch", "breakfast", "meal",
    "theek", "thik", "accha", "achha", "badhiya", "sab", "haal", "chaal", "hum", "aap", "tum", "kaisa", "kaisi",
    "last", "two", "one", "three", "four", "five", "day", "days", "week", "weeks",
    "since", "got", "feel", "feeling", "please", "sir", "doctor", "नमस्ते", "ठीक", "अच्छा",
}

HINGLISH_CLINICAL_MAP: dict[str, str] = {
    "saanp": "snakebite snake bite venom",
    "saamp": "snakebite snake bite venom",
    "sanp": "snakebite snake bite venom",
    "sarp": "snakebite snake bite venom",
    "सांप": "snakebite snake bite venom",
    "सर्पदंश": "snakebite snake bite venom",
    "bichhu": "scorpion sting venom",
    "bichhoo": "scorpion sting venom",
    "बिच्छू": "scorpion sting venom",
    "madhumakkhi": "bee sting wasp insect",
    "tataiya": "wasp bee sting",
    "मधुमक्खी": "bee sting wasp",
    "keeda": "insect bite sting",
    "kutta": "dog bite rabies",
    "कुत्ता": "dog bite rabies",
    "jal": "burn burns scald",
    "jala": "burn burns scald",
    "jalna": "burn burns scald",
    "aag": "burn fire",
    "jhuLsa": "burn scald",
    "जल": "burn burns scald",
    "जलन": "burn acidity",
    "khoon": "bleeding hemorrhage blood",
    "khun": "bleeding hemorrhage blood",
    "nakseer": "nosebleed bleeding nose",
    "नकसीर": "nosebleed bleeding nose",
    "खून": "bleeding hemorrhage blood",
    "रक्तस्राव": "bleeding hemorrhage",
    "haddi": "fracture broken bone splint",
    "toot": "fracture broken",
    "हड्डी": "fracture broken bone",
    "moch": "sprain strain joint",
    "sujan": "swelling sprain inflammation",
    "pair": "foot ankle sprain",
    "haath": "hand arm",
    "सूजन": "swelling sprain",
    "मोच": "sprain joint",
    "behosh": "unconscious fainting recovery",
    "chakkar": "dizzy fainting shock",
    "बेहोश": "unconscious fainting",
    "daure": "seizure convulsion",
    "jhatke": "seizure convulsion",
    "mirgi": "seizure epilepsy",
    "दौरे": "seizure convulsion",
    "झटके": "seizure convulsion",
    "seene": "chest pain cardiac",
    "chhati": "chest pain",
    "dil": "heart cardiac",
    "सीने": "chest pain cardiac",
    "छाती": "chest pain",
    "sans": "breathing choking airway",
    "saans": "breathing choking airway",
    "dama": "asthma breathing wheezing",
    "dam": "choking breathing",
    "सांस": "breathing airway",
    "zahar": "poisoning poison",
    "zeher": "poisoning poison",
    "keetnashak": "pesticide poisoning",
    "जहर": "poisoning poison",
    "कीटनाशक": "pesticide poisoning",
    "chot": "wound injury trauma",
    "ghav": "wound cut dressing",
    "chhil": "abrasion scrape wound",
    "चोट": "wound injury",
    "घाव": "wound cut",
    "paani": "drowning dehydration",
    "doob": "drowning",
    "डूब": "drowning",
    "bijli": "electric shock electrocution",
    "current": "electric shock electrocution",
    "करंट": "electric shock electrocution",
    "dast": "diarrhea dehydration ors",
    "ulti": "vomiting dehydration",
    "marod": "abdominal cramps diarrhea",
    "pet": "abdominal stomach pain",
    "दस्त": "diarrhea dehydration ors",
    "उल्टी": "vomiting",
    "पेट": "abdominal stomach pain",
    "bukhar": "fever hyperpyrexia",
    "tez": "high severe",
    "बुखार": "fever",
    "loo": "heatstroke heat exhaustion",
    "garmi": "heatstroke heat",
    "लू": "heatstroke heat exhaustion",
    "khansi": "cough",
    "khasi": "cough",
    "खांसी": "cough",
    "sardi": "cold",
    "zukam": "cold",
    "jukham": "cold",
    "जुकाम": "cold",
    "सर्दी": "cold",
    "gala": "throat cough",
    "kharab": "sore throat cough",
    "fanda": "choking",
    "aankh": "eye injury chemical splash",
    "आंख": "eye injury",
    "kaan": "ear pain object",
    "कान": "ear pain",
    "prasav": "delivery postpartum hemorrhage",
    "प्रसव": "delivery postpartum hemorrhage",
    "garbh": "pregnancy obstetric",
    "गर्भवती": "pregnancy obstetric",
    "reedh": "spinal injury neck",
    "kamar": "spinal back injury",
    "khujli": "rash itching allergy",
    "daane": "rash blister",
    "dard": "pain ache",
    "दर्द": "pain ache",
    "sirdard": "headache",
    "सिरदर्द": "headache",
}


def _strip_negated_phrases(query: str) -> str:
    """Remove negated symptom mentions (e.g., 'no chest pain') before KB lookup."""
    cleaned = re.sub(
        r"\b(?:no|not|without|denies|absent)\s+(?:[\w/-]+\s+){0,2}[\w/-]+",
        " ",
        query,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[\u0900-\u097F]+\s+(?:नहीं|नही)", " ", cleaned)
    return cleaned


def _extract_clinical_terms(query: str) -> tuple[list[str], bool]:
    """Return (clinical_english_terms, is_hindi_or_hinglish)."""
    stripped = _strip_negated_phrases(query)
    raw_words = re.findall(r"[\w\u0900-\u097F]+", stripped.lower())
    hinglish_markers = {"inko", "isko", "unko", "kaise", "karu", "kare", "madad", "batao", "kya", "saanp", "khoon", "bukhar", "dard", "moch", "sujan", "pair", "khansi", "sardi", "zukam", "jukham", "chakkar"}
    is_hi_or_hinglish = any(
        any("\u0900" <= ch <= "\u097F" for ch in w) or w in hinglish_markers
        for w in raw_words
    )

    terms: list[str] = []
    for w in raw_words:
        if w in HINGLISH_CLINICAL_MAP:
            terms.extend(HINGLISH_CLINICAL_MAP[w].split())
        elif w not in FIRST_AID_STOPWORDS and len(w) > 2 and w.isascii():
            terms.append(w)

    # Deduplicate preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for t in terms:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    return unique, is_hi_or_hinglish


def _extract_primary_concepts(query: str) -> list[str]:
    """Return at most 1 primary English keyword per clinical concept for precise FTS ranking."""
    raw_words = re.findall(r"[\w\u0900-\u097F]+", _strip_negated_phrases(query).lower())
    concepts: list[str] = []
    for w in raw_words:
        if w in HINGLISH_CLINICAL_MAP:
            concepts.append(HINGLISH_CLINICAL_MAP[w].split()[0])
        elif w not in FIRST_AID_STOPWORDS and len(w) > 2 and w.isascii():
            concepts.append(w)
    return list(dict.fromkeys(concepts))


def _clean_kb_text(val: Any) -> str:
    s = str(val or "").strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            import json
            parsed = json.loads(s)
            if isinstance(parsed, list) and parsed:
                return str(parsed[0]).strip()
        except Exception:
            pass
        m = re.search(r"""['"]([^'"]+)['"]""", s)
        if m:
            return m.group(1).strip()
    return s


def _first_aid_action_priority(row: sqlite3.Row | dict[str, str], primary_terms: list[str] | None = None) -> int:
    """Rank multi-concept matches and actionable first-aid steps ahead of noisy/descriptive rows."""
    q = _clean_kb_text(row["question"]).lower()
    a = _clean_kb_text(row["answer"]).lower()
    text = f"{q} {a}"
    score = 0
    for pt in (primary_terms or []):
        if pt in text:
            score += 12
        if pt in q:
            score += 6
        if f"treat {pt}" in q or f"first aid for {pt}" in q:
            score += 10
    if "unable to cough" in q or "cannot cough" in q:
        score -= 12
    action_terms = (
        "first aid", "treat", "treating", "treatment", "how to ", "what should",
        "what do you do", "care", "apply", "compress", "remove", "wash", "clean",
        "elevate", "pressure", "emergency", "108", "911", "ambulance", "prevent",
        "antihistamine", "anaphylaxis", "step", "manage",
    )
    descriptive_terms = ("difference between", "main symptoms", "definition", "what is a ", "what are the symptoms")
    for tok in action_terms:
        if tok in text:
            score += 2
            if tok in q:
                score += 2
    for tok in descriptive_terms:
        if tok in q:
            score -= 4
    return score


def search_first_aid_kb(query: str, limit: int = 3, db_path: Path | None = None) -> list[dict[str, str]]:
    """Query offline SQLite FTS5 First-Aid knowledge base with Hinglish & concept-first ranking."""
    root = Path(__file__).resolve().parents[2]
    target = db_path or (root / "data" / "first_aid_kb.db")
    if not target.exists():
        return []

    tokens, _ = _extract_clinical_terms(query)
    if not tokens:
        return []
    primaries = _extract_primary_concepts(query)

    fetch_limit = max(limit * 6, 20)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    try:
        rows: list[sqlite3.Row] = []
        specific = [p for p in primaries if p not in {"foot", "hand", "head", "back", "eye", "ear"}]
        and_candidates = specific if len(specific) >= 2 else primaries
        if len(and_candidates) >= 2:
            and_query = " AND ".join(and_candidates[:3])
            rows = conn.execute(
                "SELECT question, answer, source FROM first_aid_fts WHERE first_aid_fts MATCH ? ORDER BY rank LIMIT ?",
                (and_query, fetch_limit),
            ).fetchall()

        if len(rows) < limit:
            seen_q = {_clean_kb_text(r["question"]) for r in rows}
            or_query = " OR ".join(tokens[:10])
            or_rows = conn.execute(
                "SELECT question, answer, source FROM first_aid_fts WHERE first_aid_fts MATCH ? ORDER BY rank LIMIT ?",
                (or_query, fetch_limit),
            ).fetchall()
            rows = list(rows) + [r for r in or_rows if _clean_kb_text(r["question"]) not in seen_q]

        cleaned = [
            {
                "question": _clean_kb_text(r["question"]),
                "answer": _clean_kb_text(r["answer"]),
                "source": str(r["source"] or ""),
            }
            for r in rows
        ]
        rank_keys = specific or primaries
        filtered = [
            r for r in cleaned
            if any(k in f"{r['question']} {r['answer']}".lower() for k in rank_keys)
        ]
        ranked = sorted(
            filtered,
            key=lambda r: (_first_aid_action_priority(r, rank_keys), -len(r["question"])),
            reverse=True,
        )
        return ranked[:limit]
    except Exception:
        return []
    finally:
        conn.close()


def answer_first_aid_question(
    question: str,
    gguf_path: str | Path | None = None,
    n_threads: int = 4,
    patient_context: dict[str, Any] | None = None,
    use_rag_slm: bool = True,
    is_hindi: bool = False,
) -> dict[str, Any]:
    """Answer any stage First-Aid question via Instant FTS5 KB (~20ms) or RAG-grounded GGUF SLM."""
    t0 = time.perf_counter()
    non_clinical = classify_non_clinical_input(question, vitals=None)
    if non_clinical == "wellness":
        return {
            "answer": (
                "अच्छा लगा कि मरीज ठीक महसूस कर रहा है! यदि बाद में कोई चोट, बुखार या लक्षण दिखे तो यहाँ लिखें।"
                if is_hindi
                else "Glad to hear the patient is feeling fine! If any injury, fever, or symptom occurs later, describe it here for instant First-Aid steps."
            ),
            "backend": "offline_wellness_response",
            "references": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    if non_clinical == "greeting" and not (patient_context and "inko" in question.lower()):
        return {
            "answer": (
                "नमस्ते! मैं GraminTriage-SLM हूँ। कृपया चोट, लक्षण या आपात स्थिति पूछें (जैसे: जलना, सांप काटना, खांसी, बुखार, खून बहना)।"
                if is_hindi
                else "Hello! I am GraminTriage-SLM, your offline rural health assistant. Ask any First-Aid or injury question (e.g., burn, snakebite, bleeding, cough, fever)."
            ),
            "backend": "offline_greeting_response",
            "references": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    terms, is_hi_hinglish = _extract_clinical_terms(question)

    # Enrich prompt / search query with active patient triage context when available
    ctx_summary = ""
    if patient_context and "req" in patient_context and "resp" in patient_context:
        ctx_req: TriageRequest = patient_context["req"]
        ctx_resp: TriageResponse = patient_context["resp"]
        ctx_summary = (
            f"Active Patient Context: Triage={ctx_resp.triage_level.value}; "
            f"Symptoms={ctx_req.symptoms}; RedFlags={', '.join(ctx_resp.red_flags_detected)}."
        )

    search_q = question if terms else (patient_context["req"].symptoms if patient_context else question)
    kb_refs = search_first_aid_kb(search_q, limit=3)
    rag_grounding = "\n".join(f"- {r['question']}: {r['answer']}" for r in kb_refs)

    ctx_is_clinical = True
    if patient_context and "req" in patient_context:
        ctx_is_clinical = classify_non_clinical_input(patient_context["req"].symptoms, patient_context["req"].vitals) is None

    # Never invoke slow GGUF generation if there are no clinical terms AND no active clinical patient context
    if not terms and not (patient_context and ctx_is_clinical):
        use_rag_slm = False

    # Instant KB / Context mode (or when user toggles off slow CPU SLM generation)
    if not use_rag_slm or not gguf_path:
        if not terms and patient_context and "req" in patient_context and "resp" in patient_context:
            ctx_req = patient_context["req"]
            ctx_resp = patient_context["resp"]
            cards = get_first_aid_cards(ctx_resp.triage_level, ctx_resp.guardrail_rules, ctx_req)
            if cards:
                c = cards[0]
                lines = [f"**{c.title_hi if is_hi_hinglish else c.title_en}**"]
                for s in (c.steps_hi if is_hi_hinglish else c.steps_en):
                    lines.append(f"- ✅ {s}")
                for d in (c.do_not_hi if is_hi_hinglish else c.do_not_en):
                    lines.append(f"- ⛔ {d}")
                return {
                    "answer": "\n".join(lines),
                    "backend": "offline_context_stabilization",
                    "references": kb_refs,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            actions = ctx_resp.recommended_actions_hi if is_hi_hinglish else ctx_resp.recommended_actions_en
            return {
                "answer": f"**{ctx_resp.triage_level.value}**: " + " | ".join(actions),
                "backend": "offline_context_stabilization",
                "references": kb_refs,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if not terms:
            msg = (
                "कृपया चोट या लक्षण लिखें (जैसे: सांप ने काटा, जलना, सीने में दर्द, खून बहना, बेहोशी) — या पहले ऊपर मरीज का ट्रायज चलाएं ताकि मैं उसी मरीज के लिए प्राथमिक उपचार बता सकूं।"
                if is_hi_hinglish
                else "Please mention the injury or symptom (e.g., snakebite, burn, chest pain, bleeding, fracture, choking), or run a patient triage above first so I can guide you for that patient."
            )
            return {
                "answer": msg,
                "backend": "offline_clarification_prompt",
                "references": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if kb_refs:
            return {
                "answer": kb_refs[0]["answer"],
                "backend": "offline_first_aid_kb",
                "references": kb_refs,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        return {
            "answer": "No exact First-Aid match found offline. Keep airway clear, control active bleeding with direct pressure, and call 108 if unstable.",
            "backend": "offline_first_aid_kb",
            "references": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # RAG-grounded GGUF SLM mode (prefills "1. " so the 1.5B SLM never emits anonymous
    # "Patient: age, sex" triage headers instead of direct First-Aid steps)
    rag_sys = (
        "You are a Rural First-Aid Guide in India. Respond ONLY in clear English (NEVER Chinese). "
        "Summarize the Reference Protocol below into 4 accurate, practical numbered care steps strictly matching the patient's problem. "
        "Do NOT invent unrelated procedures like CPR unless the patient is unconscious or not breathing."
    )
    rag_parts: list[str] = []
    if ctx_summary and not terms:
        rag_parts.append(ctx_summary)
    if rag_grounding:
        rag_parts.append(f"Reference Protocol:\n{rag_grounding}")
    rag_parts.append(
        f"Question: {question.strip()}\n"
        "Write 4 short numbered steps grounded strictly in the Reference Protocol above, "
        "plus when to visit PHC or call 108 if breathing difficulty occurs."
    )
    full_q = "\n\n".join(rag_parts)

    engine = LocalTriageEngine(gguf_path=gguf_path, n_threads=n_threads, use_grammar=False)
    if engine.backend == "llama_cpp_python":
        engine._ensure_loaded()
        msgs = [
            {"role": "system", "content": rag_sys},
            {"role": "user", "content": full_q},
        ]
        res = engine._slm.create_chat_completion(messages=msgs, temperature=0.1, max_tokens=240)
        answer = res["choices"][0]["message"]["content"].strip()
        return {
            "answer": answer,
            "backend": "rag_llama_cpp_python",
            "references": kb_refs,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if engine.backend == "llama_cli" and engine.gguf_path:
        cli_bin = engine._find_llama_cli() or "llama-cli"
        prompt = (
            f"<|im_start|>system\n{rag_sys}<|im_end|>\n"
            f"<|im_start|>user\n{full_q}<|im_end|>\n"
            f"<|im_start|>assistant\n1. "
        )
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
            tf.write(prompt)
            prompt_file = tf.name
        try:
            proc = subprocess.run(
                [
                    cli_bin, "-m", str(engine.gguf_path), "-f", prompt_file,
                    "-c", str(engine.n_ctx), "-n", "200", "--temp", "0.1",
                    "-t", str(engine.n_threads), "-no-cnv", "--no-display-prompt",
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, check=False,
            )
        finally:
            Path(prompt_file).unlink(missing_ok=True)
        out = proc.stdout.replace("[end of text]", "").strip()
        if out and not out.startswith("1."):
            out = "1. " + out
        out = re.sub(r"^1\.\s*\d+\.\s*", "1. ", out)
        return {
            "answer": out,
            "backend": "rag_llama_cli",
            "references": kb_refs,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Fallback if GGUF binary missing
    return answer_first_aid_question(
        question, gguf_path=None, n_threads=n_threads, patient_context=patient_context, use_rag_slm=False
    )
