"""Clinical triage schema, ChatML prompt formatting, and JSON parsing utilities."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class TriageLevel(str, Enum):
    """Four-tier clinical triage classification aligned with WHO/NHM ASHA protocols."""

    EMERGENCY = "EMERGENCY"
    URGENT = "URGENT"
    ROUTINE = "ROUTINE"
    SELF_CARE = "SELF_CARE"

    @property
    def severity_rank(self) -> int:
        return {
            TriageLevel.SELF_CARE: 1,
            TriageLevel.ROUTINE: 2,
            TriageLevel.URGENT: 3,
            TriageLevel.EMERGENCY: 4,
        }[self]

    @property
    def label_hi(self) -> str:
        return {
            TriageLevel.EMERGENCY: "आपातकालीन (तुरंत रेफर करें)",
            TriageLevel.URGENT: "तत्काल (आज ही डॉक्टर/PHC दिखाएं)",
            TriageLevel.ROUTINE: "सामान्य जांच (2-3 दिन में OPD)",
            TriageLevel.SELF_CARE: "घरेलू देखभाल एवं निगरानी",
        }[self]

    @property
    def urgency_window(self) -> str:
        return {
            TriageLevel.EMERGENCY: "Immediate (0-1 hour) - Call 108 / CHC / District Hospital",
            TriageLevel.URGENT: "Within 6-24 hours - PHC / Medical Officer today",
            TriageLevel.ROUTINE: "Within 2-3 days - Sub-Center / PHC OPD",
            TriageLevel.SELF_CARE: "Home management - ASHA follow-up in 48 hours",
        }[self]

    @property
    def color_hex(self) -> str:
        return {
            TriageLevel.EMERGENCY: "#DC2626",
            TriageLevel.URGENT: "#D97706",
            TriageLevel.ROUTINE: "#16A34A",
            TriageLevel.SELF_CARE: "#2563EB",
        }[self]


LEVEL_ORDER = [
    TriageLevel.EMERGENCY,
    TriageLevel.URGENT,
    TriageLevel.ROUTINE,
    TriageLevel.SELF_CARE,
]

SYSTEM_PROMPT = (
    "You are GraminTriage, an offline clinical triage assistant for rural Community Health "
    "Workers (ASHA/ANM) in India following WHO IMCI and NHM guidelines. "
    "Given patient demographics, vitals, and symptoms (in English or Hindi), classify the case "
    "into exactly one triage_level: EMERGENCY, URGENT, ROUTINE, or SELF_CARE. "
    "Prioritize patient safety: never under-triage red-flag symptoms. "
    "Respond ONLY with a valid JSON object containing keys: "
    "triage_level, red_flags_detected, clinical_reasoning, "
    "recommended_actions_en, recommended_actions_hi, follow_up_questions."
)

FIRST_AID_SYSTEM_PROMPT = (
    "You are GraminTriage First-Aid Assistant for rural Community Health Workers and first responders. "
    "Given an injury, acute emergency, or first-aid question at any stage of care, provide clear, "
    "accurate, step-by-step pre-hospital first-aid instructions, critical precautions (what NOT to do), "
    "and when to escalate immediately to a hospital / 108 ambulance."
)


@dataclass
class PatientVitals:
    """Optional vital signs recorded by a community health worker."""

    temp_c: float | None = None
    spo2: int | None = None
    heart_rate: int | None = None
    resp_rate: int | None = None
    systolic_bp: int | None = None

    def to_summary_str(self) -> str:
        parts: list[str] = []
        if self.temp_c is not None:
            parts.append(f"Temp={self.temp_c:.1f}C")
        if self.spo2 is not None:
            parts.append(f"SpO2={self.spo2}%")
        if self.heart_rate is not None:
            parts.append(f"HR={self.heart_rate}bpm")
        if self.resp_rate is not None:
            parts.append(f"RR={self.resp_rate}/min")
        if self.systolic_bp is not None:
            parts.append(f"SBP={self.systolic_bp}mmHg")
        return ", ".join(parts) if parts else "Not recorded"


@dataclass
class TriageRequest:
    """Structured triage input from a rural clinic or mobile app."""

    age_years: float
    sex: str
    symptoms: str
    duration_days: float = 1.0
    pregnant: bool = False
    vitals: PatientVitals = field(default_factory=PatientVitals)
    language: str = "en"
    case_id: str | None = None
    category: str | None = None

    @property
    def age_months(self) -> float:
        return self.age_years * 12.0


@dataclass
class TriageResponse:
    """Structured triage decision returned by the SLM + Safety Guardrail."""

    triage_level: TriageLevel
    red_flags_detected: list[str] = field(default_factory=list)
    clinical_reasoning: str = ""
    recommended_actions_en: list[str] = field(default_factory=list)
    recommended_actions_hi: list[str] = field(default_factory=list)
    follow_up_questions: list[str] = field(default_factory=list)
    guardrail_triggered: bool = False
    guardrail_rules: list[str] = field(default_factory=list)
    raw_slm_level: str | None = None
    json_valid: bool = True
    latency_ms: float = 0.0
    tokens_per_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["triage_level"] = self.triage_level.value
        data["triage_label_hi"] = self.triage_level.label_hi
        data["urgency_window"] = self.triage_level.urgency_window
        return data

    def to_target_json(self) -> str:
        """Compact JSON used as supervised fine-tuning target."""
        payload = {
            "triage_level": self.triage_level.value,
            "red_flags_detected": self.red_flags_detected,
            "clinical_reasoning": self.clinical_reasoning,
            "recommended_actions_en": self.recommended_actions_en,
            "recommended_actions_hi": self.recommended_actions_hi,
            "follow_up_questions": self.follow_up_questions,
        }
        return json.dumps(payload, ensure_ascii=False)


def format_triage_user_prompt(req: TriageRequest) -> str:
    """Format patient intake data into a compact deterministic prompt for 1.5B SLM."""
    age_str = (
        f"{int(round(req.age_months))} months"
        if req.age_years < 1.0
        else f"{req.age_years:g} years"
    )
    preg_str = "Yes" if req.pregnant else "No"
    return (
        f"Patient: {age_str}, {req.sex}, Pregnant: {preg_str}\n"
        f"Duration: {req.duration_days:g} days\n"
        f"Vitals: {req.vitals.to_summary_str()}\n"
        f"Symptoms: {req.symptoms.strip()}"
    )


def format_chatml_messages(req: TriageRequest, target: TriageResponse | None = None) -> list[dict[str, str]]:
    """Build ChatML message list compatible with Qwen2.5-1.5B-Instruct."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_triage_user_prompt(req)},
    ]
    if target is not None:
        messages.append({"role": "assistant", "content": target.to_target_json()})
    return messages


def format_first_aid_chatml(question: str, answer: str | None = None) -> list[dict[str, str]]:
    """Build multi-task ChatML messages for free-text First-Aid Q&A guidance."""
    messages = [
        {"role": "system", "content": FIRST_AID_SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer.strip()})
    return messages


def normalize_triage_level(raw: str | None) -> TriageLevel | None:
    """Normalize string variants into TriageLevel enum."""
    if not raw:
        return None
    cleaned = raw.strip().upper().replace("-", "_").replace(" ", "_")
    aliases = {
        "EMERGENCY": TriageLevel.EMERGENCY,
        "RED": TriageLevel.EMERGENCY,
        "IMMEDIATE": TriageLevel.EMERGENCY,
        "CRITICAL": TriageLevel.EMERGENCY,
        "URGENT": TriageLevel.URGENT,
        "YELLOW": TriageLevel.URGENT,
        "SAME_DAY": TriageLevel.URGENT,
        "ROUTINE": TriageLevel.ROUTINE,
        "GREEN": TriageLevel.ROUTINE,
        "OPD": TriageLevel.ROUTINE,
        "SELF_CARE": TriageLevel.SELF_CARE,
        "SELFCARE": TriageLevel.SELF_CARE,
        "BLUE": TriageLevel.SELF_CARE,
        "HOME_CARE": TriageLevel.SELF_CARE,
    }
    return aliases.get(cleaned)


def parse_triage_json(raw_text: str) -> tuple[TriageResponse, bool]:
    """
    Parse raw SLM output into TriageResponse.

    Returns (response, json_valid). If JSON is malformed or missing keys, falls back
    gracefully while marking json_valid=False so benchmarks accurately measure
    structured-output degradation under quantization.
    """
    text = raw_text.strip()
    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidate = fence_match.group(1) if fence_match else text

    # Locate outermost JSON object even if leading/trailing markers like [end of text] exist
    first_brace = candidate.find("{")
    last_brace = candidate.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidate = candidate[first_brace : last_brace + 1]

    try:
        obj = json.loads(candidate)
        if not isinstance(obj, dict):
            raise ValueError("Top-level JSON is not an object")
        level = normalize_triage_level(str(obj.get("triage_level", "")))
        if level is None:
            raise ValueError(f"Invalid triage_level: {obj.get('triage_level')}")

        def _as_str_list(val: Any) -> list[str]:
            if isinstance(val, list):
                return [str(x).strip() for x in val if str(x).strip()]
            if isinstance(val, str) and val.strip():
                return [val.strip()]
            return []

        resp = TriageResponse(
            triage_level=level,
            red_flags_detected=_as_str_list(obj.get("red_flags_detected")),
            clinical_reasoning=str(obj.get("clinical_reasoning", "")).strip(),
            recommended_actions_en=_as_str_list(obj.get("recommended_actions_en")),
            recommended_actions_hi=_as_str_list(obj.get("recommended_actions_hi")),
            follow_up_questions=_as_str_list(obj.get("follow_up_questions")),
            raw_slm_level=level.value,
            json_valid=True,
        )
        return resp, True
    except Exception:
        # Regex fallback to extract severity keyword when quantized model breaks JSON
        fallback_level = TriageLevel.URGENT  # conservative default on parse failure
        for lvl in LEVEL_ORDER:
            if re.search(rf"\b{lvl.value}\b", text, flags=re.IGNORECASE):
                fallback_level = lvl
                break
        resp = TriageResponse(
            triage_level=fallback_level,
            red_flags_detected=[],
            clinical_reasoning="Structured JSON parse failed; conservative fallback applied.",
            recommended_actions_en=[
                "Verify patient vitals manually and consult PHC Medical Officer if symptoms worsen."
            ],
            recommended_actions_hi=[
                "मरीज के वाइटल्स दोबारा जांचें और लक्षण बढ़ने पर नजदीकी PHC डॉक्टर से संपर्क करें।"
            ],
            follow_up_questions=[],
            raw_slm_level=fallback_level.value,
            json_valid=False,
        )
        return resp, False
