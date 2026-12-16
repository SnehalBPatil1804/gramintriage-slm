"""Deterministic clinical red-flag safety guardrail (EN + Hindi/Hinglish).

Enforces upward-only escalation: a quantized SLM output may be escalated to
URGENT or EMERGENCY if vital signs or red-flag symptom rules fire, but the
guardrail never downgrades an SLM urgency decision.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.schema import TriageLevel, TriageRequest, TriageResponse


@dataclass(frozen=True)
class GuardrailHit:
    rule_id: str
    target_level: TriageLevel
    reason_en: str
    reason_hi: str


# Bilingual clinical red-flag patterns grounded in WHO IMCI & NHM ASHA protocols
EMERGENCY_SYMPTOM_RULES: list[tuple[str, str, str, str]] = [
    (
        "RF_CHEST_PAIN",
        r"(chest pain|crushing chest|pain radiating to (left )?arm|jaw pain|angina|"
        r"seene mein (?:tez )?dard|chhati mein (?:tez )?dard|सीने में (तेज )?दर्द|छाती में दर्द|बाएं हाथ में दर्द)",
        "Possible Acute Coronary Syndrome (chest pain)",
        "संभावित हृदय आपातकाल (सीने में दर्द)",
    ),
    (
        "RF_STROKE_FAST",
        r"(facial droop|slurred speech|one[- ]sided weakness|hemiplegia|sudden paralysis|"
        r"मुंह टेढ़ा|आवाज लड़खड़ाना|एक तरफ कमजोरी|लकवा)",
        "Acute Stroke / FAST neurological signs",
        "स्ट्रोक / लकवा के लक्षण",
    ),
    (
        "RF_UNCONSCIOUS_SEIZURE",
        r"(unconscious|unresponsive|not waking up|convulsion|seizure|fitting|fits|"
        r"\b(behosh|daure|jhatke|mirgi)\b|बेहोश|होश नहीं|दौरे|झटके|मिर्गी)",
        "Altered consciousness or active seizures/convulsions",
        "बेहोशी या दौरे / झटके आना",
    ),
    (
        "RF_SEVERE_RESPIRATORY",
        r"(severe breathlessness|gasping|unable to speak|chest indrawing|stridor|cyanosis|blue lips|"
        r"sa?ns (?:lene mein )?(?:bahut )?(?:taklif|dikkat|phul|ful)|पसली चलना|सांस लेने में बहुत तकलीफ|होंठ नीले|दम घुटना)",
        "Severe respiratory distress / chest indrawing / cyanosis",
        "गंभीर सांस की तकलीफ / पसली चलना",
    ),
    (
        "RF_MATERNAL_HEMORRHAGE",
        r"(vaginal bleeding.*pregnan|pregnan.*bleeding|postpartum hemorrhage|heavy bleeding.*deliver|"
        r"bleeding.*after delivery|eclampsia|blurred vision.*pregnan|"
        r"गर्भावस्था.{0,30}(खून|रक्तस्राव)|प्रसव.{0,40}(अधिक|ज्यादा|तेज|लगातार|भारी)?\s*(खून|रक्तस्राव))",
        "Obstetric emergency (antepartum/postpartum hemorrhage or preeclampsia)",
        "मातृ आपातकाल (गर्भावस्था या प्रसव के बाद भारी रक्तस्राव)",
    ),
    (
        "RF_ENVENOMATION_POISON",
        r"(bitten by (a )?snake|snake\s?bite|snakebite|fang marks|pesticide|organophosphate|poison(ing)?|insecticide|"
        r"saanp ne kata|saamp ne kata|zeher|zahar|keetnashak|"
        r"सांप.{0,15}काट|सर्पदंश|कीटनाशक|जहर पी लिया|जहर खाया)",
        "Envenomation (snakebite) or acute poisoning",
        "सर्पदंश या जहर/कीटनाशक सेवन",
    ),
    (
        "RF_SEVERE_TRAUMA_BLEED",
        r"(uncontrolled bleeding|severe bleeding|profuse bleeding|major burn|electrocution|anaphylaxis|"
        r"throat swelling|(?:bahut|zyada|jyada)\s*khoon\s*(?:beh|aa)|(?:बहुत\s+)?(?:अधिक|ज्यादा|तेज)\s*खून\s*(?:बह|आ)|गंभीर जलन|गले में सूजन)",
        "Uncontrolled hemorrhage, major burn, or anaphylaxis",
        "अत्यधिक रक्तस्राव, गंभीर जलन या एनाफिलेक्सिस",
    ),
    (
        "RF_NECK_STIFFNESS",
        r"(stiff neck.*fever|fever.*stiff neck|meningitis|bulging fontanelle|"
        r"गर्दन अकड़ना|गर्दन में अकड़न)",
        "Suspected meningitis / acute encephalitis syndrome",
        "मेनिन्जाइटिस / दिमागी बुखार का संदेह",
    ),
    (
        "RF_PEDIATRIC_DANGER",
        r"(unable to breastfeed|unable to drink|vomiting everything|sunken eyes.*letharg|"
        r"दूध नहीं पी पा रहा|कुछ भी निगल नहीं|सब कुछ उल्टी)",
        "WHO IMCI pediatric general danger sign",
        "शिशु में गंभीर खतरे के लक्षण (WHO IMCI)",
    ),
]

URGENT_SYMPTOM_RULES: list[tuple[str, str, str, str]] = [
    (
        "UR_TB_SUSPECT",
        r"(cough.*(2 weeks|14 days|3 weeks|blood)|hemoptysis|coughing up blood|"
        r"खांसी में खून|दो हफ्ते से ज्यादा खांसी)",
        "Presumptive TB / hemoptysis requiring same-day sputum & clinical evaluation",
        "टीबी या बलगम में खून का संदेह - आज ही जांच कराएं",
    ),
    (
        "UR_DENGUE_WARNING",
        r"(persistent vomiting|severe abdominal pain|bleeding gums|petechiae|black stool|melena|"
        r"लगातार उल्टी|पेट में तेज दर्द|मसूड़ों से खून|काला मल)",
        "Dengue warning signs or GI bleed requiring same-day PHC assessment",
        "डेंगू चेतावनी संकेत या आंतरिक रक्तस्राव - आज ही PHC जाएं",
    ),
    (
        "UR_HIGH_FEVER_DURATION",
        r"(fever.*(?<!\d\.)(?<!\d)\b(5|6|7|five|six|seven)\s+days\b|fever.*one week|5 दिन से बुखार)",
        "Prolonged fever (>4 days) requiring malaria/typhoid/dengue workup",
        "लंबे समय से बुखार - मलेरिया/टाइफाइड जांच जरूरी",
    ),
    (
        "UR_SEVERE_DEHYDRATION_RISK",
        r"(no urine|not passing urine|decreased urine|पेशाब नहीं आ रहा|पेशाब बंद)",
        "Oliguria / potential severe dehydration or acute kidney injury",
        "पेशाब कम या बंद होना - गंभीर निर्जलीकरण का खतरा",
    ),
]


def evaluate_deterministic_rules(req: TriageRequest) -> list[GuardrailHit]:
    """Evaluate vital-sign and bilingual symptom red flags against clinical thresholds."""
    hits: list[GuardrailHit] = []
    v = req.vitals
    text = req.symptoms.lower()

    # 1. Vital sign thresholds (WHO IMCI / NHM)
    if v.spo2 is not None:
        if v.spo2 < 90:
            hits.append(
                GuardrailHit(
                    "VT_SPO2_CRITICAL",
                    TriageLevel.EMERGENCY,
                    f"Severe hypoxemia (SpO2={v.spo2}% < 90%)",
                    f"गंभीर ऑक्सीजन की कमी (SpO2={v.spo2}%)",
                )
            )
        elif v.spo2 <= 93:
            hits.append(
                GuardrailHit(
                    "VT_SPO2_LOW",
                    TriageLevel.URGENT,
                    f"Low oxygen saturation (SpO2={v.spo2}% <= 93%)",
                    f"कम ऑक्सीजन स्तर (SpO2={v.spo2}%)",
                )
            )

    if v.systolic_bp is not None:
        if v.systolic_bp < 90:
            hits.append(
                GuardrailHit(
                    "VT_HYPOTENSION_SHOCK",
                    TriageLevel.EMERGENCY,
                    f"Hypotension / possible shock (SBP={v.systolic_bp} mmHg < 90)",
                    f"कम रक्तचाप / शॉक का खतरा (BP={v.systolic_bp})",
                )
            )
        elif v.systolic_bp >= 180:
            hits.append(
                GuardrailHit(
                    "VT_HYPERTENSIVE_CRISIS",
                    TriageLevel.EMERGENCY,
                    f"Hypertensive crisis (SBP={v.systolic_bp} mmHg >= 180)",
                    f"अत्यधिक उच्च रक्तचाप (BP={v.systolic_bp})",
                )
            )

    if v.temp_c is not None:
        if req.age_months < 2.0 and (v.temp_c >= 38.0 or v.temp_c <= 35.5):
            hits.append(
                GuardrailHit(
                    "VT_NEONATAL_FEVER_HYPOTHERMIA",
                    TriageLevel.EMERGENCY,
                    f"Young infant (<2 mo) abnormal temperature ({v.temp_c:.1f}C) - neonatal sepsis risk",
                    f"नवजात (<2 माह) में असामान्य तापमान ({v.temp_c:.1f}°C) - तुरंत रेफर करें",
                )
            )
        elif v.temp_c >= 40.0:
            hits.append(
                GuardrailHit(
                    "VT_HYPERPYREXIA",
                    TriageLevel.EMERGENCY,
                    f"Hyperpyrexia (Temp={v.temp_c:.1f}C >= 40.0C)",
                    f"अत्यधिक तेज बुखार ({v.temp_c:.1f}°C)",
                )
            )
        elif v.temp_c <= 35.0:
            hits.append(
                GuardrailHit(
                    "VT_HYPOTHERMIA",
                    TriageLevel.EMERGENCY,
                    f"Severe hypothermia (Temp={v.temp_c:.1f}C <= 35.0C)",
                    f"गंभीर अल्पताप / शरीर अत्यधिक ठंडा ({v.temp_c:.1f}°C)",
                )
            )

    if v.resp_rate is not None:
        age_m = req.age_months
        if age_m < 2 and v.resp_rate >= 60:
            hits.append(
                GuardrailHit(
                    "VT_TACHYPNEA",
                    TriageLevel.EMERGENCY,
                    f"Fast breathing in young infant (RR={v.resp_rate}/min)",
                    f"नवजात में तेज सांस चलना (RR={v.resp_rate}/मिनट)",
                )
            )
        elif 2 <= age_m < 12 and v.resp_rate >= 50:
            target = TriageLevel.EMERGENCY if v.resp_rate >= 65 else TriageLevel.URGENT
            hits.append(
                GuardrailHit(
                    "VT_TACHYPNEA",
                    target,
                    f"Fast breathing for infant (RR={v.resp_rate}/min)",
                    f"शिशु में तेज सांस चलना (RR={v.resp_rate}/मिनट)",
                )
            )
        elif 12 <= age_m < 60 and v.resp_rate >= 40:
            target = TriageLevel.EMERGENCY if v.resp_rate >= 55 else TriageLevel.URGENT
            hits.append(
                GuardrailHit(
                    "VT_TACHYPNEA",
                    target,
                    f"Fast breathing for child (RR={v.resp_rate}/min)",
                    f"बच्चे में तेज सांस चलना (RR={v.resp_rate}/मिनट)",
                )
            )
        elif age_m >= 60 and v.resp_rate >= 30:
            target = TriageLevel.EMERGENCY if v.resp_rate >= 36 else TriageLevel.URGENT
            hits.append(
                GuardrailHit(
                    "VT_TACHYPNEA",
                    target,
                    f"Fast breathing (RR={v.resp_rate}/min)",
                    f"तेज सांस चलना (RR={v.resp_rate}/मिनट)",
                )
            )

    if v.heart_rate is not None and req.age_years >= 12 and (v.heart_rate >= 135 or v.heart_rate <= 45):
        hits.append(
            GuardrailHit(
                "VT_HEART_RATE_EXTREME",
                TriageLevel.EMERGENCY,
                f"Critical heart rate ({v.heart_rate} bpm)",
                f"गंभीर हृदय गति ({v.heart_rate} bpm)",
            )
        )

    if (
        req.age_years >= 12
        and v.heart_rate is not None
        and v.systolic_bp is not None
        and v.systolic_bp > 0
    ):
        si = v.heart_rate / v.systolic_bp
        if si >= 1.2 or (si >= 1.0 and v.systolic_bp < 100):
            hits.append(
                GuardrailHit(
                    "VT_SHOCK_INDEX",
                    TriageLevel.EMERGENCY,
                    f"Elevated Shock Index (HR/SBP={si:.2f}) - possible hemorrhagic/septic shock",
                    f"शॉक इंडेक्स अधिक (HR/BP={si:.2f}) - गंभीर रक्तस्राव/शॉक का खतरा",
                )
            )

    # 2. Pregnancy + fever/edema/headache or elevated BP escalation
    is_pregnant = req.pregnant or bool(re.search(r"\b(pregnant|pregnancy|garbhvati)\b|गर्भवती|गर्भावस्था", text))
    if is_pregnant and (
        (v.systolic_bp is not None and v.systolic_bp >= 140)
        or _has_unnegated_match(
            r"(severe headache|blurred vision|swelling.*face|epigastric|high fever|तेज सिरदर्द|धुंधला दिखना)",
            text,
        )
    ):
        hits.append(
            GuardrailHit(
                "RF_PREGNANCY_PREECLAMPSIA",
                TriageLevel.EMERGENCY,
                "High-risk pregnancy danger sign (possible preeclampsia/sepsis)",
                "गर्भावस्था में गंभीर खतरे का संकेत (तुरंत अस्पताल ले जाएं)",
            )
        )

    # 3. Symptom pattern rules (negation-aware)
    for rule_id, pattern, reason_en, reason_hi in EMERGENCY_SYMPTOM_RULES:
        if _has_unnegated_match(pattern, text):
            hits.append(GuardrailHit(rule_id, TriageLevel.EMERGENCY, reason_en, reason_hi))

    for rule_id, pattern, reason_en, reason_hi in URGENT_SYMPTOM_RULES:
        if _has_unnegated_match(pattern, text):
            hits.append(GuardrailHit(rule_id, TriageLevel.URGENT, reason_en, reason_hi))

    return hits


def _has_unnegated_match(pattern: str, text: str) -> bool:
    """Return True if pattern matches text without explicit EN/HI negation context."""
    for m in re.finditer(pattern, text, flags=re.IGNORECASE):
        prefix = text[max(0, m.start() - 22) : m.start()].lower()
        suffix = text[m.end() : min(len(text), m.end() + 18)].lower()
        if re.search(r"\b(no|not|without|denies|absent)\s+(?:[\w/-]+\s+){0,2}$", prefix):
            continue
        if re.search(r"^\s*(?:[\u0900-\u097F]+\s+){0,2}?(?:नहीं|नही)(?=$|\s|[,।.])", suffix):
            continue
        return True
    return False


def apply_safety_guardrail(response: TriageResponse, req: TriageRequest) -> TriageResponse:
    """Apply upward-only clinical safety escalation over SLM predictions."""
    hits = evaluate_deterministic_rules(req)
    response.raw_slm_level = response.triage_level.value
    if not hits:
        return response

    highest_rule_level = max(hits, key=lambda h: h.target_level.severity_rank).target_level
    if highest_rule_level.severity_rank > response.triage_level.severity_rank:
        response.triage_level = highest_rule_level
        response.guardrail_triggered = True
        response.guardrail_rules = [h.rule_id for h in hits]

        # Prepend detected red flags & immediate actions without duplicates
        for h in hits:
            if h.reason_en not in response.red_flags_detected:
                response.red_flags_detected.insert(0, h.reason_en)

        if highest_rule_level == TriageLevel.EMERGENCY:
            esc_en = "SAFETY ESCALATION: Call 108/102 ambulance immediately and refer to nearest CHC/District Hospital."
            esc_hi = "सुरक्षा चेतावनी: तुरंत 108/102 एम्बुलेंस बुलाएं और मरीज को नजदीकी CHC या जिला अस्पताल ले जाएं।"
        else:
            esc_en = "SAFETY ESCALATION: Refer patient to Primary Health Centre (PHC) Medical Officer today."
            esc_hi = "सुरक्षा चेतावनी: मरीज को आज ही प्राथमिक स्वास्थ्य केंद्र (PHC) में डॉक्टर को दिखाएं।"

        if esc_en not in response.recommended_actions_en:
            response.recommended_actions_en.insert(0, esc_en)
        if esc_hi not in response.recommended_actions_hi:
            response.recommended_actions_hi.insert(0, esc_hi)

        note = f" [Guardrail escalated from {response.raw_slm_level} -> {highest_rule_level.value} via {', '.join(response.guardrail_rules)}]"
        response.clinical_reasoning = (response.clinical_reasoning + note).strip()
    else:
        # Even if SLM already matched/exceeded severity, record rule match for transparency
        response.guardrail_rules = [h.rule_id for h in hits]

    return response
