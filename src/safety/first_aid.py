"""Offline bilingual first-aid & pre-referral stabilization checklists.

Automatically generates case-tailored First-Aid instructions directly from
entered patient vitals, age/pregnancy context, symptoms, and detected red flags
without requiring the health worker to manually ask a separate question.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from src.schema import TriageLevel, TriageRequest, TriageResponse


@dataclass(frozen=True)
class FirstAidCard:
    card_id: str
    title_en: str
    title_hi: str
    steps_en: list[str]
    steps_hi: list[str]
    do_not_en: list[str]
    do_not_hi: list[str]


FIRST_AID_CATALOG: dict[str, FirstAidCard] = {
    "RF_CHEST_PAIN": FirstAidCard(
        card_id="FA_CARDIAC",
        title_en="Suspected Heart Attack Stabilization (While Waiting for 108)",
        title_hi="हृदय आघात (सीने में दर्द) — एम्बुलेंस आने तक प्राथमिक सहायता",
        steps_en=[
            "Seat the patient comfortably in a semi-upright (45-degree) resting position.",
            "Loosen tight clothing around chest and neck; keep surroundings calm.",
            "Monitor consciousness and pulse every 5 minutes until ambulance arrives.",
        ],
        steps_hi=[
            "मरीज को 45 डिग्री सहारे के साथ आराम से बैठाएं, बिल्कुल न चलाएं।",
            "छाती और गले के पास के तंग कपड़े ढीले करें और शांत वातावरण रखें।",
            "एम्बुलेंस आने तक हर 5 मिनट में होश और नाड़ी की जांच करें।",
        ],
        do_not_en=["Do NOT allow patient to walk or climb stairs.", "Do NOT give heavy food or water if breathless/dizzy."],
        do_not_hi=["मरीज को बिल्कुल पैदल न चलाएं।", "सांस फूलने या चक्कर आने पर पानी/खाना न दें।"],
    ),
    "RF_STROKE_FAST": FirstAidCard(
        card_id="FA_STROKE",
        title_en="Acute Stroke Pre-Hospital Care",
        title_hi="स्ट्रोक / लकवा — अस्पताल पहुंचने से पहले देखभाल",
        steps_en=[
            "Note the exact clock time symptoms started (critical for CT/thrombolysis window).",
            "Lay patient on their side (recovery position) with head slightly elevated (~30 deg).",
            "Keep airway clear if slurred speech or drooling is present.",
        ],
        steps_hi=[
            "लक्षण शुरू होने का सटीक समय लिख लें (अस्पताल इलाज के लिए अत्यंत जरूरी)।",
            "मरीज को करवट लिटाएं और सिर थोड़ा ऊपर (~30 डिग्री) रखें।",
            "लार टपकने या बोलने में दिक्कत हो तो सांस का रास्ता साफ रखें।",
        ],
        do_not_en=["Do NOT give aspirin, water, or oral tablets (choking/hemorrhage risk)."],
        do_not_hi=["मुंह से पानी, खाना या कोई भी गोली बिल्कुल न दें।"],
    ),
    "RF_MATERNAL_HEMORRHAGE": FirstAidCard(
        card_id="FA_PPH",
        title_en="Obstetric Hemorrhage Emergency Stabilization",
        title_hi="मातृ रक्तस्राव आपातकाल — प्राथमिक देखभाल",
        steps_en=[
            "Lay mother flat and elevate legs slightly (shock position); cover with blanket to keep warm.",
            "If post-delivery bleeding: perform firm, gentle uterine fundus massage every 15 minutes.",
            "Empty bladder if full; keep clean pads to track blood loss for hospital doctors.",
        ],
        steps_hi=[
            "महिला को सीधा लिटाएं, पैर हल्के ऊपर रखें और कंबल से शरीर गर्म रखें।",
            "प्रसव के बाद रक्तस्राव हो तो पेट के निचले हिस्से (गर्भाशय) की हल्की मालिश करें।",
            "अस्पताल पहुंचने पर दिखाने के लिए भीगे हुए पैड की गिनती नोट करें।",
        ],
        do_not_en=["Do NOT pack the vagina with cloth or leaves.", "Do NOT wait for bleeding to stop on its own."],
        do_not_hi=["योनि के अंदर कपड़ा या कोई चीज न डालें।", "खून अपने आप रुकने का इंतजार न करें।"],
    ),
    "RF_ENVENOMATION_POISON": FirstAidCard(
        card_id="FA_SNAKE_POISON",
        title_en="Snakebite / Poisoning Pre-Referral Protocol",
        title_hi="सर्पदंश या जहर — सुरक्षित प्राथमिक उपचार",
        steps_en=[
            "Keep the victim calm and completely still; movement speeds venom spread.",
            "Immobilize the bitten limb using a loose splint/sling below heart level.",
            "For pesticide ingestion: keep in left lateral recovery position; bring bottle/label to CHC.",
        ],
        steps_hi=[
            "मरीज को शांत और बिल्कुल स्थिर रखें; चलने-फिरने से जहर तेजी से फैलता है।",
            "काटे हुए हाथ/पैर को लकड़ी की खपच्ची से स्थिर रखें (हृदय के स्तर से नीचे)।",
            "कीटनाशक के मामले में बाईं करवट लिटाएं और दवा की बोतल साथ ले जाएं।",
        ],
        do_not_en=[
            "Do NOT cut the wound, suck venom, or apply tight tourniquets.",
            "Do NOT waste time with faith healers or traditional herbs; reach ASV center fast.",
        ],
        do_not_hi=[
            "घाव पर चीरा न लगाएं, मुंह से न चूसें और कसकर रस्सी न बांधें।",
            "झाड़-फूंक में समय बर्बाद न करें; तुरंत एंटी-स्नेक वेनम केंद्र ले जाएं।",
        ],
    ),
    "RF_UNCONSCIOUS_SEIZURE": FirstAidCard(
        card_id="FA_SEIZURE",
        title_en="Seizure / Unconscious Patient Airway Care",
        title_hi="दौरे या बेहोशी — श्वास नली सुरक्षा",
        steps_en=[
            "Turn patient gently onto their side (recovery position) so saliva/vomit drains out.",
            "Clear hard objects nearby and place soft cloth under the head.",
            "Time the seizure duration and watch breathing once jerking stops.",
        ],
        steps_hi=[
            "मरीज को धीरे से बाईं करवट लिटाएं ताकि लार या उल्टी बाहर निकल सके।",
            "आसपास की कठोर चीजें हटाएं और सिर के नीचे मुलायम कपड़ा रखें।",
            "दौरे का समय नोट करें और झटके रुकने के बाद सांस जांचें।",
        ],
        do_not_en=["Do NOT put spoon, fingers, water, or onion/shoe in the mouth.", "Do NOT hold limbs down forcefully."],
        do_not_hi=["मुंह में चम्मच, उंगली, पानी या प्याज न डालें।", "हाथ-पैर जबरदस्ती न दबाएं।"],
    ),
    "VT_SPO2_CRITICAL": FirstAidCard(
        card_id="FA_HYPOXIA",
        title_en="Severe Breathing Distress / Low Oxygen Care",
        title_hi="गंभीर सांस की तकलीफ / कम ऑक्सीजन",
        steps_en=[
            "Keep patient upright or leaning slightly forward (tripod position); infants held upright on chest.",
            "Open windows for fresh airflow; start portable oxygen if available at Sub-Center/PHC.",
        ],
        steps_hi=[
            "मरीज को सीधा या हल्का आगे झुकाकर बैठाएं; छोटे बच्चे को गोद में सीधा पकड़ें।",
            "ताजी हवा के लिए खिड़की खोलें; उप-केंद्र पर उपलब्ध हो तो ऑक्सीजन शुरू करें।",
        ],
        do_not_en=["Do NOT lay a breathless patient flat on their back.", "Do NOT force oral fluids."],
        do_not_hi=["सांस फूलने पर मरीज को सीधा पीठ के बल न लिटाएं।"],
    ),
    "VT_HYPOTENSION_SHOCK": FirstAidCard(
        card_id="FA_SHOCK",
        title_en="Low BP / Circulatory Shock Stabilization",
        title_hi="कम रक्तचाप / शॉक — प्राथमिक स्थिरता",
        steps_en=[
            "Lay patient flat on back and raise legs 15–30 cm (unless breathless or head/spine injury).",
            "Cover with clean blanket/shawl to prevent heat loss and check pulse every 5 minutes.",
        ],
        steps_hi=[
            "मरीज को सीधा लिटाएं और पैरों को 15-30 सेमी ऊपर उठाएं (यदि सांस की तकलीफ या रीढ़ की चोट न हो)।",
            "शरीर को कंबल से ढककर गर्म रखें और हर 5 मिनट में नाड़ी जांचें।",
        ],
        do_not_en=["Do NOT force patient to sit up or stand.", "Do NOT give food/water if drowsy or fainting."],
        do_not_hi=["मरीज को खड़ा न करें या बैठाएं नहीं।", "बेहोशी/सुस्ती में पानी न पिलाएं।"],
    ),
    "VT_NEONATAL_HYPOTHERMIA": FirstAidCard(
        card_id="FA_KMC_WARMTH",
        title_en="Newborn / Hypothermia Warming (Kangaroo Mother Care)",
        title_hi="नवजात शिशु / कम तापमान — कंगारू मदर केयर (गर्माहट)",
        steps_en=[
            "Provide immediate skin-to-skin Kangaroo Mother Care (KMC) on mother's bare chest, covered with warm dry cloth and cap.",
            "Dry baby immediately if wet and keep away from cold drafts during transport.",
        ],
        steps_hi=[
            "बच्चे को तुरंत मां की छाती से चिपकाकर कंगारू मदर केयर (KMC) दें और गर्म सूखे कपड़े व टोपी पहनाएं।",
            "शिशु को ठंडी हवा से बचाकर तुरंत SNCU ले जाएं।",
        ],
        do_not_en=["Do NOT bathe a sick or cold newborn.", "Do NOT force feeds if baby is lethargic or unable to suck."],
        do_not_hi=["बीमार या ठंडे नवजात को बिल्कुल न नहलाएं।", "सुस्त बच्चे को जबरदस्ती दूध न पिलाएं।"],
    ),
    "VT_HYPERPYREXIA": FirstAidCard(
        card_id="FA_HIGH_FEVER",
        title_en="High Fever / Hyperpyrexia Cooling Care",
        title_hi="अत्यधिक तेज बुखार — सुरक्षित तापमान नियंत्रण",
        steps_en=[
            "Remove extra blankets/heavy clothes; perform lukewarm (tepid) water sponging on forehead, armpits, and groin.",
            "Give age/weight-appropriate Paracetamol if conscious and able to swallow safely.",
        ],
        steps_hi=[
            "अतिरिक्त कंबल/भारी कपड़े हटाएं और गुनगुने पानी की पट्टी माथे, बगल और जांघ के पास रखें।",
            "मरीज होश में हो तो उम्र/वजन के अनुसार पैरासिटामोल दें।",
        ],
        do_not_en=["Do NOT use ice-cold water or alcohol rubs (causes shivering and rebound spike)."],
        do_not_hi=["बर्फ का ठंडा पानी या स्पिरिट बिल्कुल न लगाएं।"],
    ),
    "FA_BLEEDING_TRAUMA": FirstAidCard(
        card_id="FA_BLEEDING",
        title_en="Active Bleeding & Wound Stabilization",
        title_hi="तेज रक्तस्राव और चोट — प्राथमिक रोकथाम",
        steps_en=[
            "Apply firm, continuous direct pressure over the wound with a clean cloth or sterile gauze for 10+ minutes.",
            "Elevate the bleeding limb above heart level if no fracture is suspected; bandage firmly without cutting circulation.",
        ],
        steps_hi=[
            "साफ कपड़े या गॉज से घाव पर लगातार 10 मिनट तक सीधा दबाव बनाए रखें।",
            "हड्डी टूटने का संदेह न हो तो चोट वाले अंग को हृदय के स्तर से ऊपर रखें।",
        ],
        do_not_en=["Do NOT remove soaked cloth—place a fresh pad on top.", "Do NOT apply cow dung, ash, mud, or turmeric."],
        do_not_hi=["खून से भीगा कपड़ा न हटाएं, उसके ऊपर नया साफ कपड़ा रखें।", "घाव पर गोबर, राख, मिट्टी या हल्दी न लगाएं।"],
    ),
    "FA_BURN_CARE": FirstAidCard(
        card_id="FA_BURN",
        title_en="Thermal / Chemical Burn First Aid",
        title_hi="जलने (बर्न) पर तुरंत प्राथमिक उपचार",
        steps_en=[
            "Cool the burn immediately under clean cool running water for 15–20 minutes.",
            "Gently remove rings/watches/loose non-sticking clothes before swelling starts; cover loosely with clean non-fluffy cloth.",
        ],
        steps_hi=[
            "जले हुए हिस्से पर तुरंत 15-20 मिनट तक साफ बहता ठंडा पानी डालें।",
            "सूजन आने से पहले अंगूठी/घड़ी उतारें और साफ कपड़े से हल्का ढकें।",
        ],
        do_not_en=["Do NOT apply ice, toothpaste, butter, oil, or ink.", "Do NOT burst burn blisters."],
        do_not_hi=["बर्फ, टूथपेस्ट, तेल, घी या स्याही बिल्कुल न लगाएं।", "फफोले न फोड़ें।"],
    ),
    "UR_MOD_DEHYDRATION": FirstAidCard(
        card_id="FA_ORS",
        title_en="ORS & Zinc Hydration Protocol (WHO IMCI)",
        title_hi="ORS और जिंक घोल बनाने व पिलाने की विधि",
        steps_en=[
            "Mix 1 full packet of WHO ORS in 1 liter of clean boiled-and-cooled drinking water.",
            "Give frequent small sips with a spoon (wait 10 min if child vomits, then resume slowly).",
            "Continue breastfeeding and give Zinc tablet dissolved in clean water/breastmilk.",
        ],
        steps_hi=[
            "1 पूरा ORS पैकेट 1 लीटर साफ उबालकर ठंडे किए पानी में घोलें।",
            "चम्मच से थोड़ी-थोड़ी देर में पिलाएं; उल्टी हो तो 10 मिनट रुककर फिर धीरे पिलाएं।",
            "स्तनपान जारी रखें और उम्र के अनुसार जिंक की गोली दें।",
        ],
        do_not_en=["Do NOT boil ORS after mixing.", "Do NOT give fizzy drinks or excessive sugar."],
        do_not_hi=["ORS घोलने के बाद पानी को उबालें नहीं।", "कोल्ड ड्रिंक या ज्यादा मीठा पेय न दें।"],
    ),
}


def get_first_aid_cards(
    triage_level: TriageLevel,
    guardrail_rules: list[str],
    req: TriageRequest,
) -> list[FirstAidCard]:
    """Select all relevant offline stabilization cards from entered vitals, rules, and symptoms."""
    cards: list[FirstAidCard] = []
    seen: set[str] = set()

    def _add(key: str) -> None:
        card = FIRST_AID_CATALOG.get(key)
        if card and card.card_id not in seen:
            cards.append(card)
            seen.add(card.card_id)

    for rule_id in guardrail_rules:
        if rule_id in ("VT_SPO2_LOW", "VT_TACHYPNEA", "RF_SEVERE_RESPIRATORY"):
            _add("VT_SPO2_CRITICAL")
        elif rule_id == "RF_PREGNANCY_PREECLAMPSIA":
            _add("RF_MATERNAL_HEMORRHAGE")
        elif rule_id == "RF_NECK_STIFFNESS":
            _add("RF_UNCONSCIOUS_SEIZURE")
        elif rule_id in ("VT_SHOCK_INDEX", "VT_HYPOTENSION_SHOCK"):
            _add("VT_HYPOTENSION_SHOCK")
        elif rule_id in ("VT_NEONATAL_FEVER_HYPOTHERMIA", "VT_HYPOTHERMIA"):
            if req.vitals.temp_c is not None and req.vitals.temp_c <= 35.8:
                _add("VT_NEONATAL_HYPOTHERMIA")
            else:
                _add("VT_HYPERPYREXIA")
        elif rule_id == "RF_SEVERE_TRAUMA_BLEED":
            if re.search(r"burn|जलन|आग", req.symptoms, flags=re.IGNORECASE):
                _add("FA_BURN_CARE")
            else:
                _add("FA_BLEEDING_TRAUMA")
        else:
            _add(rule_id)

    # Direct vital-driven checks even if guardrail didn't escalate (e.g., moderate fever 38.5C)
    v = req.vitals
    if v.temp_c is not None:
        if v.temp_c <= 35.5:
            _add("VT_NEONATAL_HYPOTHERMIA")
        elif v.temp_c >= 38.5:
            _add("VT_HYPERPYREXIA")
    if v.spo2 is not None and v.spo2 <= 93:
        _add("VT_SPO2_CRITICAL")
    if v.systolic_bp is not None and v.systolic_bp < 95:
        _add("VT_HYPOTENSION_SHOCK")

    # Symptom-driven stabilization cards
    text = req.symptoms.lower()
    if any(k in text for k in ["diarrhea", "watery stool", "ors", "dehydrat", "दस्त", "उल्टी"]):
        _add("UR_MOD_DEHYDRATION")
    if any(k in text for k in ["burn", "scald", "fire", "जलन", "आग", "झुलस"]):
        _add("FA_BURN_CARE")
    if any(k in text for k in ["bleed", "cut", "wound", "scrape", "खून", "चोट", "घाव", "खरोंच"]) and "FA_PPH" not in seen:
        _add("FA_BLEEDING_TRAUMA")

    if not cards and triage_level == TriageLevel.EMERGENCY:
        _add("VT_SPO2_CRITICAL")
    return cards


def generate_auto_first_aid_plan(
    req: TriageRequest,
    resp: TriageResponse,
) -> dict[str, Any]:
    """Build an automatic, case-specific First-Aid plan from entered vitals & symptoms."""
    from src.inference.local_runner import search_first_aid_kb

    cards = get_first_aid_cards(resp.triage_level, resp.guardrail_rules, req)
    vital_alerts_en: list[str] = []
    vital_alerts_hi: list[str] = []
    v = req.vitals

    if v.spo2 is not None and v.spo2 <= 93:
        vital_alerts_en.append(f"Low SpO2 ({v.spo2}%): Keep upright, loosen tight clothing, start O2 if available.")
        vital_alerts_hi.append(f"कम ऑक्सीजन (SpO2 {v.spo2}%): मरीज को सीधा बैठाएं और उपलब्ध हो तो ऑक्सीजन दें।")
    if v.temp_c is not None and v.temp_c >= 38.5:
        vital_alerts_en.append(f"Fever ({v.temp_c:.1f}°C): Lukewarm tepid sponging + oral hydration (avoid ice water).")
        vital_alerts_hi.append(f"तेज बुखार ({v.temp_c:.1f}°C): गुनगुने पानी की पट्टी करें और पानी/ORS पिलाएं।")
    elif v.temp_c is not None and v.temp_c <= 35.5:
        vital_alerts_en.append(f"Low Body Temp ({v.temp_c:.1f}°C): Immediate warm cover / Kangaroo Mother Care.")
        vital_alerts_hi.append(f"शरीर ठंडा ({v.temp_c:.1f}°C): तुरंत गर्म कपड़ा/कंगारू मदर केयर से गर्माहट दें।")
    if v.systolic_bp is not None and v.systolic_bp < 95:
        vital_alerts_en.append(f"Low BP ({v.systolic_bp} mmHg): Keep flat, elevate legs slightly, keep warm.")
        vital_alerts_hi.append(f"कम BP ({v.systolic_bp} mmHg): सीधा लिटाएं, पैर हल्के ऊपर रखें और गर्म रखें।")
    elif v.systolic_bp is not None and v.systolic_bp >= 160:
        vital_alerts_en.append(f"High BP ({v.systolic_bp} mmHg): Keep seated at rest; avoid exertion; monitor headache/vision.")
        vital_alerts_hi.append(f"उच्च BP ({v.systolic_bp} mmHg): आराम से बैठाएं और सिरदर्द/धुंधलापन जांचें।")

    kb_query = f"{req.symptoms} {' '.join(resp.red_flags_detected)}"
    kb_matches = search_first_aid_kb(kb_query, limit=2)

    return {
        "cards": cards,
        "vital_alerts_en": vital_alerts_en,
        "vital_alerts_hi": vital_alerts_hi,
        "kb_guidance": kb_matches,
    }
