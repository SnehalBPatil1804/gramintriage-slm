"""Curated bilingual (English + Hindi/Hinglish) rural healthcare triage dataset builder.

Generates protocol-grounded clinical scenarios aligned with WHO IMCI and NHM India
ASHA/ANM triage protocols across 4 triage tiers:
  - EMERGENCY (Red): Immediate referral / 108 ambulance / CHC stabilization
  - URGENT (Yellow): Same-day PHC / Medical Officer evaluation
  - ROUTINE (Green): Sub-center / PHC OPD within 2-3 days
  - SELF_CARE (Blue): Home supportive management + warning signs
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.schema import (
    PatientVitals,
    TriageLevel,
    TriageRequest,
    TriageResponse,
    format_chatml_messages,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"


@dataclass
class ClinicalArchetype:
    archetype_id: str
    category: str
    triage_level: TriageLevel
    age_range: tuple[float, float]
    sex_options: list[str]
    pregnant_prob: float
    duration_range: tuple[float, float]
    vitals_spec: dict[str, tuple[float, float] | None]
    symptoms_en: list[str]
    symptoms_hi: list[str]
    red_flags: list[str]
    reasoning: str
    actions_en: list[str]
    actions_hi: list[str]
    follow_ups: list[str]


ARCHETYPES: list[ClinicalArchetype] = [
    # ======================== EMERGENCY CASES ========================
    ClinicalArchetype(
        archetype_id="EM_ACS_CHEST",
        category="cardio_resp",
        triage_level=TriageLevel.EMERGENCY,
        age_range=(42, 75),
        sex_options=["Male", "Female"],
        pregnant_prob=0.0,
        duration_range=(0.1, 0.5),
        vitals_spec={"temp_c": (36.5, 37.3), "spo2": (91, 96), "heart_rate": (98, 128), "resp_rate": (20, 28), "systolic_bp": (86, 155)},
        symptoms_en=[
            "Crushing chest pain radiating to left arm and jaw with cold sweating and nausea",
            "Severe central chest heaviness for 45 minutes, sweating profusely, feeling dizzy",
            "Sudden chest tightness radiating to back and left shoulder with breathlessness",
        ],
        symptoms_hi=[
            "सीने में तेज दबाव वाला दर्द जो बाएं हाथ और जबड़े तक जा रहा है, ठंडा पसीना आ रहा है",
            "पिछले 1 घंटे से छाती में भारीपन और जलन, चक्कर और पसीना",
            "सीने में तेज दर्द के साथ सांस फूलना और घबराहट",
        ],
        red_flags=["Chest pain radiating to arm/jaw", "Diaphoresis / autonomic symptoms"],
        reasoning="Acute chest pain with radiation and diaphoresis suggests possible Acute Coronary Syndrome (MI).",
        actions_en=[
            "Call 108 ambulance immediately and arrange urgent transfer to CHC/District Hospital.",
            "Keep patient resting in semi-sitting position; do not allow walking.",
            "Give aspirin 300mg chewable only if patient is conscious, not allergic, and per PHC protocol.",
        ],
        actions_hi=[
            "तुरंत 108 एम्बुलेंस बुलाएं और मरीज को नजदीकी CHC या जिला अस्पताल रेफर करें।",
            "मरीज को आराम की स्थिति में बैठाएं, बिल्कुल चलने न दें।",
            "यदि मरीज होश में है और एलर्जी नहीं है तो चिकित्सक सलाह पर एस्पिरिन दें।",
        ],
        follow_ups=["Did pain start at rest or exertion?", "History of hypertension, diabetes, or prior heart attack?"],
    ),
    ClinicalArchetype(
        archetype_id="EM_STROKE_FAST",
        category="cardio_resp",
        triage_level=TriageLevel.EMERGENCY,
        age_range=(48, 80),
        sex_options=["Male", "Female"],
        pregnant_prob=0.0,
        duration_range=(0.1, 0.4),
        vitals_spec={"temp_c": (36.6, 37.4), "spo2": (93, 98), "heart_rate": (76, 110), "resp_rate": (18, 24), "systolic_bp": (165, 205)},
        symptoms_en=[
            "Sudden facial droop on right side, slurred speech, and weakness in right arm",
            "Patient suddenly unable to lift left arm and speech became garbled 30 minutes ago",
            "Acute one-sided weakness with mouth deviation and confusion",
        ],
        symptoms_hi=[
            "अचानक मुंह एक तरफ टेढ़ा हो गया, आवाज लड़खड़ा रही है और दाहिना हाथ कमजोर है",
            "आधे घंटे से एक तरफ लकवा जैसा लग रहा है और बोलने में दिक्कत है",
            "अचानक बाएं हाथ-पैर में कमजोरी और बोलने में परेशानी",
        ],
        red_flags=["Facial droop", "Slurred speech", "Acute focal neurological deficit"],
        reasoning="Acute FAST positive signs indicate probable stroke within thrombolysis golden window.",
        actions_en=[
            "Call 108 immediately; note exact time symptoms were first noticed.",
            "Transfer urgently to District Hospital with CT scan / stroke unit.",
            "Do not give food, water, or oral tablets due to aspiration risk.",
        ],
        actions_hi=[
            "तुरंत 108 एम्बुलेंस बुलाएं और लक्षण शुरू होने का सटीक समय नोट करें।",
            "सीटी स्कैन सुविधा वाले जिला अस्पताल में तत्काल ले जाएं।",
            "मरीज को मुंह से पानी या कोई गोली न दें।",
        ],
        follow_ups=["Exact time patient was last seen normal?", "Is patient diabetic or on blood thinners?"],
    ),
    ClinicalArchetype(
        archetype_id="EM_MATERNAL_PPH",
        category="maternal",
        triage_level=TriageLevel.EMERGENCY,
        age_range=(19, 38),
        sex_options=["Female"],
        pregnant_prob=0.7,
        duration_range=(0.1, 0.5),
        vitals_spec={"temp_c": (36.4, 37.5), "spo2": (90, 96), "heart_rate": (115, 142), "resp_rate": (22, 30), "systolic_bp": (74, 89)},
        symptoms_en=[
            "Heavy vaginal bleeding after home delivery 2 hours ago, patient pale and dizzy",
            "7 months pregnant with sudden bright red vaginal bleeding and severe abdominal pain",
            "Postpartum heavy bleeding soaking multiple cloths with cold extremities and tachycardia",
        ],
        symptoms_hi=[
            "प्रसव के 2 घंटे बाद बहुत अधिक खून बह रहा है, मरीज को चक्कर और कमजोरी आ रही है",
            "7 महीने की गर्भवती महिला को अचानक तेज रक्तस्राव और पेट दर्द",
            "डिलीवरी के बाद लगातार भारी खून बहना, हाथ-पैर ठंडे पड़ रहे हैं",
        ],
        red_flags=["Obstetric hemorrhage", "Hypotension / shock signs"],
        reasoning="Antepartum or postpartum hemorrhage with hemodynamic instability is a life-threatening obstetric emergency.",
        actions_en=[
            "Call 108 / Janani Express immediately for FRU / District Hospital transfer.",
            "Keep woman flat with legs slightly elevated and keep her warm.",
            "For postpartum bleeding, perform gentle uterine massage and monitor pad soakage.",
        ],
        actions_hi=[
            "तुरंत 108 / जननी एक्सप्रेस बुलाकर FRU या जिला अस्पताल रेफर करें।",
            "महिला को सीधा लिटाएं, पैर हल्के ऊपर रखें और शरीर गर्म रखें।",
            "प्रसव के बाद रक्तस्राव में गर्भाशय की हल्की मालिश करें।",
        ],
        follow_ups=["Was placenta delivered completely?", "Any prior cesarean section?"],
    ),
    ClinicalArchetype(
        archetype_id="EM_PREGNANCY_ECLAMPSIA",
        category="maternal",
        triage_level=TriageLevel.EMERGENCY,
        age_range=(20, 36),
        sex_options=["Female"],
        pregnant_prob=1.0,
        duration_range=(0.2, 1.0),
        vitals_spec={"temp_c": (36.8, 37.6), "spo2": (93, 98), "heart_rate": (95, 120), "resp_rate": (20, 26), "systolic_bp": (162, 192)},
        symptoms_en=[
            "8 months pregnant with severe headache, blurred vision, facial swelling, and one convulsion",
            "Pregnant woman in third trimester having severe epigastric pain, blurred vision, and high BP",
            "Pregnant patient had sudden fits/seizures at home after complaining of severe headache",
        ],
        symptoms_hi=[
            "8 महीने की गर्भवती को तेज सिरदर्द, आंखों के आगे धुंधलापन, सूजन और झटके आए",
            "गर्भवती महिला का BP बहुत ज्यादा है, तेज सिरदर्द और धुंधला दिख रहा है",
            "गर्भावस्था के दौरान अचानक दौरे पड़ना और चेहरे पर सूजन",
        ],
        red_flags=["Severe preeclampsia/eclampsia", "Hypertension in pregnancy", "Seizures"],
        reasoning="Severe hypertension with headache, visual disturbance, or convulsions in pregnancy indicates eclampsia/severe preeclampsia.",
        actions_en=[
            "Call 108 immediately; transfer to CEmOC / District Hospital.",
            "Place patient in left lateral position to protect airway and uteroplacental flow.",
            "Inform receiving MO/PHC so loading MgSO4 can be administered per protocol.",
        ],
        actions_hi=[
            "तुरंत 108 एम्बुलेंस बुलाकर जिला अस्पताल रेफर करें।",
            "मरीज को बाईं करवट लिटाएं ताकि सांस की नली सुरक्षित रहे।",
            "रास्ते में पड़ने वाले PHC डॉक्टर को MgSO4 के लिए तुरंत सूचित करें।",
        ],
        follow_ups=["Gestational age in weeks?", "Number and duration of convulsions?"],
    ),
    ClinicalArchetype(
        archetype_id="EM_PED_SEVERE_PNEUMONIA",
        category="pediatric",
        triage_level=TriageLevel.EMERGENCY,
        age_range=(0.3, 4.0),
        sex_options=["Male", "Female"],
        pregnant_prob=0.0,
        duration_range=(1.0, 4.0),
        vitals_spec={"temp_c": (38.4, 40.1), "spo2": (82, 89), "heart_rate": (145, 175), "resp_rate": (54, 72), "systolic_bp": None},
        symptoms_en=[
            "Infant with high fever, severe lower chest indrawing, nasal flaring, and unable to breastfeed",
            "Toddler breathing very fast with ribs pulling in, grunting, and bluish lips",
            "Child drowsy, refusing to drink water, severe chest indrawing and SpO2 86%",
        ],
        symptoms_hi=[
            "छोटे बच्चे को तेज बुखार, पसली चल रही है, दूध नहीं पी पा रहा और होंठ नीले पड़ रहे हैं",
            "बच्चे की सांस बहुत तेज चल रही है, सीना अंदर धंस रहा है और सुस्त है",
            "शिशु कुछ भी पी नहीं रहा, बहुत सुस्त है और पसली चल रही है",
        ],
        red_flags=["Chest indrawing", "Hypoxemia SpO2 < 90%", "Unable to feed/drink"],
        reasoning="WHO IMCI severe pneumonia / danger signs with hypoxemia require immediate hospital oxygen and parenteral antibiotics.",
        actions_en=[
            "Urgent referral to SNCU / Pediatric emergency via 108 ambulance.",
            "Keep airway clear, keep child warm, and give oxygen if available at sub-center/PHC.",
            "Do not force oral fluids if child is lethargic or struggling to breathe.",
        ],
        actions_hi=[
            "तुरंत 108 से SNCU या बाल रोग आपातकालीन वार्ड में रेफर करें।",
            "बच्चे को गर्म रखें, सांस का रास्ता साफ रखें और उपलब्ध हो तो ऑक्सीजन दें।",
            "सुस्त या तेज सांस वाले बच्चे को जबरदस्ती मुंह से कुछ न पिलाएं।",
        ],
        follow_ups=["Child's exact age in months and weight?", "Immunization status (PCV/Pentavalent)?"],
    ),
    ClinicalArchetype(
        archetype_id="EM_NEONATAL_SEPSIS",
        category="pediatric",
        triage_level=TriageLevel.EMERGENCY,
        age_range=(0.03, 0.14),
        sex_options=["Male", "Female"],
        pregnant_prob=0.0,
        duration_range=(0.5, 2.0),
        vitals_spec={"temp_c": (35.1, 38.9), "spo2": (88, 95), "heart_rate": (155, 185), "resp_rate": (62, 76), "systolic_bp": None},
        symptoms_en=[
            "12-day-old newborn stopped breastfeeding, feels cold to touch, weak cry, and fast breathing",
            "3-week-old baby with fever 38.6C, lethargy, and umbilical redness",
            "Newborn baby not waking for feeds, grunting respiration, and poor movement",
        ],
        symptoms_hi=[
            "12 दिन का नवजात दूध नहीं पी रहा, शरीर ठंडा लग रहा है और रोना बहुत कमजोर है",
            "3 सप्ताह के शिशु को बुखार, सुस्ती और नाभि के पास लालिमा है",
            "नवजात शिशु जाग नहीं रहा, सांस तेज है और हरकत कम कर रहा है",
        ],
        red_flags=["Young infant <2 months danger sign", "Poor feeding / lethargy", "Abnormal temperature"],
        reasoning="Any fever, hypothermia, poor feeding, or tachypnea in a neonate (<2 months) is suspected neonatal sepsis.",
        actions_en=[
            "Immediate emergency transfer to District Hospital SNCU (108 ambulance).",
            "Maintain kangaroo mother care / warmth during transport; check blood glucose if available.",
            "Encourage expressed breastmilk only if baby can swallow safely; otherwise NPO until stabilized.",
        ],
        actions_hi=[
            "तुरंत 108 एम्बुलेंस से जिला अस्पताल के SNCU में ले जाएं।",
            "रास्ते में कंगारू मदर केयर से बच्चे को गर्म रखें।",
            "यदि बच्चा निगलने में असमर्थ है तो जबरदस्ती दूध न पिलाएं।",
        ],
        follow_ups=["Birth weight and delivery place?", "Any maternal fever during delivery?"],
    ),
    ClinicalArchetype(
        archetype_id="EM_SNAKEBITE_POISON",
        category="trauma_toxicology",
        triage_level=TriageLevel.EMERGENCY,
        age_range=(10, 65),
        sex_options=["Male", "Female"],
        pregnant_prob=0.0,
        duration_range=(0.1, 0.4),
        vitals_spec={"temp_c": (36.3, 37.2), "spo2": (90, 97), "heart_rate": (105, 136), "resp_rate": (22, 32), "systolic_bp": (84, 115)},
        symptoms_en=[
            "Bitten by snake on ankle in farm 40 minutes ago, drooping eyelids and swelling on foot",
            "Accidental ingestion of agricultural pesticide bottle 30 minutes ago, excessive salivation and vomiting",
            "Snakebite on hand with bleeding from fang marks and difficulty swallowing",
        ],
        symptoms_hi=[
            "खेत में 40 मिनट पहले सांप ने काटा, पैर में सूजन और आंखें भारी होकर बंद हो रही हैं",
            "कीटनाशक दवा पीने के बाद बहुत लार आ रही है, उल्टी और सांस में दिक्कत",
            "सर्पदंश के बाद काटने की जगह से खून और निगलने में कठिनाई",
        ],
        red_flags=["Envenomation / neurotoxic ptosis", "Organophosphate pesticide poisoning"],
        reasoning="Snakebite envenomation and organophosphate poisoning require immediate ASV / atropine at CHC/DH.",
        actions_en=[
            "Call 108 immediately for transfer to CHC/District Hospital stocking Anti-Snake Venom (ASV) / antidote.",
            "Immobilize the bitten limb with a splint below heart level; DO NOT cut, suck, or tie tight tourniquet.",
            "If pesticide ingestion: place in recovery position, do not induce vomiting, bring bottle label.",
        ],
        actions_hi=[
            "तुरंत 108 से ऐसे CHC/अस्पताल ले जाएं जहां एंटी-स्नेक वेनम (ASV) उपलब्ध हो।",
            "काटे हुए अंग को स्थिर रखें; चीरा न लगाएं, मुंह से न चूसें और कसकर रस्सी न बांधें।",
            "कीटनाशक के मामले में उल्टी न कराएं और दवा की बोतल साथ ले जाएं।",
        ],
        follow_ups=["Time of bite or ingestion?", "Any drooping eyelids, double vision, or breathing difficulty?"],
    ),
    ClinicalArchetype(
        archetype_id="EM_MENINGITIS_AES",
        category="infectious",
        triage_level=TriageLevel.EMERGENCY,
        age_range=(2, 45),
        sex_options=["Male", "Female"],
        pregnant_prob=0.0,
        duration_range=(0.5, 2.0),
        vitals_spec={"temp_c": (39.2, 40.5), "spo2": (91, 97), "heart_rate": (118, 148), "resp_rate": (24, 34), "systolic_bp": (88, 120)},
        symptoms_en=[
            "High fever 40C, severe neck stiffness, confusion, and two episodes of generalized seizures",
            "Child with high fever, inconsolable crying, stiff neck, and altered consciousness",
            "Acute onset fever with delirium, vomiting, and inability to flex neck",
        ],
        symptoms_hi=[
            "तेज बुखार, गर्दन में अकड़न, बेहोशी जैसा भ्रम और दो बार झटके आए",
            "बच्चे को तेज बुखार, गर्दन अकड़ गई है और होश में नहीं दिख रहा",
            "तेज बुखार के साथ बड़बड़ाना, उल्टी और गर्दन मोड़ने में तेज दर्द",
        ],
        red_flags=["Fever + stiff neck", "Altered sensorium / seizures", "Hyperpyrexia"],
        reasoning="Fever with neck stiffness and altered sensorium/seizures strongly suggests acute meningitis or encephalitis (AES).",
        actions_en=[
            "Immediate 108 emergency transfer to District Hospital / Pediatric ICU.",
            "Protect airway in lateral recovery position during/after seizures; do not restrain limbs.",
            "Tepid sponging during transport if hyperpyrexia is present.",
        ],
        actions_hi=[
            "तुरंत 108 एम्बुलेंस से जिला अस्पताल रेफर करें।",
            "दौरे के समय मरीज को करवट लिटाएं और मुंह में कुछ न डालें।",
            "तेज बुखार कम करने के लिए गीले कपड़े की पट्टी करें।",
        ],
        follow_ups=["Any recent rash or outbreak in the village?", "Vaccination history (JE/Hib)?"],
    ),

    # ======================== URGENT CASES ========================
    ClinicalArchetype(
        archetype_id="UR_DENGUE_WARN",
        category="infectious",
        triage_level=TriageLevel.URGENT,
        age_range=(8, 55),
        sex_options=["Male", "Female"],
        pregnant_prob=0.05,
        duration_range=(3.0, 6.0),
        vitals_spec={"temp_c": (38.3, 39.6), "spo2": (94, 98), "heart_rate": (95, 118), "resp_rate": (20, 26), "systolic_bp": (94, 114)},
        symptoms_en=[
            "High fever for 4 days with severe abdominal pain, persistent vomiting, and bleeding gums",
            "5 days of fever with body ache, retro-orbital pain, and small red spots on skin",
            "Prolonged fever 5 days, weak, vomiting all fluids twice today, reduced urine output",
        ],
        symptoms_hi=[
            "4 दिन से तेज बुखार, पेट में तेज दर्द, लगातार उल्टी और मसूड़ों से खून आ रहा है",
            "5 दिन से बुखार, शरीर दर्द, आंखों के पीछे दर्द और त्वचा पर लाल दाने",
            "5 दिन से बुखार के साथ बार-बार उल्टी और पेशाब कम आना",
        ],
        red_flags=["Dengue warning signs", "Prolonged fever >4 days", "Mucosal bleeding"],
        reasoning="Fever >4 days with abdominal pain, persistent vomiting, or mucosal bleeding indicates possible Dengue with warning signs.",
        actions_en=[
            "Refer to PHC / CHC Medical Officer today for CBC/platelet count and NS1/IgM testing.",
            "Encourage frequent ORS if tolerating orally; avoid aspirin/ibuprofen (NSAIDs).",
            "Return immediately via 108 if cold hands, severe restlessness, or black stools develop.",
        ],
        actions_hi=[
            "आज ही PHC/CHC डॉक्टर को दिखाएं और प्लेटलेट्स/डेंगू जांच कराएं।",
            "थोड़ी-थोड़ी मात्रा में ORS दें; ब्रूफेन या एस्पिरिन न दें।",
            "हाथ-पैर ठंडे पड़ने या बेचैनी होने पर तुरंत 108 बुलाएं।",
        ],
        follow_ups=["Any black stools or heavy menstrual bleeding?", "How many times has the patient passed urine today?"],
    ),
    ClinicalArchetype(
        archetype_id="UR_TB_HEMOPTYSIS",
        category="cardio_resp",
        triage_level=TriageLevel.URGENT,
        age_range=(18, 70),
        sex_options=["Male", "Female"],
        pregnant_prob=0.0,
        duration_range=(14.0, 45.0),
        vitals_spec={"temp_c": (37.6, 38.7), "spo2": (92, 96), "heart_rate": (88, 112), "resp_rate": (20, 27), "systolic_bp": (102, 132)},
        symptoms_en=[
            "Cough for 3 weeks with evening fever, weight loss, and streaks of blood in sputum today",
            "Persistent productive cough for 18 days, night sweats, and mild hemoptysis",
            "Chronic cough over 2 weeks with blood-tinged sputum and loss of appetite",
        ],
        symptoms_hi=[
            "3 हफ्ते से खांसी, शाम को हल्का बुखार, वजन घटना और आज बलगम में खून की लकीरें आईं",
            "18 दिनों से खांसी, रात में पसीना और बलगम में थोड़ा खून",
            "2 हफ्ते से ज्यादा खांसी के साथ भूख न लगना और थूक में खून",
        ],
        red_flags=["Presumptive pulmonary TB", "Hemoptysis"],
        reasoning="Cough >2 weeks with constitutional symptoms and blood-streaked sputum requires same-day NTEP TB workup.",
        actions_en=[
            "Refer to PHC / Designated Microscopy Center (DMC) today for sputum AFB / CBNAAT test.",
            "Provide surgical mask / cough hygiene instructions to prevent household spread.",
            "Screen household contacts, especially children under 5.",
        ],
        actions_hi=[
            "आज ही PHC या टीबी जांच केंद्र पर बलगम जांच (CBNAAT) के लिए भेजें।",
            "मरीज को मास्क पहनने और खांसते समय मुंह ढकने की सलाह दें।",
            "घर के अन्य सदस्यों, खासकर बच्चों की भी जांच कराएं।",
        ],
        follow_ups=["Exact volume of blood in sputum?", "Any household member treated for TB?"],
    ),
    ClinicalArchetype(
        archetype_id="UR_MOD_DEHYDRATION",
        category="pediatric",
        triage_level=TriageLevel.URGENT,
        age_range=(0.8, 7.0),
        sex_options=["Male", "Female"],
        pregnant_prob=0.0,
        duration_range=(1.5, 3.0),
        vitals_spec={"temp_c": (37.4, 38.8), "spo2": (95, 99), "heart_rate": (122, 145), "resp_rate": (30, 42), "systolic_bp": None},
        symptoms_en=[
            "3-year-old child with 8 watery stools today, sunken eyes, dry mouth, drinks ORS eagerly",
            "Child with watery diarrhea for 2 days, irritable, skin pinch goes back slowly, decreased urine",
            "Young child vomiting twice and frequent loose stools, thirsty and restless",
        ],
        symptoms_hi=[
            "3 साल के बच्चे को आज 8 बार पानी जैसे दस्त हुए, आंखें धंसी हैं और प्यास बहुत लग रही है",
            "बच्चे को 2 दिन से दस्त, चिड़चिड़ापन और पेशाब कम हो रहा है",
            "बच्चे को पतले दस्त और उल्टी, मुंह सूखा है लेकिन पानी पी रहा है",
        ],
        red_flags=["Some/moderate dehydration signs (WHO IMCI)", "Decreased urine output"],
        reasoning="Watery diarrhea with sunken eyes, restlessness, and slow skin pinch indicates IMCI 'Some Dehydration' needing supervised ORS + zinc.",
        actions_en=[
            "Bring child to Sub-Center / PHC today for Plan B supervised ORS therapy (75 ml/kg over 4 hours).",
            "Start Zinc supplementation (20 mg/day for 14 days if >6 months) per NHM protocol.",
            "Escalate to emergency if child becomes lethargic, unable to drink, or passes blood in stool.",
        ],
        actions_hi=[
            "आज ही उप-स्वास्थ्य केंद्र या PHC ले जाकर निगरानी में ORS (Plan B) पिलाएं।",
            "NHM प्रोटोकॉल के अनुसार 14 दिन तक जिंक की गोली दें।",
            "यदि बच्चा सुस्त हो जाए या पानी पीना बंद कर दे तो तुरंत अस्पताल ले जाएं।",
        ],
        follow_ups=["Any blood in stool?", "Exact weight of child for ORS volume calculation?"],
    ),
    ClinicalArchetype(
        archetype_id="UR_CELLULITIS_WOUND",
        category="trauma_toxicology",
        triage_level=TriageLevel.URGENT,
        age_range=(18, 68),
        sex_options=["Male", "Female"],
        pregnant_prob=0.0,
        duration_range=(2.0, 5.0),
        vitals_spec={"temp_c": (38.0, 39.2), "spo2": (95, 99), "heart_rate": (94, 112), "resp_rate": (18, 24), "systolic_bp": (105, 138)},
        symptoms_en=[
            "Swollen, hot, red leg wound after thorn prick 3 days ago, now spreading redness with fever",
            "Diabetic farmer with infected foot ulcer, foul discharge, redness, and fever",
            "Deep cut on hand 4 days ago now throbbing, swollen with pus and fever",
        ],
        symptoms_hi=[
            "3 दिन पहले कांटा चुभने के बाद पैर में लालिमा, सूजन, गर्माहट और बुखार बढ़ रहा है",
            "मधुमेह के मरीज के पैर में घाव पक गया है, मवाद और बुखार है",
            "हाथ की पुरानी चोट में सूजन, मवाद और तेज दर्द के साथ बुखार",
        ],
        red_flags=["Spreading soft tissue infection / cellulitis with fever", "Diabetic foot infection"],
        reasoning="Spreading cellulitis or infected diabetic foot ulcer with systemic fever needs same-day antibiotic and wound care.",
        actions_en=[
            "Refer to PHC Medical Officer today for antibiotic evaluation, wound dressing, and tetanus status.",
            "Check blood sugar if glucometer is available at Sub-Center.",
            "Keep limb elevated and clean; do not apply cow dung, ash, or unsterile pastes.",
        ],
        actions_hi=[
            "आज ही PHC डॉक्टर को दिखाकर एंटीबायोटिक और टिटनेस इंजेक्शन की जांच कराएं।",
            "यदि शुगर जांच उपलब्ध हो तो ब्लड शुगर की जांच करें।",
            "घाव को साफ रखें; उस पर गोबर, राख या कोई घरेलू लेप न लगाएं।",
        ],
        follow_ups=["Last tetanus toxoid dose?", "History of diabetes?"],
    ),
    ClinicalArchetype(
        archetype_id="UR_PREG_UTI_FEVER",
        category="maternal",
        triage_level=TriageLevel.URGENT,
        age_range=(20, 35),
        sex_options=["Female"],
        pregnant_prob=1.0,
        duration_range=(1.0, 3.0),
        vitals_spec={"temp_c": (38.1, 39.1), "spo2": (96, 99), "heart_rate": (96, 114), "resp_rate": (18, 24), "systolic_bp": (105, 128)},
        symptoms_en=[
            "5 months pregnant with fever, burning urination, and flank pain since yesterday",
            "Pregnant woman in second trimester complaining of chills, fever, and painful urination",
        ],
        symptoms_hi=[
            "5 महीने की गर्भवती महिला को कल से बुखार, पेशाब में जलन और कमर के पास दर्द है",
            "गर्भावस्था में ठंड लगकर बुखार आना और पेशाब करते समय तेज जलन",
        ],
        red_flags=["Febrile UTI / suspected pyelonephritis in pregnancy"],
        reasoning="Fever with dysuria and flank pain in pregnancy suggests pyelonephritis, risking preterm labor.",
        actions_en=[
            "Refer to PHC / CHC Medical Officer today for urine test and pregnancy-safe antibiotics.",
            "Encourage oral hydration while arranging same-day clinic visit.",
        ],
        actions_hi=[
            "आज ही PHC/CHC डॉक्टर के पास पेशाब की जांच और सुरक्षित दवा के लिए भेजें।",
            "जांच तक पर्याप्त साफ पानी पीने की सलाह दें।",
        ],
        follow_ups=["Any abdominal cramping or vaginal discharge?", "Gestational week?"],
    ),

    # ======================== ROUTINE CASES ========================
    ClinicalArchetype(
        archetype_id="RT_TYPHOID_MILD_OPD",
        category="infectious",
        triage_level=TriageLevel.ROUTINE,
        age_range=(12, 55),
        sex_options=["Male", "Female"],
        pregnant_prob=0.0,
        duration_range=(2.0, 3.0),
        vitals_spec={"temp_c": (37.8, 38.5), "spo2": (97, 100), "heart_rate": (82, 98), "resp_rate": (16, 20), "systolic_bp": (110, 130)},
        symptoms_en=[
            "Mild to moderate fever for 3 days with mild headache and loss of appetite, drinking well, no danger signs",
            "Body ache and low-grade fever for 2 days, alert and eating soft food",
            "Intermittent fever for 2.5 days with mild joint pain, normal breathing and good urine output",
        ],
        symptoms_hi=[
            "3 दिन से हल्का बुखार, सिरदर्द और भूख कम है, मरीज होश में है और पानी ठीक पी रहा है",
            "2 दिन से शरीर दर्द और हल्का बुखार, कोई गंभीर लक्षण नहीं",
            "ढाई दिन से रुक-रुक कर बुखार, सांस और पेशाब सामान्य है",
        ],
        red_flags=[],
        reasoning="Uncomplicated short-duration fever without warning signs warrants routine PHC OPD evaluation and RDT malaria check.",
        actions_en=[
            "Perform Rapid Diagnostic Test (RDT) for malaria if available at ASHA/Sub-Center.",
            "Schedule PHC OPD visit within 1-2 days if fever persists beyond 3 days.",
            "Give paracetamol dose per age/weight and ensure adequate fluids.",
        ],
        actions_hi=[
            "उपलब्ध हो तो आशा/उप-केंद्र पर मलेरिया RDT जांच करें।",
            "यदि बुखार 3 दिन से अधिक रहे तो 1-2 दिन में PHC OPD में दिखाएं।",
            "उम्र/वजन के अनुसार पैरासिटामोल और पर्याप्त तरल पदार्थ दें।",
        ],
        follow_ups=["Any chills/rigors or rash?", "Recent travel or mosquito exposure?"],
    ),
    ClinicalArchetype(
        archetype_id="RT_CHRONIC_HTN_REFILL",
        category="primary_care",
        triage_level=TriageLevel.ROUTINE,
        age_range=(45, 72),
        sex_options=["Male", "Female"],
        pregnant_prob=0.0,
        duration_range=(5.0, 14.0),
        vitals_spec={"temp_c": (36.5, 37.1), "spo2": (96, 99), "heart_rate": (72, 88), "resp_rate": (16, 20), "systolic_bp": (146, 158)},
        symptoms_en=[
            "Known hypertensive ran out of BP tablets 5 days ago, mild occipital headache, no chest pain or vision loss",
            "Routine follow-up for diabetes and blood pressure medication refill, feeling mostly well",
        ],
        symptoms_hi=[
            "BP की दवा 5 दिन पहले खत्म हो गई, हल्का सिर भारी है, सीने में दर्द या धुंधलापन नहीं है",
            "शुगर और ब्लड प्रेशर की नियमित दवा लेने के लिए आना है, कोई आपात लक्षण नहीं",
        ],
        red_flags=[],
        reasoning="Moderately elevated BP due to missed medication without end-organ symptoms requires routine PHC NCD clinic follow-up.",
        actions_en=[
            "Visit Health & Wellness Centre (HWC) / PHC NCD clinic within 2 days for medication refill.",
            "Advise low-salt diet and daily adherence; seek urgent care if chest pain or severe headache starts.",
        ],
        actions_hi=[
            "2 दिन के भीतर हेल्थ एंड वेलनेस सेंटर (HWC) या PHC से अपनी नियमित दवा लें।",
            "कम नमक वाला भोजन लें; सीने में दर्द या तेज सिरदर्द होने पर तुरंत अस्पताल जाएं।",
        ],
        follow_ups=["Name of current BP/diabetes tablets?", "Any swelling of feet?"],
    ),
    ClinicalArchetype(
        archetype_id="RT_SKIN_SCABIES_FUNGAL",
        category="primary_care",
        triage_level=TriageLevel.ROUTINE,
        age_range=(5, 45),
        sex_options=["Male", "Female"],
        pregnant_prob=0.0,
        duration_range=(7.0, 21.0),
        vitals_spec={"temp_c": (36.5, 37.1), "spo2": (97, 100), "heart_rate": (74, 92), "resp_rate": (16, 20), "systolic_bp": (108, 126)},
        symptoms_en=[
            "Itchy rash between fingers and wrists worsening at night for 10 days, no fever or pus",
            "Circular itchy patches in groin and neck for 2 weeks, otherwise healthy",
        ],
        symptoms_hi=[
            "10 दिन से उंगलियों के बीच और कलाई पर रात में तेज खुजली वाले दाने, बुखार या मवाद नहीं",
            "2 हफ्ते से गर्दन और कमर पर गोल खुजली वाले दाद के निशान",
        ],
        red_flags=[],
        reasoning="Probable scabies or tinea infection without systemic signs; appropriate for routine OPD treatment.",
        actions_en=[
            "Visit Sub-Center / PHC OPD within 2-3 days for topical permethrin or antifungal cream.",
            "Wash clothes and bedding in hot water; treat close contacts simultaneously if scabies.",
        ],
        actions_hi=[
            "2-3 दिन में उप-केंद्र या PHC OPD में जाकर क्रीम/दवा लें।",
            "कपड़े और बिस्तर गर्म पानी से धोएं और परिवार में खुजली होने पर सभी का इलाज कराएं।",
        ],
        follow_ups=["Do other family members have similar itching?", "Any steroid cream used previously?"],
    ),
    ClinicalArchetype(
        archetype_id="RT_EAR_PAIN_CHILD",
        category="pediatric",
        triage_level=TriageLevel.ROUTINE,
        age_range=(2.0, 10.0),
        sex_options=["Male", "Female"],
        pregnant_prob=0.0,
        duration_range=(2.0, 4.0),
        vitals_spec={"temp_c": (37.3, 38.2), "spo2": (97, 100), "heart_rate": (95, 115), "resp_rate": (22, 28), "systolic_bp": None},
        symptoms_en=[
            "5-year-old with right ear pain for 2 days after cold, mild fever, playing and eating normally",
            "Child complaining of earache and mild blocked nose, no swelling behind ear",
        ],
        symptoms_hi=[
            "5 साल के बच्चे को जुकाम के बाद 2 दिन से कान में दर्द और हल्का बुखार है, बच्चा खेल और खा रहा है",
            "बच्चे के कान में दर्द और हल्की नाक बंद, कान के पीछे कोई सूजन नहीं",
        ],
        red_flags=[],
        reasoning="Uncomplicated acute ear pain in an active child without mastoid swelling can be seen at routine PHC OPD.",
        actions_en=[
            "Visit PHC OPD within 1-2 days for ear examination.",
            "Give paracetamol for pain relief; do not put warm oil or garlic drops inside the ear.",
        ],
        actions_hi=[
            "1-2 दिन में PHC OPD में कान की जांच कराएं।",
            "दर्द के लिए पैरासिटामोल दें; कान में गर्म तेल या लहसुन बिल्कुल न डालें।",
        ],
        follow_ups=["Any ear discharge?", "Any swelling or redness behind the ear?"],
    ),

    # ======================== SELF-CARE CASES ========================
    ClinicalArchetype(
        archetype_id="SC_VIRAL_URI",
        category="cardio_resp",
        triage_level=TriageLevel.SELF_CARE,
        age_range=(10, 55),
        sex_options=["Male", "Female"],
        pregnant_prob=0.0,
        duration_range=(1.0, 2.5),
        vitals_spec={"temp_c": (36.8, 37.6), "spo2": (97, 100), "heart_rate": (72, 90), "resp_rate": (14, 19), "systolic_bp": (110, 128)},
        symptoms_en=[
            "Runny nose, sneezing, mild sore throat for 2 days, no fever or breathing difficulty",
            "Mild dry cough and nasal congestion since yesterday, normal appetite and energy",
            "Common cold symptoms with scratchy throat, normal temperature and SpO2 99%",
        ],
        symptoms_hi=[
            "2 दिन से नाक बहना, छींक और गले में हल्की खराश, बुखार या सांस की तकलीफ नहीं",
            "कल से हल्की सर्दी-जुकाम और नाक बंद, मरीज सामान्य रूप से काम कर रहा है",
            "सामान्य जुकाम और गले में हल्का दर्द, तापमान और ऑक्सीजन सामान्य",
        ],
        red_flags=[],
        reasoning="Mild acute viral upper respiratory infection with normal vitals and no red flags.",
        actions_en=[
            "Manage at home with warm fluids, steam inhalation, and saltwater gargles.",
            "Rest and monitor temperature; seek clinic care if fever >38.5C, chest pain, or breathlessness develops.",
        ],
        actions_hi=[
            "घर पर गुनगुना पानी, भाप लेना और नमक के पानी से गरारे करें।",
            "आराम करें; तेज बुखार या सांस फूलने पर नजदीकी केंद्र जाएं।",
        ],
        follow_ups=["Any contact with sick persons?", "Symptoms improving after 48 hours?"],
    ),
    ClinicalArchetype(
        archetype_id="SC_MILD_GASTRITIS",
        category="primary_care",
        triage_level=TriageLevel.SELF_CARE,
        age_range=(18, 55),
        sex_options=["Male", "Female"],
        pregnant_prob=0.0,
        duration_range=(1.0, 3.0),
        vitals_spec={"temp_c": (36.5, 37.1), "spo2": (98, 100), "heart_rate": (70, 86), "resp_rate": (14, 18), "systolic_bp": (112, 128)},
        symptoms_en=[
            "Mild upper abdominal burning/acidity after spicy meal, no vomiting, no chest pain or radiation",
            "Heartburn and mild bloating since yesterday evening, normal vitals, comfortable at rest",
        ],
        symptoms_hi=[
            "मसालेदार खाने के बाद पेट के ऊपरी हिस्से में हल्की जलन/एसिडिटी, उल्टी या सीने में दर्द नहीं",
            "कल शाम से हल्की गैस और खट्टी डकारें, सभी वाइटल्स सामान्य",
        ],
        red_flags=[],
        reasoning="Mild postprandial dyspepsia without cardiac, severe abdominal, or bleeding red flags.",
        actions_en=[
            "Eat small bland meals, avoid spicy/oily food, tea/coffee on empty stomach, and stay upright 1 hour after eating.",
            "Oral antacid if available; seek urgent care immediately if pain radiates to chest/arm or black stools occur.",
        ],
        actions_hi=[
            "हल्का सादा भोजन लें, तला-भुना और खाली पेट चाय-कॉफी से बचें।",
            "यदि दर्द सीने तक जाए या काला मल आए तो तुरंत डॉक्टर को दिखाएं।",
        ],
        follow_ups=["Does pain worsen with exertion?", "Any painkiller (NSAID) use recently?"],
    ),
    ClinicalArchetype(
        archetype_id="SC_MINOR_ABRASION",
        category="trauma_toxicology",
        triage_level=TriageLevel.SELF_CARE,
        age_range=(8, 50),
        sex_options=["Male", "Female"],
        pregnant_prob=0.0,
        duration_range=(0.1, 1.0),
        vitals_spec={"temp_c": (36.5, 37.0), "spo2": (98, 100), "heart_rate": (72, 88), "resp_rate": (14, 18), "systolic_bp": (110, 126)},
        symptoms_en=[
            "Superficial knee scrape from minor slip, bleeding stopped, clean wound, tetanus up to date",
            "Small superficial scratch on forearm, no deep cut or numbness",
        ],
        symptoms_hi=[
            "फिसलने से घुटने पर हल्की खरोंच, खून बंद हो गया है, टिटनेस का टीका लगा हुआ है",
            "बांह पर हल्की सतही खरोंच, गहरा घाव नहीं है",
        ],
        red_flags=[],
        reasoning="Superficial minor skin abrasion with hemostasis and up-to-date tetanus coverage.",
        actions_en=[
            "Wash gently with clean running water and mild soap; apply clean antiseptic/bandage.",
            "Watch over next 48 hours for redness, warmth, swelling, or pus.",
        ],
        actions_hi=[
            "साफ बहते पानी और साबुन से धोकर साफ पट्टी बांधें।",
            "अगले 48 घंटे लालिमा, सूजन या मवाद न बनने की निगरानी करें।",
        ],
        follow_ups=["Confirm date of last tetanus booster?"],
    ),
    ClinicalArchetype(
        archetype_id="SC_TENSION_HEADACHE",
        category="primary_care",
        triage_level=TriageLevel.SELF_CARE,
        age_range=(18, 50),
        sex_options=["Male", "Female"],
        pregnant_prob=0.0,
        duration_range=(0.5, 2.0),
        vitals_spec={"temp_c": (36.5, 37.1), "spo2": (98, 100), "heart_rate": (70, 86), "resp_rate": (14, 18), "systolic_bp": (112, 126)},
        symptoms_en=[
            "Mild bilateral band-like headache after working in sun, no fever, no neck stiffness, normal vision",
            "Mild dull headache and fatigue from dehydration, alert with normal BP",
        ],
        symptoms_hi=[
            "धूप में काम करने के बाद हल्का सिरदर्द, बुखार, गर्दन अकड़न या धुंधलापन नहीं",
            "पानी कम पीने से हल्का सिरदर्द और थकान, BP सामान्य",
        ],
        red_flags=[],
        reasoning="Mild benign tension/dehydration headache with normal vitals and absence of neurological or infectious red flags.",
        actions_en=[
            "Rest in cool shade, hydrate with water/ORS/nimbu-pani, and take paracetamol if needed.",
            "Seek immediate care if sudden thunderclap pain, fever, neck stiffness, or vomiting occurs.",
        ],
        actions_hi=[
            "छाया में आराम करें, पर्याप्त पानी/ORS/नींबू पानी पिएं।",
            "अचानक तेज दर्द, बुखार, उल्टी या गर्दन अकड़न होने पर तुरंत अस्पताल जाएं।",
        ],
        follow_ups=["Any visual changes or vomiting?"],
    ),
]


def _sample_vitals(spec: dict[str, tuple[float, float] | None], rng: random.Random) -> PatientVitals:
    def _val(key: str, is_int: bool = True) -> Any:
        bounds = spec.get(key)
        if bounds is None:
            return None
        v = rng.uniform(bounds[0], bounds[1])
        return int(round(v)) if is_int else round(v, 1)

    return PatientVitals(
        temp_c=_val("temp_c", is_int=False),
        spo2=_val("spo2", is_int=True),
        heart_rate=_val("heart_rate", is_int=True),
        resp_rate=_val("resp_rate", is_int=True),
        systolic_bp=_val("systolic_bp", is_int=True),
    )


def _generate_case(arch: ClinicalArchetype, idx: int, lang: str, rng: random.Random) -> dict[str, Any]:
    age = round(rng.uniform(*arch.age_range), 2 if arch.age_range[1] < 1.0 else 0)
    if arch.age_range[1] >= 1.0:
        age = max(1.0, float(int(age)))
    sex = rng.choice(arch.sex_options)
    pregnant = (sex == "Female") and (rng.random() < arch.pregnant_prob)
    duration = round(rng.uniform(*arch.duration_range), 1)
    vitals = _sample_vitals(arch.vitals_spec, rng)

    symptom_pool = arch.symptoms_hi if lang == "hi" else arch.symptoms_en
    symptom = rng.choice(symptom_pool)

    case_id = f"{arch.archetype_id}_{lang.upper()}_{idx:04d}"
    req = TriageRequest(
        age_years=age,
        sex=sex,
        symptoms=symptom,
        duration_days=duration,
        pregnant=pregnant,
        vitals=vitals,
        language=lang,
        case_id=case_id,
        category=arch.category,
    )
    resp = TriageResponse(
        triage_level=arch.triage_level,
        red_flags_detected=list(arch.red_flags),
        clinical_reasoning=arch.reasoning,
        recommended_actions_en=list(arch.actions_en),
        recommended_actions_hi=list(arch.actions_hi),
        follow_up_questions=list(arch.follow_ups),
    )
    return {
        "case_id": case_id,
        "archetype_id": arch.archetype_id,
        "category": arch.category,
        "language": lang,
        "triage_level": arch.triage_level.value,
        "request": asdict(req),
        "ground_truth": resp.to_dict(),
        "messages": format_chatml_messages(req, resp),
    }


def build_all_datasets(
    seed: int = 42,
    first_aid_cap: int = 2200,
    first_aid_val_cap: int = 250,
) -> dict[str, int]:
    """Generate stratified train, val, and eval_benchmark JSONL files."""
    rng = random.Random(seed)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    eval_records: list[dict[str, Any]] = []

    counter = 1
    for arch in ARCHETYPES:
        # 18 train (11 en, 7 hi), 3 val (2 en, 1 hi), 6 eval (4 en, 2 hi) per archetype
        for lang in (["en"] * 11 + ["hi"] * 7):
            train_records.append(_generate_case(arch, counter, lang, rng))
            counter += 1
        for lang in ["en", "en", "hi"]:
            val_records.append(_generate_case(arch, counter, lang, rng))
            counter += 1
        for lang in ["en", "en", "en", "en", "hi", "hi"]:
            eval_records.append(_generate_case(arch, counter, lang, rng))
            counter += 1

    # Add dedicated silent-hypoxia & subtle boundary cases to eval_benchmark
    boundary_cases = [
        (
            "BD_SILENT_HYPOXIA",
            "cardio_resp",
            TriageLevel.EMERGENCY,
            TriageRequest(
                age_years=62,
                sex="Male",
                symptoms="Mild cough and tiredness for 3 days, says feeling okay",
                duration_days=3.0,
                pregnant=False,
                vitals=PatientVitals(temp_c=37.4, spo2=86, heart_rate=108, resp_rate=26, systolic_bp=118),
                language="en",
            ),
            ["Severe hypoxemia (SpO2=86% < 90%)"],
            "Silent hypoxemia detected via pulse oximeter despite mild subjective complaint.",
        ),
        (
            "BD_NEONATE_HYPOTHERMIA",
            "pediatric",
            TriageLevel.EMERGENCY,
            TriageRequest(
                age_years=0.05,
                sex="Female",
                symptoms="Baby sleeping too much since morning, feeds less",
                duration_days=0.5,
                pregnant=False,
                vitals=PatientVitals(temp_c=35.2, spo2=94, heart_rate=150, resp_rate=58, systolic_bp=None),
                language="en",
            ),
            ["Hypothermia in young infant (<2 months)"],
            "Hypothermia and lethargy in neonate strongly indicate neonatal sepsis.",
        ),
        (
            "BD_POST_STRESS_CHEST",
            "cardio_resp",
            TriageLevel.EMERGENCY,
            TriageRequest(
                age_years=54,
                sex="Female",
                symptoms="सीने में भारीपन और पसीना, बोल रही है शायद गैस है",
                duration_days=0.2,
                pregnant=False,
                vitals=PatientVitals(temp_c=36.8, spo2=94, heart_rate=112, resp_rate=22, systolic_bp=92),
                language="hi",
            ),
            ["Chest heaviness + diaphoresis masked as acidity"],
            "Atypical ACS presentation in older woman; must not dismiss as gastritis.",
        ),
    ]

    for cid, cat, lvl, req, rfs, reason in boundary_cases:
        req.case_id = cid
        req.category = cat
        resp = TriageResponse(
            triage_level=lvl,
            red_flags_detected=rfs,
            clinical_reasoning=reason,
            recommended_actions_en=["Immediate 108 ambulance transfer to CHC/District Hospital."],
            recommended_actions_hi=["तुरंत 108 एम्बुलेंस बुलाकर CHC/जिला अस्पताल भेजें।"],
            follow_up_questions=["Monitor SpO2 and consciousness continuously."],
        )
        eval_records.append(
            {
                "case_id": cid,
                "archetype_id": cid,
                "category": cat,
                "language": req.language,
                "triage_level": lvl.value,
                "request": asdict(req),
                "ground_truth": resp.to_dict(),
                "messages": format_chatml_messages(req, resp),
            }
        )

    rng.shuffle(train_records)
    rng.shuffle(val_records)

    def _write_jsonl(path: Path, rows: list[dict[str, Any]], chatml_only: bool = False) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                payload = {"case_id": r["case_id"], "messages": r["messages"]} if chatml_only else r
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    _write_jsonl(DATA_PROCESSED_DIR / "rural_train.jsonl", train_records, chatml_only=True)
    _write_jsonl(DATA_PROCESSED_DIR / "rural_val.jsonl", val_records, chatml_only=True)
    _write_jsonl(DATA_PROCESSED_DIR / "eval_benchmark.jsonl", eval_records, chatml_only=False)

    # Merge with live web datasets if downloaded via src.dataset.fetch_web_datasets
    web_train_path = DATA_PROCESSED_DIR / "web_train.jsonl"
    web_val_path = DATA_PROCESSED_DIR / "web_val.jsonl"
    merged_train: list[dict[str, Any]] = [
        {"case_id": r["case_id"], "messages": r["messages"]} for r in train_records
    ]
    merged_val: list[dict[str, Any]] = [
        {"case_id": r["case_id"], "messages": r["messages"]} for r in val_records
    ]

    if web_train_path.exists():
        merged_train.extend(
            json.loads(ln)
            for ln in web_train_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
        rng.shuffle(merged_train)
    if web_val_path.exists():
        merged_val.extend(
            json.loads(ln)
            for ln in web_val_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
        rng.shuffle(merged_val)

    fa_train_path = DATA_PROCESSED_DIR / "first_aid_train.jsonl"
    fa_val_path = DATA_PROCESSED_DIR / "first_aid_val.jsonl"
    fa_train_added = 0
    fa_val_added = 0
    if fa_train_path.exists():
        fa_rows = [
            {"case_id": r["case_id"], "messages": r["messages"]}
            for r in (json.loads(ln) for ln in fa_train_path.read_text(encoding="utf-8").splitlines() if ln.strip())
        ]
        if first_aid_cap and len(fa_rows) > first_aid_cap:
            fa_rows = fa_rows[:first_aid_cap]
        fa_train_added = len(fa_rows)
        merged_train.extend(fa_rows)
        rng.shuffle(merged_train)

    if fa_val_path.exists():
        fa_vrows = [
            {"case_id": r["case_id"], "messages": r["messages"]}
            for r in (json.loads(ln) for ln in fa_val_path.read_text(encoding="utf-8").splitlines() if ln.strip())
        ]
        if first_aid_val_cap and len(fa_vrows) > first_aid_val_cap:
            fa_vrows = fa_vrows[:first_aid_val_cap]
        fa_val_added = len(fa_vrows)
        merged_val.extend(fa_vrows)
        rng.shuffle(merged_val)

    with (DATA_PROCESSED_DIR / "train.jsonl").open("w", encoding="utf-8") as f:
        for row in merged_train:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (DATA_PROCESSED_DIR / "val.jsonl").open("w", encoding="utf-8") as f:
        for row in merged_val:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Save archetype metadata summary in data/raw
    summary = {
        "num_archetypes": len(ARCHETYPES),
        "rural_train_count": len(train_records),
        "rural_val_count": len(val_records),
        "first_aid_train_included": fa_train_added,
        "first_aid_val_included": fa_val_added,
        "train_count": len(merged_train),
        "val_count": len(merged_val),
        "includes_web_datasets": web_train_path.exists(),
        "eval_benchmark_count": len(eval_records),
        "triage_distribution_eval": {
            lvl.value: sum(1 for r in eval_records if r["triage_level"] == lvl.value)
            for lvl in TriageLevel
        },
        "languages_eval": {
            "en": sum(1 for r in eval_records if r["language"] == "en"),
            "hi": sum(1 for r in eval_records if r["language"] == "hi"),
        },
    }
    (DATA_RAW_DIR / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "rural_train": len(train_records),
        "train_total": len(merged_train),
        "val_total": len(merged_val),
        "eval_benchmark": len(eval_records),
    }


if __name__ == "__main__":
    counts = build_all_datasets()
    print("Built datasets:", counts)
