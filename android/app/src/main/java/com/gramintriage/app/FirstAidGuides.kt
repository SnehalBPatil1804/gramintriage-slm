package com.gramintriage.app

data class FirstAidCard(
    val id: String,
    val titleEn: String,
    val titleHi: String,
    val stepsEn: List<String>,
    val stepsHi: List<String>,
    val doNotEn: List<String>,
    val doNotHi: List<String>
)

data class AutoFirstAidPlan(
    val vitalAlertsEn: List<String>,
    val vitalAlertsHi: List<String>,
    val cards: List<FirstAidCard>
)

object FirstAidGuides {
    private val CARDS = mapOf(
        "RF_CHEST_PAIN" to FirstAidCard(
            "FA_CARDIAC",
            "Heart Attack Stabilization (Before 108 Arrives)",
            "हृदय आघात — एम्बुलेंस आने तक प्राथमिक सहायता",
            listOf("Seat patient comfortably at 45-degree semi-upright rest.", "Loosen tight clothes around neck/chest; monitor pulse every 5 min."),
            listOf("मरीज को 45 डिग्री सहारे के साथ आराम से बैठाएं।", "तंग कपड़े ढीले करें और हर 5 मिनट में नाड़ी जांचें।"),
            listOf("Do NOT let patient walk or climb stairs."),
            listOf("मरीज को बिल्कुल पैदल न चलाएं।")
        ),
        "RF_STROKE_FAST" to FirstAidCard(
            "FA_STROKE",
            "Acute Stroke Pre-Hospital Care",
            "स्ट्रोक / लकवा — प्राथमिक देखभाल",
            listOf("Write down exact time symptoms began.", "Place patient on side (recovery position) with head elevated ~30°."),
            listOf("लक्षण शुरू होने का सटीक समय लिख लें।", "मरीज को करवट लिटाएं और सिर थोड़ा ऊपर रखें।"),
            listOf("Do NOT give water, food, or oral tablets."),
            listOf("मुंह से पानी, खाना या कोई गोली बिल्कुल न दें।")
        ),
        "RF_MATERNAL_HEMORRHAGE" to FirstAidCard(
            "FA_PPH",
            "Obstetric Hemorrhage Stabilization",
            "मातृ रक्तस्राव आपातकाल — देखभाल",
            listOf("Lay mother flat, elevate legs slightly, keep warm.", "If post-delivery: gentle uterine massage every 15 min; save pads to estimate loss."),
            listOf("महिला को सीधा लिटाएं, पैर हल्के ऊपर रखें और गर्म रखें।", "प्रसव के बाद रक्तस्राव में गर्भाशय की हल्की मालिश करें।"),
            listOf("Do NOT pack vagina with cloth."),
            listOf("अंदर कपड़ा या कोई वस्तु न डालें।")
        ),
        "RF_ENVENOMATION_POISON" to FirstAidCard(
            "FA_SNAKE",
            "Snakebite / Poisoning Stabilization",
            "सर्पदंश या जहर — सुरक्षित उपचार",
            listOf("Keep patient calm and still; immobilize bitten limb below heart with loose splint.", "For poisoning: keep on left side and bring bottle label to CHC."),
            listOf("मरीज को शांत व स्थिर रखें; काटे गए अंग को खपच्ची से स्थिर रखें।", "कीटनाशक में बाईं करवट लिटाएं और बोतल साथ ले जाएं।"),
            listOf("Do NOT cut wound, suck venom, or tie tight tourniquet."),
            listOf("चीरा न लगाएं, मुंह से न चूसें और कसकर रस्सी न बांधें।")
        ),
        "RF_UNCONSCIOUS_SEIZURE" to FirstAidCard(
            "FA_SEIZURE",
            "Seizure / Unconscious Airway Care",
            "दौरे या बेहोशी — श्वास नली सुरक्षा",
            listOf("Turn onto side (recovery position) and place soft cloth under head.", "Time seizure duration and monitor breathing."),
            listOf("मरीज को करवट लिटाएं और सिर के नीचे मुलायम कपड़ा रखें।", "दौरे का समय नोट करें और सांस जांचें।"),
            listOf("Do NOT put spoon, fingers, water, or onion in mouth."),
            listOf("मुंह में चम्मच, उंगली, पानी या प्याज न डालें।")
        ),
        "VT_SPO2_CRITICAL" to FirstAidCard(
            "FA_HYPOXIA",
            "Breathing Distress / Low Oxygen Care",
            "गंभीर सांस की तकलीफ / कम ऑक्सीजन",
            listOf("Keep patient upright/leaning forward; open windows for fresh air.", "Start portable oxygen if available at Sub-Center/PHC."),
            listOf("मरीज को सीधा या आगे झुकाकर बैठाएं; ताजी हवा दें।", "उपलब्ध हो तो ऑक्सीजन शुरू करें।"),
            listOf("Do NOT lay breathless patient flat on back."),
            listOf("सांस फूलने पर मरीज को सीधा पीठ के बल न लिटाएं।")
        ),
        "VT_HYPOTENSION_SHOCK" to FirstAidCard(
            "FA_SHOCK",
            "Low BP / Shock Stabilization",
            "कम रक्तचाप / शॉक — प्राथमिक देखभाल",
            listOf("Lay flat and elevate legs 15-30 cm (if no breathing distress).", "Cover with warm dry cloth and monitor pulse every 5 min."),
            listOf("मरीज को सीधा लिटाएं और पैर 15-30 सेमी ऊपर रखें।", "कंबल से गर्म रखें और हर 5 मिनट में नाड़ी जांचें।"),
            listOf("Do NOT make patient stand or walk."),
            listOf("मरीज को खड़ा न करें या पैदल न चलाएं।")
        ),
        "VT_NEONATAL_HYPOTHERMIA" to FirstAidCard(
            "FA_KMC",
            "Newborn / Low Temp Warming (KMC)",
            "नवजात / कम तापमान — कंगारू मदर केयर",
            listOf("Hold baby skin-to-skin on mother's chest (KMC), cover with warm dry cloth and cap.", "Keep out of cold air drafts during transport to SNCU."),
            listOf("शिशु को मां की छाती से चिपकाकर कंगारू मदर केयर दें और गर्म कपड़े से ढकें।", "ठंडी हवा से बचाकर तुरंत SNCU ले जाएं।"),
            listOf("Do NOT bathe a cold/sick newborn."),
            listOf("ठंडे या बीमार नवजात को बिल्कुल न नहलाएं।")
        ),
        "VT_HYPERPYREXIA" to FirstAidCard(
            "FA_FEVER",
            "High Fever Cooling Protocol",
            "तेज बुखार — सुरक्षित तापमान नियंत्रण",
            listOf("Remove heavy blankets; apply lukewarm water sponging on forehead and armpits.", "Give Paracetamol per weight if patient is conscious and swallowing safely."),
            listOf("भारी कंबल हटाएं और गुनगुने पानी की पट्टी माथे व बगल में रखें।", "होश में होने पर वजन के अनुसार पैरासिटामोल दें।"),
            listOf("Do NOT use ice water or alcohol rubs."),
            listOf("बर्फ का पानी या स्पिरिट बिल्कुल न लगाएं।")
        ),
        "FA_BLEEDING" to FirstAidCard(
            "FA_BLEED",
            "Active Bleeding & Wound Care",
            "रक्तस्राव और घाव — प्राथमिक देखभाल",
            listOf("Apply firm continuous pressure with a clean cloth for 10+ minutes.", "Elevate injured limb above heart level if no fracture."),
            listOf("साफ कपड़े से घाव पर 10 मिनट तक लगातार सीधा दबाव रखें।", "हड्डी न टूटी हो तो चोट वाला अंग ऊपर रखें।"),
            listOf("Do NOT apply cow dung, ash, mud, or turmeric."),
            listOf("घाव पर गोबर, राख, मिट्टी या हल्दी न लगाएं।")
        ),
        "FA_BURN" to FirstAidCard(
            "FA_BURN",
            "Burn First Aid",
            "जलने पर तुरंत प्राथमिक उपचार",
            listOf("Cool burn under clean running water for 15-20 minutes.", "Cover loosely with clean cloth after removing rings/watches."),
            listOf("जले हुए हिस्से पर 15-20 मिनट तक साफ बहता ठंडा पानी डालें।", "अंगूठी/घड़ी उतारकर साफ कपड़े से हल्का ढकें।"),
            listOf("Do NOT apply ice, toothpaste, oil, or burst blisters."),
            listOf("बर्फ, टूथपेस्ट, तेल न लगाएं और फफोले न फोड़ें।")
        )
    )

    fun buildAutoPlan(req: TriageRequest, res: TriageResult): AutoFirstAidPlan {
        val out = mutableListOf<FirstAidCard>()
        val seen = mutableSetOf<String>()
        val alertsEn = mutableListOf<String>()
        val alertsHi = mutableListOf<String>()

        fun add(key: String) {
            CARDS[key]?.let { if (seen.add(it.id)) out.add(it) }
        }

        for (r in res.guardrailRules) {
            when (r) {
                "VT_SPO2_LOW", "VT_TACHYPNEA", "RF_SEVERE_RESPIRATORY" -> add("VT_SPO2_CRITICAL")
                "RF_PREGNANCY_PREECLAMPSIA" -> add("RF_MATERNAL_HEMORRHAGE")
                "VT_HYPOTENSION_SHOCK", "VT_SHOCK_INDEX" -> add("VT_HYPOTENSION_SHOCK")
                "VT_NEONATAL_TEMP", "VT_HYPOTHERMIA" -> add(if ((req.vitals.tempC ?: 37.0) <= 35.8) "VT_NEONATAL_HYPOTHERMIA" else "VT_HYPERPYREXIA")
                else -> add(r)
            }
        }

        val v = req.vitals
        v.spo2?.let {
            if (it <= 93) {
                add("VT_SPO2_CRITICAL")
                alertsEn.add("Low SpO2 ($it%): Keep upright and give O2 if available.")
                alertsHi.add("कम ऑक्सीजन (SpO2 $it%): सीधा बैठाएं और उपलब्ध हो तो ऑक्सीजन दें।")
            }
        }
        v.tempC?.let {
            if (it <= 35.5) {
                add("VT_NEONATAL_HYPOTHERMIA")
                alertsEn.add("Low Temp (${it}°C): Immediate skin-to-skin warmth / KMC.")
                alertsHi.add("शरीर ठंडा (${it}°C): तुरंत कंगारू मदर केयर से गर्माहट दें।")
            } else if (it >= 38.5) {
                add("VT_HYPERPYREXIA")
                alertsEn.add("High Fever (${it}°C): Lukewarm sponging + hydration.")
                alertsHi.add("तेज बुखार (${it}°C): गुनगुने पानी की पट्टी करें और पानी/ORS पिलाएं।")
            }
        }
        v.systolicBp?.let {
            if (it < 95) {
                add("VT_HYPOTENSION_SHOCK")
                alertsEn.add("Low BP ($it mmHg): Lay flat, raise legs slightly, keep warm.")
                alertsHi.add("कम BP ($it mmHg): सीधा लिटाएं, पैर हल्के ऊपर रखें।")
            }
        }

        val lower = req.symptoms.lowercase()
        if (listOf("burn", "scald", "जलन", "आग").any { it in lower }) add("FA_BURN")
        if (listOf("bleed", "cut", "wound", "खून", "चोट", "घाव").any { it in lower } && "FA_PPH" !in seen) add("FA_BLEEDING")
        if (out.isEmpty() && res.triageLevel == TriageLevel.EMERGENCY) add("VT_SPO2_CRITICAL")

        return AutoFirstAidPlan(alertsEn, alertsHi, out)
    }
}
