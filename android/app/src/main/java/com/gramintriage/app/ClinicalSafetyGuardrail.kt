package com.gramintriage.app

data class GuardrailHit(
    val ruleId: String,
    val targetLevel: TriageLevel,
    val reasonEn: String,
    val reasonHi: String
)

object ClinicalSafetyGuardrail {

    private data class PatternRule(
        val id: String,
        val regex: Regex,
        val level: TriageLevel,
        val reasonEn: String,
        val reasonHi: String
    )

    private val NEGATION_PREFIX = Regex("""\b(no|not|without|denies|absent)\s+(?:[\w/-]+\s+){0,2}$""", RegexOption.IGNORE_CASE)
    private val NEGATION_SUFFIX_HI = Regex("""^\s*(?:[\u0900-\u097F]+\s+){0,2}?(?:नहीं|नही)(?=$|\s|[,।.])""")

    private val SYMPTOM_RULES = listOf(
        PatternRule(
            "RF_CHEST_PAIN",
            Regex("""(chest pain|crushing chest|pain radiating to (left )?arm|jaw pain|angina|seene mein (tez )?dard|chhati mein (tez )?dard|सीने में (तेज )?दर्द|छाती में दर्द)""", RegexOption.IGNORE_CASE),
            TriageLevel.EMERGENCY,
            "Possible Acute Coronary Syndrome (chest pain)",
            "संभावित हृदय आपातकाल (सीने में दर्द)"
        ),
        PatternRule(
            "RF_STROKE_FAST",
            Regex("""(facial droop|slurred speech|one[- ]sided weakness|hemiplegia|मुंह टेढ़ा|आवाज लड़खड़ाना|लकवा)""", RegexOption.IGNORE_CASE),
            TriageLevel.EMERGENCY,
            "Acute Stroke / FAST neurological deficit",
            "स्ट्रोक / लकवा के लक्षण"
        ),
        PatternRule(
            "RF_UNCONSCIOUS_SEIZURE",
            Regex("""(unconscious|unresponsive|convulsion|seizure|fitting|\b(behosh|daure|jhatke|mirgi)\b|बेहोश|होश नहीं|दौरे|झटके|मिर्गी)""", RegexOption.IGNORE_CASE),
            TriageLevel.EMERGENCY,
            "Altered consciousness or seizures/convulsions",
            "बेहोशी या दौरे / झटके आना"
        ),
        PatternRule(
            "RF_SEVERE_RESPIRATORY",
            Regex("""(severe breathlessness|gasping|chest indrawing|stridor|cyanosis|blue lips|sa?ns (lene mein )?(bahut )?(taklif|dikkat|phul|ful)|पसली चलना|होंठ नीले|दम घुटना)""", RegexOption.IGNORE_CASE),
            TriageLevel.EMERGENCY,
            "Severe respiratory distress / chest indrawing / cyanosis",
            "गंभीर सांस की तकलीफ / पसली चलना"
        ),
        PatternRule(
            "RF_MATERNAL_HEMORRHAGE",
            Regex("""(vaginal bleeding.*pregnan|pregnan.*bleeding|postpartum hemorrhage|heavy bleeding.*deliver|bleeding.*after delivery|गर्भावस्था.{0,30}(खून|रक्तस्राव)|प्रसव.{0,40}(अधिक|ज्यादा|तेज|लगातार|भारी)?\s*(खून|रक्तस्राव))""", RegexOption.IGNORE_CASE),
            TriageLevel.EMERGENCY,
            "Obstetric emergency (hemorrhage)",
            "मातृ आपातकाल (भारी रक्तस्राव)"
        ),
        PatternRule(
            "RF_SEVERE_TRAUMA_BLEED",
            Regex("""(uncontrolled bleeding|severe bleeding|profuse bleeding|major burn|anaphylaxis|(bahut|zyada|jyada)\s*khoon\s*(beh|aa)|(बहुत\s+)?(अधिक|ज्यादा|तेज)\s*खून\s*(बह|आ))""", RegexOption.IGNORE_CASE),
            TriageLevel.EMERGENCY,
            "Uncontrolled hemorrhage, major burn, or anaphylaxis",
            "अत्यधिक रक्तस्राव या गंभीर आपातकाल"
        ),
        PatternRule(
            "RF_ENVENOMATION_POISON",
            Regex("""(bitten by (a )?snake|snake\s?bite|snakebite|fang marks|pesticide|organophosphate|poison(ing)?|saanp ne kata|saamp ne kata|zeher|zahar|सांप.{0,15}काट|सर्पदंश|कीटनाशक|जहर)""", RegexOption.IGNORE_CASE),
            TriageLevel.EMERGENCY,
            "Envenomation (snakebite) or acute poisoning",
            "सर्पदंश या जहर/कीटनाशक सेवन"
        ),
        PatternRule(
            "RF_PEDIATRIC_DANGER",
            Regex("""(unable to breastfeed|unable to drink|vomiting everything|दूध नहीं पी पा रहा|सब कुछ उल्टी)""", RegexOption.IGNORE_CASE),
            TriageLevel.EMERGENCY,
            "WHO IMCI pediatric danger sign",
            "शिशु में गंभीर खतरे का संकेत (WHO IMCI)"
        ),
        PatternRule(
            "UR_TB_SUSPECT",
            Regex("""(cough.*(2 weeks|14 days|3 weeks|blood)|hemoptysis|खांसी में खून|दो हफ्ते से ज्यादा खांसी)""", RegexOption.IGNORE_CASE),
            TriageLevel.URGENT,
            "Presumptive TB / hemoptysis requiring same-day evaluation",
            "टीबी या बलगम में खून का संदेह - आज ही जांच कराएं"
        ),
        PatternRule(
            "UR_DENGUE_WARNING",
            Regex("""(persistent vomiting|severe abdominal pain|bleeding gums|black stool|लगातार उल्टी|पेट में तेज दर्द|मसूड़ों से खून)""", RegexOption.IGNORE_CASE),
            TriageLevel.URGENT,
            "Dengue warning signs requiring same-day PHC visit",
            "डेंगू चेतावनी संकेत - आज ही PHC जाएं"
        ),
        PatternRule(
            "UR_HIGH_FEVER_DURATION",
            Regex("""(fever.*(?<!\d\.)(?<!\d)\b(5|6|7|five|six|seven)\s+days\b|5 दिन से बुखार)""", RegexOption.IGNORE_CASE),
            TriageLevel.URGENT,
            "Prolonged fever (>4 days) requiring PHC workup",
            "लंबे समय से बुखार - मलेरिया/डेंगू जांच जरूरी"
        )
    )

    private fun hasUnnegatedMatch(regex: Regex, text: String): Boolean {
        for (m in regex.findAll(text)) {
            val start = m.range.first
            val end = m.range.last + 1
            val prefix = text.substring(maxOf(0, start - 22), start)
            val suffix = text.substring(end, minOf(text.length, end + 18))
            if (NEGATION_PREFIX.containsMatchIn(prefix)) continue
            if (NEGATION_SUFFIX_HI.containsMatchIn(suffix)) continue
            return true
        }
        return false
    }

    fun evaluateRules(req: TriageRequest): List<GuardrailHit> {
        val hits = mutableListOf<GuardrailHit>()
        val v = req.vitals
        val ageMonths = req.ageYears * 12.0

        v.spo2?.let { spo2 ->
            if (spo2 < 90) {
                hits.add(GuardrailHit("VT_SPO2_CRITICAL", TriageLevel.EMERGENCY, "Severe hypoxemia (SpO2=$spo2% < 90%)", "गंभीर ऑक्सीजन की कमी (SpO2=$spo2%)"))
            } else if (spo2 <= 93) {
                hits.add(GuardrailHit("VT_SPO2_LOW", TriageLevel.URGENT, "Low oxygen saturation (SpO2=$spo2% <= 93%)", "कम ऑक्सीजन स्तर (SpO2=$spo2%)"))
            }
        }

        v.systolicBp?.let { sbp ->
            if (sbp < 90) {
                hits.add(GuardrailHit("VT_HYPOTENSION_SHOCK", TriageLevel.EMERGENCY, "Hypotension / shock risk (SBP=$sbp mmHg)", "कम रक्तचाप / शॉक का खतरा (BP=$sbp)"))
            } else if (sbp >= 180) {
                hits.add(GuardrailHit("VT_HYPERTENSIVE_CRISIS", TriageLevel.EMERGENCY, "Hypertensive crisis (SBP=$sbp mmHg)", "अत्यधिक उच्च रक्तचाप (BP=$sbp)"))
            }
        }

        v.tempC?.let { temp ->
            if (ageMonths < 2.0 && (temp >= 38.0 || temp <= 35.5)) {
                hits.add(GuardrailHit("VT_NEONATAL_TEMP", TriageLevel.EMERGENCY, "Neonatal (<2 mo) abnormal temperature ($temp°C)", "नवजात में असामान्य तापमान ($temp°C)"))
            } else if (temp >= 40.0) {
                hits.add(GuardrailHit("VT_HYPERPYREXIA", TriageLevel.EMERGENCY, "Hyperpyrexia (Temp=$temp°C >= 40°C)", "अत्यधिक तेज बुखार ($temp°C)"))
            } else if (temp <= 35.0) {
                hits.add(GuardrailHit("VT_HYPOTHERMIA", TriageLevel.EMERGENCY, "Severe hypothermia (Temp=$temp°C <= 35.0°C)", "गंभीर अल्पताप / शरीर अत्यधिक ठंडा ($temp°C)"))
            }
        }

        if (req.ageYears >= 12.0 && v.heartRate != null && (v.heartRate >= 135 || v.heartRate <= 45)) {
            hits.add(GuardrailHit("VT_HEART_RATE_EXTREME", TriageLevel.EMERGENCY, "Critical heart rate (${v.heartRate} bpm)", "गंभीर हृदय गति (${v.heartRate} bpm)"))
        }

        if (req.ageYears >= 12.0 && v.heartRate != null && v.systolicBp != null && v.systolicBp > 0) {
            val shockIndex = v.heartRate.toDouble() / v.systolicBp.toDouble()
            if (shockIndex >= 1.2 || (shockIndex >= 1.0 && v.systolicBp < 100)) {
                hits.add(GuardrailHit("VT_SHOCK_INDEX", TriageLevel.EMERGENCY, "Elevated Shock Index (HR/SBP=${String.format("%.2f", shockIndex)})", "शॉक इंडेक्स अधिक - गंभीर रक्तस्राव/शॉक का खतरा"))
            }
        }

        v.respRate?.let { rr ->
            when {
                ageMonths < 2 && rr >= 60 -> hits.add(GuardrailHit("VT_TACHYPNEA", TriageLevel.EMERGENCY, "Fast breathing in young infant (RR=$rr/min)", "नवजात में तेज सांस (RR=$rr/मिनट)"))
                ageMonths in 2.0..11.9 && rr >= 50 -> hits.add(GuardrailHit("VT_TACHYPNEA", if (rr >= 65) TriageLevel.EMERGENCY else TriageLevel.URGENT, "Fast breathing for infant (RR=$rr/min)", "शिशु में तेज सांस (RR=$rr/मिनट)"))
                ageMonths in 12.0..59.9 && rr >= 40 -> hits.add(GuardrailHit("VT_TACHYPNEA", if (rr >= 55) TriageLevel.EMERGENCY else TriageLevel.URGENT, "Fast breathing for child (RR=$rr/min)", "बच्चे में तेज सांस (RR=$rr/मिनट)"))
                ageMonths >= 60 && rr >= 30 -> hits.add(GuardrailHit("VT_TACHYPNEA", if (rr >= 36) TriageLevel.EMERGENCY else TriageLevel.URGENT, "Fast breathing (RR=$rr/min)", "तेज सांस (RR=$rr/मिनट)"))
            }
        }

        val isPregnant = req.pregnant || Regex("""\b(pregnant|pregnancy|garbhvati)\b|गर्भवती|गर्भावस्था""", RegexOption.IGNORE_CASE).containsMatchIn(req.symptoms)
        if (isPregnant && ((v.systolicBp != null && v.systolicBp >= 140) || hasUnnegatedMatch(Regex("""(severe headache|blurred vision|swelling.*face|epigastric|high fever|तेज सिरदर्द|धुंधला दिखना)""", RegexOption.IGNORE_CASE), req.symptoms))) {
            hits.add(GuardrailHit("RF_PREGNANCY_PREECLAMPSIA", TriageLevel.EMERGENCY, "High-risk pregnancy danger sign (possible preeclampsia/sepsis)", "गर्भावस्था में गंभीर खतरे का संकेत (तुरंत अस्पताल ले जाएं)"))
        }

        for (rule in SYMPTOM_RULES) {
            if (hasUnnegatedMatch(rule.regex, req.symptoms)) {
                hits.add(GuardrailHit(rule.id, rule.level, rule.reasonEn, rule.reasonHi))
            }
        }
        return hits
    }

    fun applyUpwardGuardrail(slmResult: TriageResult, req: TriageRequest): TriageResult {
        val hits = evaluateRules(req)
        if (hits.isEmpty()) return slmResult

        val highest = hits.maxBy { it.targetLevel.severityRank }.targetLevel
        if (highest.severityRank > slmResult.triageLevel.severityRank) {
            val escEn = if (highest == TriageLevel.EMERGENCY) {
                "SAFETY ESCALATION: Call 108/102 ambulance immediately and refer to CHC/District Hospital."
            } else {
                "SAFETY ESCALATION: Refer to Primary Health Centre (PHC) Medical Officer today."
            }
            val escHi = if (highest == TriageLevel.EMERGENCY) {
                "सुरक्षा चेतावनी: तुरंत 108/102 एम्बुलेंस बुलाएं और CHC/जिला अस्पताल भेजें।"
            } else {
                "सुरक्षा चेतावनी: आज ही नजदीकी PHC डॉक्टर को दिखाएं।"
            }
            return slmResult.copy(
                triageLevel = highest,
                redFlagsDetected = (hits.map { it.reasonEn } + slmResult.redFlagsDetected).distinct(),
                clinicalReasoning = "${slmResult.clinicalReasoning} [Guardrail escalated ${slmResult.triageLevel.name} -> ${highest.name}]",
                actionsEn = listOf(escEn) + slmResult.actionsEn,
                actionsHi = listOf(escHi) + slmResult.actionsHi,
                guardrailTriggered = true,
                guardrailRules = hits.map { it.ruleId }
            )
        }
        return slmResult.copy(guardrailRules = hits.map { it.ruleId })
    }
}
