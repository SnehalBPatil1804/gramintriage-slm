package com.gramintriage.app

import androidx.compose.ui.graphics.Color

enum class TriageLevel(
    val severityRank: Int,
    val titleEn: String,
    val titleHi: String,
    val windowEn: String,
    val windowHi: String,
    val accentColor: Color
) {
    EMERGENCY(
        severityRank = 4,
        titleEn = "EMERGENCY",
        titleHi = "आपातकालीन (तुरंत रेफर करें)",
        windowEn = "Immediate (0-1 hr) • Call 108 / CHC / District Hospital",
        windowHi = "तत्काल (0-1 घंटा) • 108 एम्बुलेंस / CHC / जिला अस्पताल",
        accentColor = Color(0xFFDC2626)
    ),
    URGENT(
        severityRank = 3,
        titleEn = "URGENT",
        titleHi = "तत्काल (आज ही PHC दिखाएं)",
        windowEn = "Within 6-24 hrs • Visit PHC Medical Officer today",
        windowHi = "6-24 घंटे में • आज ही प्राथमिक स्वास्थ्य केंद्र (PHC) जाएं",
        accentColor = Color(0xFFD97706)
    ),
    ROUTINE(
        severityRank = 2,
        titleEn = "ROUTINE",
        titleHi = "सामान्य जांच (2-3 दिन में OPD)",
        windowEn = "Within 2-3 days • Sub-Center / PHC OPD follow-up",
        windowHi = "2-3 दिन में • उप-स्वास्थ्य केंद्र या PHC OPD में दिखाएं",
        accentColor = Color(0xFF16A34A)
    ),
    SELF_CARE(
        severityRank = 1,
        titleEn = "SELF_CARE",
        titleHi = "घरेलू देखभाल एवं निगरानी",
        windowEn = "Home supportive care • ASHA follow-up in 48 hours",
        windowHi = "घर पर देखभाल • 48 घंटे में आशा द्वारा पुनः जांच",
        accentColor = Color(0xFF2563EB)
    )
}

data class PatientVitals(
    val tempC: Double? = null,
    val spo2: Int? = null,
    val heartRate: Int? = null,
    val respRate: Int? = null,
    val systolicBp: Int? = null
) {
    fun toSummary(): String {
        val parts = mutableListOf<String>()
        tempC?.let { parts.add(String.format("%.1fC", it).let { s -> "Temp=$s" }) }
        spo2?.let { parts.add("SpO2=${it}%") }
        heartRate?.let { parts.add("HR=${it}bpm") }
        respRate?.let { parts.add("RR=${it}/min") }
        systolicBp?.let { parts.add("SBP=${it}mmHg") }
        return if (parts.isEmpty()) "Not recorded" else parts.joinToString(", ")
    }
}

data class TriageRequest(
    val ageYears: Double,
    val sex: String,
    val pregnant: Boolean,
    val durationDays: Double,
    val vitals: PatientVitals,
    val symptoms: String
)

data class TriageResult(
    val triageLevel: TriageLevel,
    val redFlagsDetected: List<String>,
    val clinicalReasoning: String,
    val actionsEn: List<String>,
    val actionsHi: List<String>,
    val followUpQuestions: List<String>,
    val guardrailTriggered: Boolean,
    val guardrailRules: List<String>,
    val engineMode: String,
    val latencyMs: Long
)

data class ClinicalPreset(
    val nameEn: String,
    val nameHi: String,
    val ageYears: String,
    val sex: String,
    val pregnant: Boolean,
    val durationDays: String,
    val tempC: String,
    val spo2: String,
    val hr: String,
    val rr: String,
    val sbp: String,
    val symptoms: String
)

val RURAL_PRESETS = listOf(
    ClinicalPreset(
        nameEn = "Chest Pain (Cardiac)",
        nameHi = "सीने में दर्द (हृदय)",
        ageYears = "58", sex = "Male", pregnant = false, durationDays = "0.2",
        tempC = "36.8", spo2 = "93", hr = "116", rr = "24", sbp = "94",
        symptoms = "Crushing chest pain radiating to left arm with cold sweating and dizziness"
    ),
    ClinicalPreset(
        nameEn = "Silent Hypoxia",
        nameHi = "साइलेंट हाइपोक्सिया",
        ageYears = "62", sex = "Male", pregnant = false, durationDays = "3",
        tempC = "37.4", spo2 = "86", hr = "108", rr = "26", sbp = "118",
        symptoms = "Mild cough and tiredness for 3 days, says feeling okay"
    ),
    ClinicalPreset(
        nameEn = "Neonatal Sepsis",
        nameHi = "नवजात शिशु खतरा",
        ageYears = "0.03", sex = "Female", pregnant = false, durationDays = "0.5",
        tempC = "35.2", spo2 = "93", hr = "162", rr = "64", sbp = "",
        symptoms = "12-day-old newborn stopped breastfeeding, feels cold to touch, weak cry"
    ),
    ClinicalPreset(
        nameEn = "Maternal Bleeding (HI)",
        nameHi = "प्रसव के बाद रक्तस्राव",
        ageYears = "24", sex = "Female", pregnant = false, durationDays = "0.2",
        tempC = "36.6", spo2 = "92", hr = "128", rr = "26", sbp = "84",
        symptoms = "प्रसव के 2 घंटे बाद बहुत अधिक खून बह रहा है, मरीज को चक्कर और कमजोरी आ रही है"
    ),
    ClinicalPreset(
        nameEn = "Common Cold",
        nameHi = "सामान्य जुकाम",
        ageYears = "28", sex = "Male", pregnant = false, durationDays = "1.5",
        tempC = "37.1", spo2 = "99", hr = "76", rr = "16", sbp = "118",
        symptoms = "Runny nose, sneezing, mild sore throat for 2 days, no fever or breathing difficulty"
    )
)
