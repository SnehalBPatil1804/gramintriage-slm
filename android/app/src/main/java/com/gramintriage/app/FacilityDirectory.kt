package com.gramintriage.app

import kotlin.math.*

data class RuralFacility(
    val facilityId: String,
    val name: String,
    val nameHi: String,
    val tier: String,
    val lat: Double,
    val lon: Double,
    val phone: String,
    val opdHours: String,
    val dutyDoctor: String,
    val capabilities: Set<String>,
    val ambulanceBase: Boolean,
    val distanceKm: Double = 0.0,
    val etaMinutes: Double = 0.0,
    val capabilityMatch: Boolean = true
)

object FacilityDirectory {
    private val FACILITIES = listOf(
        RuralFacility(
            "HWC_KELZAR", "Kelzar Health & Wellness Sub-Center", "केलझर उप-स्वास्थ्य केंद्र (HWC)",
            "HWC", 20.8315, 78.7582, "+91-7152-240101", "09:00 AM - 04:00 PM",
            "CHO Sunita Deshmukh", setOf("OPD", "ANTENATAL", "RDT_MALARIA", "ORS_ZINC"), false
        ),
        RuralFacility(
            "PHC_ANJI", "PHC Anji Primary Health Centre", "प्राथमिक स्वास्थ्य केंद्र (PHC) अंजी",
            "PHC", 20.8054, 78.6980, "+91-7152-241202", "08:30 AM - 05:00 PM",
            "Dr. Rajesh Kulkarni (MO)", setOf("OPD", "LAB_CBC", "TB_DMC", "BASIC_DELIVERY", "RDT_MALARIA"), true
        ),
        RuralFacility(
            "PHC_SELOO", "PHC Seloo Rural Clinic", "प्राथमिक स्वास्थ्य केंद्र (PHC) सेलू",
            "PHC", 20.8380, 78.7075, "+91-7152-220303", "08:30 AM - 05:00 PM",
            "Dr. Meena Deshpande (MO)", setOf("OPD", "LAB_CBC", "TB_DMC", "ANTENATAL"), false
        ),
        RuralFacility(
            "CHC_HINGANGHAT", "CHC Hinganghat Community Health Centre (FRU)", "सामुदायिक स्वास्थ्य केंद्र (CHC) हिंगणघाट",
            "CHC", 20.7610, 78.7320, "+91-7153-244108", "24x7 Emergency & FRU",
            "Dr. Amitabh Verma (Emergency MO)", setOf("OPD", "EMERGENCY_24X7", "ASV", "CEmOC_DELIVERY", "OXYGEN", "LAB_CBC"), true
        ),
        RuralFacility(
            "DH_WARDHA", "District Civil Hospital & SNCU", "जिला सिविल अस्पताल एवं SNCU",
            "DISTRICT_HOSPITAL", 20.7453, 78.6022, "+91-7152-240108", "24x7 Trauma, ICU & SNCU",
            "Dr. Priya Nair (Duty Casualty MO)", setOf("OPD", "EMERGENCY_24X7", "ASV", "SNCU", "CEmOC_DELIVERY", "CT_STROKE", "CARDIAC_ICU", "BLOOD_BANK"), true
        )
    )

    fun haversineKm(lat1: Double, lon1: Double, lat2: Double, lon2: Double): Double {
        val r = 6371.0
        val p1 = Math.toRadians(lat1)
        val p2 = Math.toRadians(lat2)
        val dp = Math.toRadians(lat2 - lat1)
        val dl = Math.toRadians(lon2 - lon1)
        val a = sin(dp / 2).pow(2) + cos(p1) * cos(p2) * sin(dl / 2).pow(2)
        val km = 2 * r * atan2(sqrt(a), sqrt(1 - a))
        return (km * 100.0).roundToInt() / 100.0
    }

    fun recommend(
        patientLat: Double,
        patientLon: Double,
        triageLevel: TriageLevel,
        ruleIds: List<String> = emptyList()
    ): List<RuralFacility> {
        val required = mutableSetOf<String>()
        if (triageLevel == TriageLevel.EMERGENCY) required.add("EMERGENCY_24X7")
        if ("RF_ENVENOMATION_POISON" in ruleIds) required.add("ASV")
        if ("RF_STROKE_FAST" in ruleIds || "RF_CHEST_PAIN" in ruleIds) required.add("CT_STROKE")
        if ("RF_MATERNAL_HEMORRHAGE" in ruleIds || "RF_PREGNANCY_PREECLAMPSIA" in ruleIds) required.add("CEmOC_DELIVERY")
        if ("VT_NEONATAL_TEMP" in ruleIds || "RF_PEDIATRIC_DANGER" in ruleIds) required.add("SNCU")
        if ("UR_TB_SUSPECT" in ruleIds) required.add("TB_DMC")

        val speed = if (triageLevel == TriageLevel.EMERGENCY) 36.0 else 22.0
        return FACILITIES.map { f ->
            val dist = haversineKm(patientLat, patientLon, f.lat, f.lon)
            val eta = (((dist / speed) * 60.0).coerceAtLeast(2.0) * 10.0).roundToInt() / 10.0
            val missing = required.count { it !in f.capabilities }
            val penalty = missing * (if (triageLevel == TriageLevel.EMERGENCY) 40.0 else 8.0)
            f.copy(distanceKm = dist, etaMinutes = eta, capabilityMatch = (missing == 0)) to (dist + penalty)
        }.sortedBy { it.second }.map { it.first }
    }
}
