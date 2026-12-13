package com.gramintriage.app

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import java.util.UUID

data class VisitRecord(
    val visitId: String,
    val patientId: String,
    val patientName: String,
    val village: String,
    val symptoms: String,
    val tempC: Double?,
    val spo2: Int?,
    val triageLevel: String,
    val createdAtMs: Long
)

data class AppointmentRecord(
    val bookingId: String,
    val patientId: String,
    val patientName: String,
    val phone: String,
    val facilityId: String,
    val facilityName: String,
    val triageLevel: String,
    val preferredDate: String,
    val symptomsSummary: String,
    val status: String,
    val tokenNumber: String?,
    val doctorName: String?,
    val slotTime: String?,
    val smsPayload: String
)

data class AmbulanceDispatchRecord(
    val dispatchId: String,
    val patientName: String,
    val village: String,
    val patientLat: Double,
    val patientLon: Double,
    val baseLat: Double,
    val baseLon: Double,
    val facilityName: String,
    val status: String,
    val ambulanceUnit: String,
    val driverPhone: String,
    val etaMinutes: Double,
    val distanceKm: Double,
    val ambulanceLat: Double,
    val ambulanceLon: Double,
    val progressPct: Double,
    val smsSosPayload: String
)

data class FollowUpRecord(
    val followupId: String,
    val patientId: String,
    val patientName: String,
    val village: String,
    val triageLevel: String,
    val dueHours: Int,
    val dueAtMs: Long,
    val notes: String,
    val status: String
)

data class GovAshaLogRecord(
    val logId: String,
    val ashaWorkerId: String,
    val abhaId: String,
    val patientId: String,
    val patientName: String,
    val village: String,
    val triageLevel: String,
    val activityType: String,
    val patientLat: Double,
    val patientLon: Double,
    val status: String,
    val govReceiptId: String?,
    val createdAtMs: Long
)

class ClinicDatabaseHelper(context: Context) :
    SQLiteOpenHelper(context, "gramin_triage.db", null, 3) {

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE visits (
                visit_id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL,
                patient_name TEXT NOT NULL,
                village TEXT NOT NULL,
                symptoms TEXT NOT NULL,
                temp_c REAL,
                spo2 INTEGER,
                triage_level TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL
            )
            """
        )
        db.execSQL(
            """
            CREATE TABLE appointments (
                booking_id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL,
                patient_name TEXT NOT NULL,
                phone TEXT NOT NULL,
                facility_id TEXT NOT NULL,
                facility_name TEXT NOT NULL,
                triage_level TEXT NOT NULL,
                preferred_date TEXT NOT NULL,
                symptoms_summary TEXT NOT NULL,
                status TEXT NOT NULL,
                token_number TEXT,
                doctor_name TEXT,
                slot_time TEXT,
                sms_payload TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL
            )
            """
        )
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS follow_ups (
                followup_id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL,
                patient_name TEXT NOT NULL,
                village TEXT NOT NULL,
                triage_level TEXT NOT NULL,
                due_hours INTEGER NOT NULL,
                due_at_ms INTEGER NOT NULL,
                notes TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL
            )
            """
        )
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS gov_asha_logs (
                log_id TEXT PRIMARY KEY,
                asha_worker_id TEXT NOT NULL,
                abha_id TEXT NOT NULL,
                patient_id TEXT NOT NULL,
                patient_name TEXT NOT NULL,
                village TEXT NOT NULL,
                triage_level TEXT NOT NULL,
                activity_type TEXT NOT NULL,
                patient_lat REAL NOT NULL,
                patient_lon REAL NOT NULL,
                status TEXT NOT NULL,
                gov_receipt_id TEXT,
                created_at_ms INTEGER NOT NULL
            )
            """
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        if (oldVersion < 2) {
            db.execSQL(
                """
                CREATE TABLE IF NOT EXISTS follow_ups (
                    followup_id TEXT PRIMARY KEY,
                    patient_id TEXT NOT NULL,
                    patient_name TEXT NOT NULL,
                    village TEXT NOT NULL,
                    triage_level TEXT NOT NULL,
                    due_hours INTEGER NOT NULL,
                    due_at_ms INTEGER NOT NULL,
                    notes TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL
                )
                """
            )
        }
        if (oldVersion < 3) {
            db.execSQL(
                """
                CREATE TABLE IF NOT EXISTS gov_asha_logs (
                    log_id TEXT PRIMARY KEY,
                    asha_worker_id TEXT NOT NULL,
                    abha_id TEXT NOT NULL,
                    patient_id TEXT NOT NULL,
                    patient_name TEXT NOT NULL,
                    village TEXT NOT NULL,
                    triage_level TEXT NOT NULL,
                    activity_type TEXT NOT NULL,
                    patient_lat REAL NOT NULL,
                    patient_lon REAL NOT NULL,
                    status TEXT NOT NULL,
                    gov_receipt_id TEXT,
                    created_at_ms INTEGER NOT NULL
                )
                """
            )
        }
    }

    fun saveVisit(patientId: String, patientName: String, village: String, req: TriageRequest, res: TriageResult) {
        val cv = ContentValues().apply {
            put("visit_id", "VIS-${UUID.randomUUID().toString().take(8).uppercase()}")
            put("patient_id", patientId.trim())
            put("patient_name", patientName.trim())
            put("village", village.trim())
            put("symptoms", req.symptoms.trim())
            req.vitals.tempC?.let { put("temp_c", it) }
            req.vitals.spo2?.let { put("spo2", it) }
            put("triage_level", res.triageLevel.name)
            put("created_at_ms", System.currentTimeMillis())
        }
        writableDatabase.insert("visits", null, cv)
    }

    fun getPatientVisits(patientId: String): List<VisitRecord> {
        val out = mutableListOf<VisitRecord>()
        readableDatabase.rawQuery(
            "SELECT * FROM visits WHERE patient_id = ? ORDER BY created_at_ms DESC LIMIT 20",
            arrayOf(patientId.trim())
        ).use { c ->
            while (c.moveToNext()) {
                out.add(
                    VisitRecord(
                        visitId = c.getString(c.getColumnIndexOrThrow("visit_id")),
                        patientId = c.getString(c.getColumnIndexOrThrow("patient_id")),
                        patientName = c.getString(c.getColumnIndexOrThrow("patient_name")),
                        village = c.getString(c.getColumnIndexOrThrow("village")),
                        symptoms = c.getString(c.getColumnIndexOrThrow("symptoms")),
                        tempC = if (c.isNull(c.getColumnIndexOrThrow("temp_c"))) null else c.getDouble(c.getColumnIndexOrThrow("temp_c")),
                        spo2 = if (c.isNull(c.getColumnIndexOrThrow("spo2"))) null else c.getInt(c.getColumnIndexOrThrow("spo2")),
                        triageLevel = c.getString(c.getColumnIndexOrThrow("triage_level")),
                        createdAtMs = c.getLong(c.getColumnIndexOrThrow("created_at_ms"))
                    )
                )
            }
        }
        return out
    }

    fun checkLongitudinalEscalation(patientId: String, req: TriageRequest, res: TriageResult): TriageResult {
        if (patientId.isBlank() || res.triageLevel.severityRank >= TriageLevel.URGENT.severityRank) return res
        val febrileNow = (req.vitals.tempC ?: 0.0) >= 37.8 || req.symptoms.contains("fever", true) || req.symptoms.contains("बुखार")
        if (!febrileNow) return res

        val now = System.currentTimeMillis()
        val prior = getPatientVisits(patientId).firstOrNull { v ->
            val prevFeb = (v.tempC ?: 0.0) >= 37.8 || v.symptoms.contains("fever", true) || v.symptoms.contains("बुखार")
            val days = (now - v.createdAtMs) / 86_400_000.0
            prevFeb && days in 2.0..14.0
        } ?: return res

        return res.copy(
            triageLevel = TriageLevel.URGENT,
            redFlagsDetected = listOf("Persistent fever across repeat visit (${prior.visitId})") + res.redFlagsDetected,
            actionsEn = listOf("LONGITUDINAL ESCALATION: Repeat febrile visit >=2 days; refer to PHC today.") + res.actionsEn,
            actionsHi = listOf("पिछली जांच के बाद भी लगातार बुखार है — आज ही PHC जाएं।") + res.actionsHi,
            guardrailTriggered = true,
            guardrailRules = res.guardrailRules + "LG_PROLONGED_REPEAT_FEVER"
        )
    }

    fun createOfflineAppointment(
        patientId: String,
        patientName: String,
        phone: String,
        facility: RuralFacility,
        triageLevel: String,
        preferredDate: String,
        symptomsSummary: String
    ): AppointmentRecord {
        val bookingId = "APT-${UUID.randomUUID().toString().take(8).uppercase()}"
        val sms = "GRAMIN_APT|$bookingId|${facility.facilityId}|$triageLevel|$preferredDate|${patientName.take(20)}|${symptomsSummary.take(60)}"
        val cv = ContentValues().apply {
            put("booking_id", bookingId)
            put("patient_id", patientId)
            put("patient_name", patientName)
            put("phone", phone)
            put("facility_id", facility.facilityId)
            put("facility_name", facility.name)
            put("triage_level", triageLevel)
            put("preferred_date", preferredDate)
            put("symptoms_summary", symptomsSummary.take(200))
            put("status", "PENDING_SYNC")
            put("sms_payload", sms)
            put("created_at_ms", System.currentTimeMillis())
        }
        writableDatabase.insert("appointments", null, cv)
        return AppointmentRecord(
            bookingId, patientId, patientName, phone, facility.facilityId, facility.name,
            triageLevel, preferredDate, symptomsSummary.take(200), "PENDING_SYNC",
            null, null, null, sms
        )
    }

    fun confirmAppointment(bookingId: String, token: String, doctor: String, slot: String) {
        val cv = ContentValues().apply {
            put("status", "CONFIRMED")
            put("token_number", token)
            put("doctor_name", doctor)
            put("slot_time", slot)
        }
        writableDatabase.update("appointments", cv, "booking_id = ?", arrayOf(bookingId))
    }

    fun listAppointments(): List<AppointmentRecord> {
        val out = mutableListOf<AppointmentRecord>()
        readableDatabase.rawQuery("SELECT * FROM appointments ORDER BY created_at_ms DESC", null).use { c ->
            while (c.moveToNext()) {
                out.add(
                    AppointmentRecord(
                        bookingId = c.getString(c.getColumnIndexOrThrow("booking_id")),
                        patientId = c.getString(c.getColumnIndexOrThrow("patient_id")),
                        patientName = c.getString(c.getColumnIndexOrThrow("patient_name")),
                        phone = c.getString(c.getColumnIndexOrThrow("phone")),
                        facilityId = c.getString(c.getColumnIndexOrThrow("facility_id")),
                        facilityName = c.getString(c.getColumnIndexOrThrow("facility_name")),
                        triageLevel = c.getString(c.getColumnIndexOrThrow("triage_level")),
                        preferredDate = c.getString(c.getColumnIndexOrThrow("preferred_date")),
                        symptomsSummary = c.getString(c.getColumnIndexOrThrow("symptoms_summary")),
                        status = c.getString(c.getColumnIndexOrThrow("status")),
                        tokenNumber = c.getString(c.getColumnIndexOrThrow("token_number")),
                        doctorName = c.getString(c.getColumnIndexOrThrow("doctor_name")),
                        slotTime = c.getString(c.getColumnIndexOrThrow("slot_time")),
                        smsPayload = c.getString(c.getColumnIndexOrThrow("sms_payload"))
                    )
                )
            }
        }
        return out
    }

    fun scheduleFollowUp(
        patientId: String,
        patientName: String,
        village: String,
        triageLevel: String,
        dueHours: Int,
        notes: String
    ): FollowUpRecord {
        val id = "FUP-${UUID.randomUUID().toString().take(8).uppercase()}"
        val now = System.currentTimeMillis()
        val dueAt = now + dueHours * 3_600_000L
        val cv = ContentValues().apply {
            put("followup_id", id)
            put("patient_id", patientId.trim())
            put("patient_name", patientName.trim())
            put("village", village.trim())
            put("triage_level", triageLevel)
            put("due_hours", dueHours)
            put("due_at_ms", dueAt)
            put("notes", notes.take(160))
            put("status", "SCHEDULED")
            put("created_at_ms", now)
        }
        writableDatabase.insert("follow_ups", null, cv)
        return FollowUpRecord(id, patientId.trim(), patientName.trim(), village.trim(), triageLevel, dueHours, dueAt, notes.take(160), "SCHEDULED")
    }

    fun listFollowUps(): List<FollowUpRecord> {
        val out = mutableListOf<FollowUpRecord>()
        readableDatabase.rawQuery("SELECT * FROM follow_ups ORDER BY status DESC, due_at_ms ASC LIMIT 30", null).use { c ->
            while (c.moveToNext()) {
                out.add(
                    FollowUpRecord(
                        followupId = c.getString(c.getColumnIndexOrThrow("followup_id")),
                        patientId = c.getString(c.getColumnIndexOrThrow("patient_id")),
                        patientName = c.getString(c.getColumnIndexOrThrow("patient_name")),
                        village = c.getString(c.getColumnIndexOrThrow("village")),
                        triageLevel = c.getString(c.getColumnIndexOrThrow("triage_level")),
                        dueHours = c.getInt(c.getColumnIndexOrThrow("due_hours")),
                        dueAtMs = c.getLong(c.getColumnIndexOrThrow("due_at_ms")),
                        notes = c.getString(c.getColumnIndexOrThrow("notes")),
                        status = c.getString(c.getColumnIndexOrThrow("status"))
                    )
                )
            }
        }
        return out
    }

    fun markFollowUpVisited(followupId: String) {
        val cv = ContentValues().apply { put("status", "VISITED") }
        writableDatabase.update("follow_ups", cv, "followup_id = ?", arrayOf(followupId))
    }

    fun recordGovAshaLog(
        ashaWorkerId: String,
        abhaId: String,
        patientId: String,
        patientName: String,
        village: String,
        triageLevel: String,
        activityType: String,
        patientLat: Double,
        patientLon: Double
    ): GovAshaLogRecord {
        val logId = "NHM-${UUID.randomUUID().toString().take(8).uppercase()}"
        val now = System.currentTimeMillis()
        val cv = ContentValues().apply {
            put("log_id", logId)
            put("asha_worker_id", ashaWorkerId.trim().ifBlank { "ASHA-MH-WRD-104" })
            put("abha_id", abhaId.trim())
            put("patient_id", patientId.trim())
            put("patient_name", patientName.trim())
            put("village", village.trim())
            put("triage_level", triageLevel)
            put("activity_type", activityType)
            put("patient_lat", patientLat)
            put("patient_lon", patientLon)
            put("status", "PENDING_GOV_SYNC")
            put("created_at_ms", now)
        }
        writableDatabase.insert("gov_asha_logs", null, cv)
        return GovAshaLogRecord(
            logId, ashaWorkerId.trim().ifBlank { "ASHA-MH-WRD-104" }, abhaId.trim(),
            patientId.trim(), patientName.trim(), village.trim(), triageLevel,
            activityType, patientLat, patientLon, "PENDING_GOV_SYNC", null, now
        )
    }

    fun markGovLogSynced(logId: String, receiptId: String) {
        val cv = ContentValues().apply {
            put("status", "SYNCED_NHM")
            put("gov_receipt_id", receiptId)
        }
        writableDatabase.update("gov_asha_logs", cv, "log_id = ?", arrayOf(logId))
    }

    fun listGovAshaLogs(): List<GovAshaLogRecord> {
        val out = mutableListOf<GovAshaLogRecord>()
        readableDatabase.rawQuery("SELECT * FROM gov_asha_logs ORDER BY created_at_ms DESC LIMIT 30", null).use { c ->
            while (c.moveToNext()) {
                out.add(
                    GovAshaLogRecord(
                        logId = c.getString(c.getColumnIndexOrThrow("log_id")),
                        ashaWorkerId = c.getString(c.getColumnIndexOrThrow("asha_worker_id")),
                        abhaId = c.getString(c.getColumnIndexOrThrow("abha_id")),
                        patientId = c.getString(c.getColumnIndexOrThrow("patient_id")),
                        patientName = c.getString(c.getColumnIndexOrThrow("patient_name")),
                        village = c.getString(c.getColumnIndexOrThrow("village")),
                        triageLevel = c.getString(c.getColumnIndexOrThrow("triage_level")),
                        activityType = c.getString(c.getColumnIndexOrThrow("activity_type")),
                        patientLat = c.getDouble(c.getColumnIndexOrThrow("patient_lat")),
                        patientLon = c.getDouble(c.getColumnIndexOrThrow("patient_lon")),
                        status = c.getString(c.getColumnIndexOrThrow("status")),
                        govReceiptId = c.getString(c.getColumnIndexOrThrow("gov_receipt_id")),
                        createdAtMs = c.getLong(c.getColumnIndexOrThrow("created_at_ms"))
                    )
                )
            }
        }
        return out
    }
}
