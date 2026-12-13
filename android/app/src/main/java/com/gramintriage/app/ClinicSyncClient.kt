package com.gramintriage.app

import android.graphics.Bitmap
import android.graphics.Color as AndroidColor
import com.google.zxing.BarcodeFormat
import com.google.zxing.qrcode.QRCodeWriter
import org.json.JSONArray
import org.json.JSONObject
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import kotlin.math.roundToInt

object ClinicSyncClient {

    fun buildHandoverJson(
        patientId: String,
        patientName: String,
        village: String,
        req: TriageRequest,
        res: TriageResult,
        bookingId: String? = null
    ): String {
        return JSONObject().apply {
            put("app", "GraminTriage-v1")
            put("pid", patientId)
            put("name", patientName)
            put("village", village)
            put("age", req.ageYears)
            put("sex", req.sex)
            put("triage", res.triageLevel.name)
            put("flags", JSONArray(res.redFlagsDetected.take(3)))
            put("symptoms", req.symptoms.take(120))
            if (bookingId != null) put("apt", bookingId)
        }.toString()
    }

    fun generateQrBitmap(content: String, sizePx: Int = 420): Bitmap? {
        return runCatching {
            val matrix = QRCodeWriter().encode(content, BarcodeFormat.QR_CODE, sizePx, sizePx)
            Bitmap.createBitmap(sizePx, sizePx, Bitmap.Config.RGB_565).apply {
                for (x in 0 until sizePx) {
                    for (y in 0 until sizePx) {
                        setPixel(x, y, if (matrix[x, y]) AndroidColor.BLACK else AndroidColor.WHITE)
                    }
                }
            }
        }.getOrNull()
    }

    fun syncAppointment(serverUrl: String, db: ClinicDatabaseHelper, apt: AppointmentRecord): AppointmentRecord {
        return runCatching {
            val conn = (URL("${serverUrl.trimEnd('/')}/api/appointments").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 2500
                readTimeout = 3000
                doOutput = true
                setRequestProperty("Content-Type", "application/json")
            }
            val body = JSONObject().apply {
                put("booking_id", apt.bookingId)
                put("patient_id", apt.patientId)
                put("patient_name", apt.patientName)
                put("phone", apt.phone)
                put("facility_id", apt.facilityId)
                put("facility_name", apt.facilityName)
                put("triage_level", apt.triageLevel)
                put("preferred_date", apt.preferredDate)
                put("symptoms_summary", apt.symptomsSummary)
            }.toString()
            OutputStreamWriter(conn.outputStream).use { it.write(body) }
            if (conn.responseCode == 200) {
                val respText = conn.inputStream.bufferedReader().readText()
                val aObj = JSONObject(respText).getJSONObject("appointment")
                val token = aObj.getString("token_number")
                val doc = aObj.getString("doctor_name")
                val slot = aObj.getString("slot_time")
                db.confirmAppointment(apt.bookingId, token, doc, slot)
                apt.copy(status = "CONFIRMED", tokenNumber = token, doctorName = doc, slotTime = slot)
            } else apt
        }.getOrDefault(apt)
    }

    fun dispatch108(
        serverUrl: String,
        patientId: String,
        patientName: String,
        village: String,
        patientLat: Double,
        patientLon: Double,
        triageSummary: String,
        ruleIds: List<String>
    ): AmbulanceDispatchRecord {
        return runCatching {
            val conn = (URL("${serverUrl.trimEnd('/')}/api/ambulance/dispatch").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 2500
                readTimeout = 3000
                doOutput = true
                setRequestProperty("Content-Type", "application/json")
            }
            val body = JSONObject().apply {
                put("patient_id", patientId)
                put("patient_name", patientName)
                put("village", village)
                put("patient_lat", patientLat)
                put("patient_lon", patientLon)
                put("triage_summary", triageSummary)
                put("rule_ids", JSONArray(ruleIds))
            }.toString()
            OutputStreamWriter(conn.outputStream).use { it.write(body) }
            val json = JSONObject(conn.inputStream.bufferedReader().readText())
            parseDispatchJson(json)
        }.getOrElse {
            val recs = FacilityDirectory.recommend(patientLat, patientLon, TriageLevel.EMERGENCY, ruleIds)
            val base = recs.firstOrNull { it.ambulanceBase } ?: recs.first()
            val did = "OFF108-${(System.currentTimeMillis() % 999999).toString().padStart(6, '0')}"
            AmbulanceDispatchRecord(
                dispatchId = did,
                patientName = patientName,
                village = village,
                patientLat = patientLat,
                patientLon = patientLon,
                baseLat = base.lat,
                baseLon = base.lon,
                facilityName = base.name,
                status = "OFFLINE_SMS_READY",
                ambulanceUnit = "108-LOCAL-BASE",
                driverPhone = base.phone,
                etaMinutes = base.etaMinutes,
                distanceKm = base.distanceKm,
                ambulanceLat = base.lat,
                ambulanceLon = base.lon,
                progressPct = 0.0,
                smsSosPayload = "SOS_108|$did|$patientName|$village|GPS=$patientLat,$patientLon|${triageSummary.take(80)}"
            )
        }
    }

    fun poll108(serverUrl: String, dispatchId: String): AmbulanceDispatchRecord? {
        return runCatching {
            val conn = (URL("${serverUrl.trimEnd('/')}/api/ambulance/$dispatchId").openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 2000
                readTimeout = 2500
            }
            if (conn.responseCode == 200) {
                parseDispatchJson(JSONObject(conn.inputStream.bufferedReader().readText()))
            } else null
        }.getOrNull()
    }

    private fun parseDispatchJson(j: JSONObject): AmbulanceDispatchRecord {
        return AmbulanceDispatchRecord(
            dispatchId = j.getString("dispatch_id"),
            patientName = j.getString("patient_name"),
            village = j.getString("village"),
            patientLat = j.getDouble("patient_lat"),
            patientLon = j.getDouble("patient_lon"),
            baseLat = j.optDouble("base_lat", j.getDouble("ambulance_lat")),
            baseLon = j.optDouble("base_lon", j.getDouble("ambulance_lon")),
            facilityName = j.getString("facility_name"),
            status = j.getString("status"),
            ambulanceUnit = j.getString("ambulance_unit"),
            driverPhone = j.getString("driver_phone"),
            etaMinutes = j.getDouble("eta_minutes"),
            distanceKm = j.getDouble("distance_km"),
            ambulanceLat = j.getDouble("ambulance_lat"),
            ambulanceLon = j.getDouble("ambulance_lon"),
            progressPct = j.optDouble("progress_pct", 0.0),
            smsSosPayload = j.getString("sms_sos_payload")
        )
    }

    fun syncGovAshaLog(serverUrl: String, db: ClinicDatabaseHelper, log: GovAshaLogRecord): GovAshaLogRecord {
        return runCatching {
            val conn = (URL("${serverUrl.trimEnd('/')}/api/gov/asha-report").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 2500
                readTimeout = 3000
                doOutput = true
                setRequestProperty("Content-Type", "application/json")
            }
            val body = JSONObject().apply {
                put("log_id", log.logId)
                put("asha_worker_id", log.ashaWorkerId)
                put("abha_id", log.abhaId)
                put("patient_id", log.patientId)
                put("patient_name", log.patientName)
                put("village", log.village)
                put("triage_level", log.triageLevel)
                put("activity_type", log.activityType)
                put("patient_lat", log.patientLat)
                put("patient_lon", log.patientLon)
            }.toString()
            OutputStreamWriter(conn.outputStream).use { it.write(body) }
            if (conn.responseCode == 200) {
                val obj = JSONObject(conn.inputStream.bufferedReader().readText())
                val receipt = obj.getString("gov_receipt_id")
                db.markGovLogSynced(log.logId, receipt)
                log.copy(status = "SYNCED_NHM", govReceiptId = receipt)
            } else log
        }.getOrDefault(log)
    }

    fun fetchRealNearbyHospitals(
        patientLat: Double,
        patientLon: Double,
        triageLevel: TriageLevel,
        radiusKm: Double = 10.0,
        limit: Int = 6
    ): List<RuralFacility> {
        val speed = if (triageLevel == TriageLevel.EMERGENCY) 36.0 else 24.0
        val out = mutableListOf<RuralFacility>()
        val seen = mutableSetOf<String>()

        fun addFacility(fid: String, name: String, lat: Double, lon: Double, phone: String, hours: String, tier: String) {
            val clean = name.trim()
            if (clean.isEmpty() || !seen.add(clean.lowercase())) return
            val dist = FacilityDirectory.haversineKm(patientLat, patientLon, lat, lon)
            if (dist > maxOf(radiusKm * 2.0, 25.0)) return
            val eta = (((dist / speed) * 60.0).coerceAtLeast(2.0) * 10.0).roundToInt() / 10.0
            out.add(
                RuralFacility(
                    facilityId = fid,
                    name = clean,
                    nameHi = clean,
                    tier = tier,
                    lat = lat,
                    lon = lon,
                    phone = phone.ifBlank { "Use Maps / 108" },
                    opdHours = hours.ifBlank { "24x7 / OPD" },
                    dutyDoctor = "Duty Medical Officer",
                    capabilities = if (tier.contains("HOSPITAL")) setOf("OPD", "EMERGENCY_24X7") else setOf("OPD"),
                    ambulanceBase = false,
                    distanceKm = dist,
                    etaMinutes = eta,
                    capabilityMatch = true
                )
            )
        }

        // Primary: OpenStreetMap Nominatim bounding-box search
        runCatching {
            val d = maxOf(0.04, radiusKm / 111.0)
            val vb = "${patientLon - d},${patientLat + d},${patientLon + d},${patientLat - d}"
            val url = "https://nominatim.openstreetmap.org/search?q=hospital&format=jsonv2&limit=12&viewbox=${URLEncoder.encode(vb, "UTF-8")}&bounded=1&extratags=1"
            val conn = (URL(url).openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 5000
                readTimeout = 7000
                setRequestProperty("User-Agent", "GraminTriageSLM/1.0 (rural-triage-research)")
            }
            if (conn.responseCode == 200) {
                val arr = JSONArray(conn.inputStream.bufferedReader().readText())
                for (i in 0 until arr.length()) {
                    val obj = arr.optJSONObject(i) ?: continue
                    val name = obj.optString("name", "").ifBlank { obj.optString("display_name", "").substringBefore(",") }
                    val lat = obj.optString("lat").toDoubleOrNull() ?: continue
                    val lon = obj.optString("lon").toDoubleOrNull() ?: continue
                    val extra = obj.optJSONObject("extratags")
                    val ph = extra?.optString("phone", "")?.ifBlank { extra.optString("contact:phone", "") } ?: ""
                    val hrs = extra?.optString("opening_hours", "") ?: ""
                    val tier = obj.optString("type", "hospital").uppercase()
                    addFacility("OSM_${obj.optLong("osm_id", i.toLong())}", name, lat, lon, ph, hrs, tier)
                }
            }
        }

        // Secondary fallback: Photon Komoot geo-search
        if (out.isEmpty()) {
            runCatching {
                val url = "https://photon.komoot.io/api/?q=hospital&lat=$patientLat&lon=$patientLon&limit=10"
                val conn = (URL(url).openConnection() as HttpURLConnection).apply {
                    requestMethod = "GET"
                    connectTimeout = 5000
                    readTimeout = 7000
                    setRequestProperty("User-Agent", "GraminTriageSLM/1.0 (rural-triage-research)")
                }
                if (conn.responseCode == 200) {
                    val features = JSONObject(conn.inputStream.bufferedReader().readText()).optJSONArray("features")
                    if (features != null) {
                        for (i in 0 until features.length()) {
                            val feat = features.optJSONObject(i) ?: continue
                            val props = feat.optJSONObject("properties") ?: continue
                            val coords = feat.optJSONObject("geometry")?.optJSONArray("coordinates") ?: continue
                            if (coords.length() < 2) continue
                            addFacility(
                                "OSM_PH_${props.optLong("osm_id", i.toLong())}",
                                props.optString("name", ""),
                                coords.getDouble(1),
                                coords.getDouble(0),
                                "",
                                "24x7 / OPD",
                                props.optString("osm_value", "HOSPITAL").uppercase()
                            )
                        }
                    }
                }
            }
        }
        return out.sortedBy { it.distanceKm }.take(limit)
    }
}
