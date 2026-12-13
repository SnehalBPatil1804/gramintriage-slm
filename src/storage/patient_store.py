"""Local SQLite store for longitudinal patient history, offline booking queue, and 108 dispatches."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from src.schema import TriageLevel, TriageRequest, TriageResponse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "local_clinic.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class LocalClinicStore:
    """Thread-safe offline SQLite persistence for ASHA/PHC field workflows."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS visits (
                    visit_id TEXT PRIMARY KEY,
                    patient_id TEXT NOT NULL,
                    patient_name TEXT NOT NULL,
                    village TEXT NOT NULL,
                    age_years REAL NOT NULL,
                    sex TEXT NOT NULL,
                    symptoms TEXT NOT NULL,
                    temp_c REAL,
                    spo2 INTEGER,
                    triage_level TEXT NOT NULL,
                    guardrail_triggered INTEGER NOT NULL,
                    reasoning TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS appointments (
                    booking_id TEXT PRIMARY KEY,
                    patient_id TEXT NOT NULL,
                    patient_name TEXT NOT NULL,
                    phone TEXT,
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
                    created_at TEXT NOT NULL,
                    synced_at TEXT
                );

                CREATE TABLE IF NOT EXISTS ambulance_dispatches (
                    dispatch_id TEXT PRIMARY KEY,
                    patient_id TEXT NOT NULL,
                    patient_name TEXT NOT NULL,
                    village TEXT NOT NULL,
                    patient_lat REAL NOT NULL,
                    patient_lon REAL NOT NULL,
                    facility_id TEXT NOT NULL,
                    facility_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    ambulance_unit TEXT NOT NULL,
                    driver_phone TEXT NOT NULL,
                    eta_minutes REAL NOT NULL,
                    distance_km REAL NOT NULL,
                    ambulance_lat REAL NOT NULL,
                    ambulance_lon REAL NOT NULL,
                    sms_sos_payload TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS followups (
                    followup_id TEXT PRIMARY KEY,
                    visit_id TEXT,
                    patient_id TEXT NOT NULL,
                    patient_name TEXT NOT NULL,
                    village TEXT NOT NULL,
                    triage_level TEXT NOT NULL,
                    due_in_hours INTEGER NOT NULL,
                    due_at TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS gov_asha_logs (
                    log_id TEXT PRIMARY KEY,
                    asha_worker_id TEXT NOT NULL,
                    abha_id TEXT,
                    visit_id TEXT,
                    patient_id TEXT NOT NULL,
                    patient_name TEXT NOT NULL,
                    village TEXT NOT NULL,
                    triage_level TEXT NOT NULL,
                    activity_type TEXT NOT NULL,
                    patient_lat REAL,
                    patient_lon REAL,
                    status TEXT NOT NULL,
                    gov_receipt_id TEXT,
                    created_at TEXT NOT NULL,
                    synced_at TEXT
                );
                """
            )

    def record_visit(
        self,
        patient_id: str,
        patient_name: str,
        village: str,
        req: TriageRequest,
        resp: TriageResponse,
        created_at: str | None = None,
    ) -> str:
        visit_id = f"VIS-{uuid.uuid4().hex[:8].upper()}"
        ts = created_at or _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO visits (
                    visit_id, patient_id, patient_name, village, age_years, sex,
                    symptoms, temp_c, spo2, triage_level, guardrail_triggered, reasoning, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    visit_id,
                    patient_id.strip(),
                    patient_name.strip(),
                    village.strip(),
                    req.age_years,
                    req.sex,
                    req.symptoms.strip(),
                    req.vitals.temp_c,
                    req.vitals.spo2,
                    resp.triage_level.value,
                    1 if resp.guardrail_triggered else 0,
                    resp.clinical_reasoning,
                    ts,
                ),
            )
        return visit_id

    def get_patient_history(self, patient_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM visits WHERE patient_id = ? ORDER BY created_at DESC LIMIT 20",
                (patient_id.strip(),),
            ).fetchall()
            return [dict(r) for r in rows]

    def check_longitudinal_escalation(
        self, patient_id: str, req: TriageRequest, resp: TriageResponse
    ) -> TriageResponse:
        """Escalate persistent/worsening symptoms across repeat visits (e.g. prolonged fever)."""
        if not patient_id.strip():
            return resp
        history = self.get_patient_history(patient_id)
        if not history:
            return resp

        now = datetime.now(timezone.utc)
        is_febrile_now = (req.vitals.temp_c is not None and req.vitals.temp_c >= 37.8) or any(
            k in req.symptoms.lower() for k in ["fever", "बुखार"]
        )
        if not is_febrile_now:
            return resp

        for prev in history:
            prev_febrile = (prev["temp_c"] is not None and float(prev["temp_c"]) >= 37.8) or any(
                k in str(prev["symptoms"]).lower() for k in ["fever", "बुखार"]
            )
            if not prev_febrile:
                continue
            try:
                prev_dt = datetime.fromisoformat(str(prev["created_at"]))
                if prev_dt.tzinfo is None:
                    prev_dt = prev_dt.replace(tzinfo=timezone.utc)
                days_apart = (now - prev_dt).total_seconds() / 86400.0
            except Exception:
                days_apart = 0.0

            if 2.0 <= days_apart <= 14.0 and resp.triage_level.severity_rank < TriageLevel.URGENT.severity_rank:
                resp.triage_level = TriageLevel.URGENT
                resp.guardrail_triggered = True
                resp.guardrail_rules.append("LG_PROLONGED_REPEAT_FEVER")
                resp.red_flags_detected.insert(
                    0, f"Persistent fever across repeat visit ({days_apart:.1f} days since prior visit)"
                )
                resp.recommended_actions_en.insert(
                    0,
                    "LONGITUDINAL ESCALATION: Repeat febrile visit >=2 days; refer to PHC today for malaria/dengue/typhoid testing.",
                )
                resp.recommended_actions_hi.insert(
                    0,
                    "पिछली जांच के बाद भी लगातार बुखार है — आज ही PHC में मलेरिया/डेंगू/टाइफाइड जांच कराएं।",
                )
                resp.clinical_reasoning += f" [Longitudinal escalation from repeat visit {prev['visit_id']}]"
                break
        return resp

    def create_appointment(
        self,
        patient_id: str,
        patient_name: str,
        phone: str,
        facility_id: str,
        facility_name: str,
        triage_level: str,
        preferred_date: str,
        symptoms_summary: str,
    ) -> dict[str, Any]:
        booking_id = f"APT-{uuid.uuid4().hex[:8].upper()}"
        sms_payload = (
            f"GRAMIN_APT|{booking_id}|{facility_id}|{triage_level}|{preferred_date}|"
            f"{patient_name[:20]}|{symptoms_summary[:60]}"
        )
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO appointments (
                    booking_id, patient_id, patient_name, phone, facility_id, facility_name,
                    triage_level, preferred_date, symptoms_summary, status, sms_payload, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING_SYNC', ?, ?)
                """,
                (
                    booking_id,
                    patient_id,
                    patient_name,
                    phone,
                    facility_id,
                    facility_name,
                    triage_level,
                    preferred_date,
                    symptoms_summary[:240],
                    sms_payload,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM appointments WHERE booking_id = ?", (booking_id,)).fetchone()
        return dict(row)

    def confirm_appointment_local(
        self, booking_id: str, token_number: str, doctor_name: str, slot_time: str
    ) -> dict[str, Any] | None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE appointments
                SET status = 'CONFIRMED', token_number = ?, doctor_name = ?, slot_time = ?, synced_at = ?
                WHERE booking_id = ?
                """,
                (token_number, doctor_name, slot_time, now, booking_id),
            )
            row = conn.execute("SELECT * FROM appointments WHERE booking_id = ?", (booking_id,)).fetchone()
        return dict(row) if row else None

    def list_appointments(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM appointments ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    def save_ambulance_dispatch(self, dispatch: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO ambulance_dispatches (
                    dispatch_id, patient_id, patient_name, village, patient_lat, patient_lon,
                    facility_id, facility_name, status, ambulance_unit, driver_phone,
                    eta_minutes, distance_km, ambulance_lat, ambulance_lon,
                    sms_sos_payload, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dispatch["dispatch_id"],
                    dispatch["patient_id"],
                    dispatch["patient_name"],
                    dispatch["village"],
                    dispatch["patient_lat"],
                    dispatch["patient_lon"],
                    dispatch["facility_id"],
                    dispatch["facility_name"],
                    dispatch["status"],
                    dispatch["ambulance_unit"],
                    dispatch["driver_phone"],
                    dispatch["eta_minutes"],
                    dispatch["distance_km"],
                    dispatch["ambulance_lat"],
                    dispatch["ambulance_lon"],
                    dispatch["sms_sos_payload"],
                    dispatch["created_at"],
                    dispatch["updated_at"],
                ),
            )

    def list_dispatches(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM ambulance_dispatches ORDER BY updated_at DESC").fetchall()
            return [dict(r) for r in rows]

    def schedule_followup(
        self,
        patient_id: str,
        patient_name: str,
        village: str,
        triage_level: str,
        due_in_hours: int | None = None,
        visit_id: str | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Schedule an offline ASHA 48h (SELF_CARE) or 72h (ROUTINE) home-care follow-up visit."""
        hours = due_in_hours if due_in_hours is not None else (48 if triage_level == "SELF_CARE" else 72)
        now_dt = datetime.now(timezone.utc)
        due_dt = now_dt + timedelta(hours=hours)
        followup_id = f"FUP-{uuid.uuid4().hex[:8].upper()}"
        record = {
            "followup_id": followup_id,
            "visit_id": visit_id or "",
            "patient_id": patient_id.strip(),
            "patient_name": patient_name.strip(),
            "village": village.strip(),
            "triage_level": triage_level,
            "due_in_hours": hours,
            "due_at": due_dt.isoformat(),
            "notes": notes.strip() or f"ASHA {hours}h home-care re-assessment (Temp, SpO2, symptom check)",
            "status": "SCHEDULED",
            "created_at": now_dt.isoformat(),
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO followups (
                    followup_id, visit_id, patient_id, patient_name, village, triage_level,
                    due_in_hours, due_at, notes, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["followup_id"], record["visit_id"], record["patient_id"],
                    record["patient_name"], record["village"], record["triage_level"],
                    record["due_in_hours"], record["due_at"], record["notes"],
                    record["status"], record["created_at"],
                ),
            )
        return record

    def list_followups(self, status: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM followups WHERE status = ? ORDER BY due_at ASC", (status,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM followups ORDER BY status DESC, due_at ASC").fetchall()
            return [dict(r) for r in rows]

    def complete_followup(self, followup_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE followups SET status = 'COMPLETED' WHERE followup_id = ?", (followup_id,)
            )

    def record_gov_asha_log(
        self,
        asha_worker_id: str,
        patient_id: str,
        patient_name: str,
        village: str,
        triage_level: str,
        activity_type: str = "TRIAGE_ASSESSMENT",
        abha_id: str = "",
        visit_id: str = "",
        patient_lat: float | None = None,
        patient_lon: float | None = None,
        log_id: str | None = None,
    ) -> dict[str, Any]:
        """Store an ASHA worker encounter offline-first for NHM / ABDM government portal sync."""
        rec_id = log_id or f"NHM-{uuid.uuid4().hex[:8].upper()}"
        now = _utc_now()
        record = {
            "log_id": rec_id,
            "asha_worker_id": asha_worker_id.strip() or "ASHA-MH-WRD-104",
            "abha_id": abha_id.strip(),
            "visit_id": visit_id,
            "patient_id": patient_id.strip(),
            "patient_name": patient_name.strip(),
            "village": village.strip(),
            "triage_level": triage_level,
            "activity_type": activity_type,
            "patient_lat": patient_lat,
            "patient_lon": patient_lon,
            "status": "PENDING_GOV_SYNC",
            "gov_receipt_id": None,
            "created_at": now,
            "synced_at": None,
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO gov_asha_logs (
                    log_id, asha_worker_id, abha_id, visit_id, patient_id, patient_name,
                    village, triage_level, activity_type, patient_lat, patient_lon,
                    status, gov_receipt_id, created_at, synced_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["log_id"], record["asha_worker_id"], record["abha_id"],
                    record["visit_id"], record["patient_id"], record["patient_name"],
                    record["village"], record["triage_level"], record["activity_type"],
                    record["patient_lat"], record["patient_lon"], record["status"],
                    record["gov_receipt_id"], record["created_at"], record["synced_at"],
                ),
            )
        return record

    def mark_gov_log_synced(self, log_id: str, gov_receipt_id: str) -> dict[str, Any] | None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                "UPDATE gov_asha_logs SET status = 'SYNCED_NHM', gov_receipt_id = ?, synced_at = ? WHERE log_id = ?",
                (gov_receipt_id, now, log_id),
            )
            row = conn.execute("SELECT * FROM gov_asha_logs WHERE log_id = ?", (log_id,)).fetchone()
            return dict(row) if row else None

    def list_gov_asha_logs(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM gov_asha_logs ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]


def build_doctor_handover_payload(
    patient_id: str,
    patient_name: str,
    village: str,
    req: TriageRequest,
    resp: TriageResponse,
    booking_id: str | None = None,
) -> str:
    """Compact JSON payload suitable for QR code & offline PHC/CHC doctor handover."""
    payload = {
        "app": "GraminTriage-v1",
        "pid": patient_id,
        "name": patient_name,
        "village": village,
        "age": req.age_years,
        "sex": req.sex,
        "preg": req.pregnant,
        "vitals": {
            "T": req.vitals.temp_c,
            "SpO2": req.vitals.spo2,
            "HR": req.vitals.heart_rate,
            "RR": req.vitals.resp_rate,
            "SBP": req.vitals.systolic_bp,
        },
        "triage": resp.triage_level.value,
        "guardrail": resp.guardrail_rules,
        "flags": resp.red_flags_detected[:3],
        "symptoms": req.symptoms[:120],
        "apt": booking_id,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
