"""Offline SQLite clinic ledger, nearby hospital directory, and delay-tolerant referral queue.

Designed for rural ASHA/ANM workflows with zero internet:
  1. Recommends the nearest clinically appropriate facility (Sub-Centre, PHC, CHC, District Hospital).
  2. Books offline appointments in local SQLite (`QUEUED_OFFLINE`) with a unique Referral ID.
  3. Generates a compact (<160 char) 2G offline SMS notification packet + QR referral payload.
  4. Supports offline PHC/Hospital Reception confirmation (assigns OPD Token # + clinical notes)
     and opportunistic store-and-forward sync when network returns.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.schema import TriageLevel, TriageRequest, TriageResponse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "local_clinic.db"


@dataclass(frozen=True)
class RuralFacility:
    facility_id: str
    name: str
    name_hi: str
    level: str  # SUB_CENTER | PHC | CHC | DISTRICT_HOSPITAL
    distance_km: float
    nodal_phone: str
    capabilities: str  # comma-separated tags
    slots: str  # comma-separated slots


SEED_FACILITIES: list[RuralFacility] = [
    RuralFacility(
        facility_id="HWC_SUB_01",
        name="Sub-Centre / HWC Rampur",
        name_hi="उप-स्वास्थ्य केंद्र / HWC रामपुर",
        level="SUB_CENTER",
        distance_km=1.8,
        nodal_phone="+919800011001",
        capabilities="OPD,ANC,IMMUNIZATION,MALARIA_RDT,ORS",
        slots="Today 10:00 AM,Today 02:00 PM,Tomorrow 10:00 AM",
    ),
    RuralFacility(
        facility_id="PHC_02",
        name="Primary Health Centre (PHC) Khed",
        name_hi="प्राथमिक स्वास्थ्य केंद्र (PHC) खेड़",
        level="PHC",
        distance_km=6.5,
        nodal_phone="+919800011002",
        capabilities="MEDICAL_OFFICER,CBC,TB_DMC,ANTIBIOTICS,STABILIZATION,NORMAL_DELIVERY",
        slots="Today Urgent Slot,Today 04:00 PM,Tomorrow 09:30 AM",
    ),
    RuralFacility(
        facility_id="CHC_03",
        name="Community Health Centre (CHC / FRU) Mohol",
        name_hi="सामुदायिक स्वास्थ्य केंद्र (CHC / FRU) मोहोल",
        level="CHC",
        distance_km=14.2,
        nodal_phone="+919800011003",
        capabilities="EMERGENCY_24X7,OXYGEN,ASV_SNAKEBITE,BLOOD_STORAGE,CESAREAN,CEmOC",
        slots="IMMEDIATE EMERGENCY BAY,Today Priority Slot",
    ),
    RuralFacility(
        facility_id="DH_04",
        name="District Civil Hospital & SNCU",
        name_hi="जिला सिविल अस्पताल एवं SNCU",
        level="DISTRICT_HOSPITAL",
        distance_km=28.0,
        nodal_phone="+919800011004",
        capabilities="ICU,SNCU_NEONATAL,CT_STROKE,CARDIAC,ASV_SNAKEBITE,TRAUMA,CEmOC",
        slots="IMMEDIATE 108 TRAUMA/SNCU,Today Specialist OPD",
    ),
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


class OfflineClinicStore:
    """SQLite-backed offline patient visit, hospital directory, and referral queue."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS hospitals (
                    facility_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    name_hi TEXT NOT NULL,
                    level TEXT NOT NULL,
                    distance_km REAL NOT NULL,
                    nodal_phone TEXT NOT NULL,
                    capabilities TEXT NOT NULL,
                    slots TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS visits (
                    visit_id TEXT PRIMARY KEY,
                    patient_name TEXT NOT NULL,
                    age_years REAL NOT NULL,
                    sex TEXT NOT NULL,
                    pregnant INTEGER NOT NULL,
                    duration_days REAL NOT NULL,
                    vitals_json TEXT NOT NULL,
                    symptoms TEXT NOT NULL,
                    triage_level TEXT NOT NULL,
                    guardrail_triggered INTEGER NOT NULL,
                    guardrail_rules TEXT NOT NULL,
                    engine_backend TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS appointments (
                    referral_id TEXT PRIMARY KEY,
                    visit_id TEXT NOT NULL,
                    facility_id TEXT NOT NULL,
                    facility_name TEXT NOT NULL,
                    patient_name TEXT NOT NULL,
                    triage_level TEXT NOT NULL,
                    preferred_slot TEXT NOT NULL,
                    status TEXT NOT NULL,
                    sms_packet TEXT NOT NULL,
                    qr_payload TEXT NOT NULL,
                    opd_token TEXT DEFAULT '',
                    hospital_notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    confirmed_at TEXT DEFAULT '',
                    synced_at TEXT DEFAULT '',
                    FOREIGN KEY(visit_id) REFERENCES visits(visit_id),
                    FOREIGN KEY(facility_id) REFERENCES hospitals(facility_id)
                );
                """
            )
            existing = conn.execute("SELECT COUNT(*) FROM hospitals").fetchone()[0]
            if existing == 0:
                conn.executemany(
                    """
                    INSERT INTO hospitals
                    (facility_id, name, name_hi, level, distance_km, nodal_phone, capabilities, slots)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            f.facility_id,
                            f.name,
                            f.name_hi,
                            f.level,
                            f.distance_km,
                            f.nodal_phone,
                            f.capabilities,
                            f.slots,
                        )
                        for f in SEED_FACILITIES
                    ],
                )

    def list_hospitals(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM hospitals ORDER BY distance_km ASC").fetchall()
            return [dict(r) for r in rows]

    def recommend_hospitals(self, level: TriageLevel, req: TriageRequest, red_flags: list[str]) -> list[dict[str, Any]]:
        """Rank nearby offline facilities based on clinical urgency and required capabilities."""
        hospitals = self.list_hospitals()
        text = (req.symptoms + " " + " ".join(red_flags)).lower()

        def _score(h: dict[str, Any]) -> tuple[int, float]:
            lvl = h["level"]
            caps = h["capabilities"]
            # Capability priority for life-threatening emergencies
            if level == TriageLevel.EMERGENCY:
                if (req.age_months < 2.0 or "neonat" in text) and "SNCU_NEONATAL" in caps:
                    return (0, h["distance_km"])
                if any(k in text for k in ["stroke", "chest", "acs", "meningit"]) and "CT_STROKE" in caps:
                    return (0, h["distance_km"])
                if any(k in text for k in ["snake", "सांप", "सर्पदंश"]) and "ASV_SNAKEBITE" in caps:
                    return (0 if lvl == "CHC" else 1, h["distance_km"])
                if lvl in ("CHC", "DISTRICT_HOSPITAL"):
                    return (1 if lvl == "CHC" else 2, h["distance_km"])
                return (5, h["distance_km"])
            if level == TriageLevel.URGENT:
                if lvl == "PHC":
                    return (0, h["distance_km"])
                if lvl == "CHC":
                    return (1, h["distance_km"])
                return (3, h["distance_km"])
            # ROUTINE / SELF_CARE
            if lvl in ("SUB_CENTER", "PHC"):
                return (0 if lvl == "SUB_CENTER" else 1, h["distance_km"])
            return (4, h["distance_km"])

        return sorted(hospitals, key=_score)

    def log_visit(
        self,
        patient_name: str,
        req: TriageRequest,
        resp: TriageResponse,
        engine_backend: str,
    ) -> str:
        visit_id = f"VIS-{datetime.now(timezone.utc).strftime('%m%d%H%M')}-{uuid.uuid4().hex[:4].upper()}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO visits
                (visit_id, patient_name, age_years, sex, pregnant, duration_days,
                 vitals_json, symptoms, triage_level, guardrail_triggered,
                 guardrail_rules, engine_backend, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    visit_id,
                    patient_name.strip() or "Anonymous Patient",
                    req.age_years,
                    req.sex,
                    1 if req.pregnant else 0,
                    req.duration_days,
                    json.dumps(asdict(req.vitals)),
                    req.symptoms,
                    resp.triage_level.value,
                    1 if resp.guardrail_triggered else 0,
                    ",".join(resp.guardrail_rules),
                    engine_backend,
                    _utc_now_iso(),
                ),
            )
        return visit_id

    def list_visits(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM visits ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def build_offline_sms_packet(
        referral_id: str,
        patient_name: str,
        req: TriageRequest,
        resp: TriageResponse,
        slot: str,
    ) -> str:
        """Compact (<160 char) 2G offline SMS packet for PHC Nodal Officer notification."""
        age_tag = f"{int(round(req.age_months))}m" if req.age_years < 1.0 else f"{int(round(req.age_years))}y"
        sex_tag = "F" if req.sex.lower().startswith("f") else "M"
        spo2_tag = f"O2:{req.vitals.spo2}%" if req.vitals.spo2 is not None else "O2:NA"
        bp_tag = f"BP:{req.vitals.systolic_bp}" if req.vitals.systolic_bp is not None else "BP:NA"
        name_short = (patient_name.strip() or "Pt")[:14]
        pkt = f"GT-REF|{referral_id}|{resp.triage_level.value}|{name_short}({age_tag}{sex_tag})|{spo2_tag}|{bp_tag}|{slot[:18]}"
        return pkt[:160]

    def book_offline_appointment(
        self,
        visit_id: str,
        facility_id: str,
        patient_name: str,
        req: TriageRequest,
        resp: TriageResponse,
        preferred_slot: str,
        dispatch_sms: bool = False,
    ) -> dict[str, Any]:
        """Queue an offline hospital appointment + generate SMS & QR referral payload."""
        with self._connect() as conn:
            fac = conn.execute(
                "SELECT * FROM hospitals WHERE facility_id = ?", (facility_id,)
            ).fetchone()
            if fac is None:
                raise ValueError(f"Unknown facility_id: {facility_id}")

            referral_id = f"GT-{datetime.now(timezone.utc).strftime('%y%m%d')}-{uuid.uuid4().hex[:4].upper()}"
            sms_packet = self.build_offline_sms_packet(referral_id, patient_name, req, resp, preferred_slot)
            qr_obj = {
                "referral_id": referral_id,
                "visit_id": visit_id,
                "facility_id": facility_id,
                "facility_name": fac["name"],
                "patient": patient_name.strip() or "Anonymous Patient",
                "age_years": req.age_years,
                "sex": req.sex,
                "pregnant": req.pregnant,
                "triage_level": resp.triage_level.value,
                "vitals": asdict(req.vitals),
                "red_flags": resp.red_flags_detected[:3],
                "slot": preferred_slot,
            }
            qr_payload = json.dumps(qr_obj, ensure_ascii=False)
            status = "DISPATCHED_SMS" if dispatch_sms else "QUEUED_OFFLINE"

            conn.execute(
                """
                INSERT INTO appointments
                (referral_id, visit_id, facility_id, facility_name, patient_name,
                 triage_level, preferred_slot, status, sms_packet, qr_payload, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    referral_id,
                    visit_id,
                    facility_id,
                    fac["name"],
                    patient_name.strip() or "Anonymous Patient",
                    resp.triage_level.value,
                    preferred_slot,
                    status,
                    sms_packet,
                    qr_payload,
                    _utc_now_iso(),
                ),
            )
            row = conn.execute(
                "SELECT * FROM appointments WHERE referral_id = ?", (referral_id,)
            ).fetchone()
            return dict(row)

    def confirm_appointment_at_hospital(
        self,
        referral_id: str,
        opd_token: str,
        hospital_notes: str = "",
    ) -> dict[str, Any]:
        """Record offline hospital confirmation (via QR check-in or PHC SMS reply)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM appointments WHERE referral_id = ?", (referral_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"Referral ID not found: {referral_id}")

            conn.execute(
                """
                UPDATE appointments
                SET status = 'CONFIRMED',
                    opd_token = ?,
                    hospital_notes = ?,
                    confirmed_at = ?
                WHERE referral_id = ?
                """,
                (opd_token.strip(), hospital_notes.strip(), _utc_now_iso(), referral_id),
            )
            updated = conn.execute(
                "SELECT * FROM appointments WHERE referral_id = ?", (referral_id,)
            ).fetchone()
            return dict(updated)

    def sync_queued_records(self) -> int:
        """Simulate opportunistic store-and-forward sync when connectivity returns."""
        now = _utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE appointments
                SET synced_at = ?
                WHERE synced_at = ''
                """,
                (now,),
            )
            return int(cur.rowcount)

    def list_appointments(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM appointments ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]
