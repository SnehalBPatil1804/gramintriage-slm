"""Offline-first sync & 108 ambulance client (talks to FastAPI server or local fallback)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import requests

from src.schema import TriageLevel
from src.services.facilities import estimate_eta_minutes, haversine_km, load_facilities, recommend_facilities
from src.storage.patient_store import LocalClinicStore

DEFAULT_SERVER_URL = "http://127.0.0.1:8000"


class ClinicSyncClient:
    """Bridges offline SQLite queue with the FastAPI Hospital & 108 Dispatch API."""

    def __init__(self, store: LocalClinicStore, server_url: str = DEFAULT_SERVER_URL) -> None:
        self.store = store
        self.server_url = server_url.rstrip("/")

    def is_server_online(self) -> bool:
        try:
            r = requests.get(f"{self.server_url}/health", timeout=1.5)
            return r.status_code == 200
        except Exception:
            return False

    def book_appointment(
        self,
        patient_id: str,
        patient_name: str,
        phone: str,
        facility_id: str,
        facility_name: str,
        triage_level: str,
        preferred_date: str,
        symptoms_summary: str,
        try_sync: bool = True,
    ) -> dict[str, Any]:
        # Always persist locally offline first (store-and-forward)
        apt = self.store.create_appointment(
            patient_id=patient_id,
            patient_name=patient_name,
            phone=phone,
            facility_id=facility_id,
            facility_name=facility_name,
            triage_level=triage_level,
            preferred_date=preferred_date,
            symptoms_summary=symptoms_summary,
        )
        if try_sync and self.is_server_online():
            return self.sync_appointment(apt)
        return apt

    def sync_appointment(self, apt: dict[str, Any]) -> dict[str, Any]:
        try:
            resp = requests.post(
                f"{self.server_url}/api/appointments",
                json={
                    "booking_id": apt["booking_id"],
                    "patient_id": apt["patient_id"],
                    "patient_name": apt["patient_name"],
                    "phone": apt.get("phone") or "",
                    "facility_id": apt["facility_id"],
                    "facility_name": apt.get("facility_name") or "",
                    "triage_level": apt["triage_level"],
                    "preferred_date": apt["preferred_date"],
                    "symptoms_summary": apt["symptoms_summary"],
                },
                timeout=3.0,
            )
            if resp.status_code == 200:
                confirmed = resp.json()["appointment"]
                self.store.confirm_appointment_local(
                    booking_id=apt["booking_id"],
                    token_number=confirmed["token_number"],
                    doctor_name=confirmed["doctor_name"],
                    slot_time=confirmed["slot_time"],
                )
                return confirmed
        except Exception:
            pass
        return apt

    def sync_all_pending(self) -> int:
        if not self.is_server_online():
            return 0
        synced = 0
        for apt in self.store.list_appointments():
            if apt["status"] == "PENDING_SYNC":
                res = self.sync_appointment(apt)
                if res.get("status") == "CONFIRMED":
                    synced += 1
        return synced

    def dispatch_108(
        self,
        patient_id: str,
        patient_name: str,
        village: str,
        patient_lat: float,
        patient_lon: float,
        triage_summary: str,
        rule_ids: list[str],
    ) -> tuple[dict[str, Any], bool]:
        """Try live FastAPI 108 dispatch; fall back to offline SMS SOS dispatch if offline."""
        try:
            resp = requests.post(
                f"{self.server_url}/api/ambulance/dispatch",
                json={
                    "patient_id": patient_id,
                    "patient_name": patient_name,
                    "village": village,
                    "patient_lat": patient_lat,
                    "patient_lon": patient_lon,
                    "triage_summary": triage_summary,
                    "rule_ids": rule_ids,
                },
                timeout=2.5,
            )
            if resp.status_code == 200:
                data = resp.json()
                self.store.save_ambulance_dispatch(data)
                return data, True
        except Exception:
            pass

        # Offline 2G SMS / static distance fallback
        candidates = recommend_facilities(patient_lat, patient_lon, TriageLevel.EMERGENCY, rule_ids, limit=5)
        base = next((f for f in candidates if f.get("ambulance_base")), candidates[0])
        dist = haversine_km(base["lat"], base["lon"], patient_lat, patient_lon)
        eta = estimate_eta_minutes(dist, speed_kmh=42.0)
        now = datetime.now(timezone.utc).isoformat()
        dispatch_id = f"OFF108-{abs(hash((patient_id, now))) % 999999:06d}"
        data = {
            "dispatch_id": dispatch_id,
            "patient_id": patient_id,
            "patient_name": patient_name,
            "village": village,
            "patient_lat": patient_lat,
            "patient_lon": patient_lon,
            "base_lat": base["lat"],
            "base_lon": base["lon"],
            "facility_id": base["facility_id"],
            "facility_name": base["name"],
            "status": "OFFLINE_SMS_QUEUED",
            "ambulance_unit": "108-LOCAL-BASE",
            "driver_phone": base["phone"],
            "eta_minutes": eta,
            "total_distance_km": dist,
            "distance_km": dist,
            "ambulance_lat": base["lat"],
            "ambulance_lon": base["lon"],
            "progress_pct": 0.0,
            "sms_sos_payload": f"SOS_108|{dispatch_id}|{patient_name}|{village}|GPS={patient_lat:.4f},{patient_lon:.4f}|{triage_summary[:80]}",
            "created_at": now,
            "updated_at": now,
        }
        self.store.save_ambulance_dispatch(data)
        return data, False

    def poll_ambulance(self, dispatch_id: str, step: float | None = None) -> dict[str, Any] | None:
        try:
            params = {"step": step} if step is not None else {}
            resp = requests.get(f"{self.server_url}/api/ambulance/{dispatch_id}", params=params, timeout=2.0)
            if resp.status_code == 200:
                data = resp.json()
                self.store.save_ambulance_dispatch(data)
                return data
        except Exception:
            pass
        for d in self.store.list_dispatches():
            if d["dispatch_id"] == dispatch_id:
                return d
        return None

    def record_and_sync_gov_log(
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
        try_sync: bool = True,
    ) -> dict[str, Any]:
        rec = self.store.record_gov_asha_log(
            asha_worker_id=asha_worker_id,
            patient_id=patient_id,
            patient_name=patient_name,
            village=village,
            triage_level=triage_level,
            activity_type=activity_type,
            abha_id=abha_id,
            visit_id=visit_id,
            patient_lat=patient_lat,
            patient_lon=patient_lon,
        )
        if try_sync and self.is_server_online():
            return self.sync_gov_log(rec)
        return rec

    def sync_gov_log(self, rec: dict[str, Any]) -> dict[str, Any]:
        try:
            resp = requests.post(
                f"{self.server_url}/api/gov/asha-report",
                json={
                    "log_id": rec["log_id"],
                    "asha_worker_id": rec["asha_worker_id"],
                    "abha_id": rec.get("abha_id") or "",
                    "visit_id": rec.get("visit_id") or "",
                    "patient_id": rec["patient_id"],
                    "patient_name": rec["patient_name"],
                    "village": rec["village"],
                    "triage_level": rec["triage_level"],
                    "activity_type": rec["activity_type"],
                    "patient_lat": rec.get("patient_lat"),
                    "patient_lon": rec.get("patient_lon"),
                },
                timeout=3.0,
            )
            if resp.status_code == 200:
                synced = resp.json().get("record")
                if synced:
                    self.store.mark_gov_log_synced(rec["log_id"], synced["gov_receipt_id"])
                    return synced
        except Exception:
            pass
        return rec

    def sync_all_pending_gov_logs(self) -> int:
        if not self.is_server_online():
            return 0
        count = 0
        for rec in self.store.list_gov_asha_logs():
            if rec["status"] == "PENDING_GOV_SYNC":
                res = self.sync_gov_log(rec)
                if res.get("status") == "SYNCED_NHM":
                    count += 1
        return count
