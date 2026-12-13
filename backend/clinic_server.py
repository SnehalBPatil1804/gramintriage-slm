"""FastAPI Hospital Appointment Confirmation & 108 Ambulance Live Dispatch Server.

Provides the clinic/hospital-side REST endpoint that syncs with offline ASHA devices:
  - Confirms pending OPD appointments with token numbers, doctor names, and slots
  - Dispatches nearest 108 ambulance and streams simulated real-time GPS tracking
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from src.schema import TriageLevel
from src.services.facilities import estimate_eta_minutes, haversine_km, load_facilities, recommend_facilities
from src.storage.patient_store import LocalClinicStore

app = FastAPI(title="GraminTriage Clinic & 108 Dispatch API", version="1.0.0")
store = LocalClinicStore()

# In-memory simulation clock for active ambulance routes (also persisted in SQLite)
_ACTIVE_ROUTES: dict[str, dict[str, Any]] = {}
_SLOT_POOL = ["09:45 AM", "10:15 AM", "10:45 AM", "11:30 AM", "02:00 PM", "03:15 PM", "04:00 PM"]


class AppointmentRequest(BaseModel):
    booking_id: str | None = None
    patient_id: str
    patient_name: str
    phone: str = ""
    facility_id: str
    facility_name: str = ""
    triage_level: str = "ROUTINE"
    preferred_date: str
    symptoms_summary: str


class AmbulanceDispatchRequest(BaseModel):
    patient_id: str
    patient_name: str
    village: str
    patient_lat: float
    patient_lon: float
    triage_summary: str = "EMERGENCY"
    rule_ids: list[str] = []


class GovAshaLogRequest(BaseModel):
    log_id: str | None = None
    asha_worker_id: str = "ASHA-MH-WRD-104"
    abha_id: str = ""
    visit_id: str = ""
    patient_id: str
    patient_name: str
    village: str
    triage_level: str
    activity_type: str = "TRIAGE_ASSESSMENT"
    patient_lat: float | None = None
    patient_lon: float | None = None


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "GraminTriage Clinic & 108 Dispatch API"}


@app.get("/api/facilities")
def list_facilities(
    lat: float = Query(20.8220),
    lon: float = Query(78.7350),
    triage_level: str = Query("ROUTINE"),
    rules: str = Query(""),
) -> list[dict[str, Any]]:
    lvl = TriageLevel(triage_level.upper())
    rule_list = [r.strip() for r in rules.split(",") if r.strip()]
    return recommend_facilities(lat, lon, lvl, rule_list)


@app.post("/api/appointments")
def create_or_confirm_appointment(req: AppointmentRequest) -> dict[str, Any]:
    facilities = {f["facility_id"]: f for f in load_facilities()}
    fac = facilities.get(req.facility_id)
    if not fac:
        if req.facility_id.startswith("OSM_") or req.facility_name.strip():
            fac = {
                "facility_id": req.facility_id,
                "name": req.facility_name.strip() or req.facility_id,
                "duty_doctor": "Duty Medical Officer (Live Directory)",
            }
        else:
            raise HTTPException(status_code=404, detail=f"Unknown facility_id: {req.facility_id}")

    existing = {a["booking_id"]: a for a in store.list_appointments()}
    if req.booking_id and req.booking_id in existing:
        booking_id = req.booking_id
    else:
        created = store.create_appointment(
            patient_id=req.patient_id,
            patient_name=req.patient_name,
            phone=req.phone,
            facility_id=fac["facility_id"],
            facility_name=fac["name"],
            triage_level=req.triage_level,
            preferred_date=req.preferred_date,
            symptoms_summary=req.symptoms_summary,
        )
        booking_id = created["booking_id"]

    count = len(store.list_appointments())
    prefix = "URG" if req.triage_level.upper() == "URGENT" else "OPD"
    token_number = f"{prefix}-{100 + count}"
    slot_time = "Priority Same-Day" if req.triage_level.upper() == "URGENT" else _SLOT_POOL[count % len(_SLOT_POOL)]
    confirmed = store.confirm_appointment_local(
        booking_id=booking_id,
        token_number=token_number,
        doctor_name=fac["duty_doctor"],
        slot_time=slot_time,
    )
    return {"confirmed": True, "appointment": confirmed}


@app.get("/api/appointments")
def get_appointments() -> list[dict[str, Any]]:
    return store.list_appointments()


@app.post("/api/ambulance/dispatch")
def dispatch_ambulance(req: AmbulanceDispatchRequest) -> dict[str, Any]:
    candidates = recommend_facilities(
        req.patient_lat, req.patient_lon, TriageLevel.EMERGENCY, req.rule_ids, limit=5
    )
    amb_base = next((f for f in candidates if f.get("ambulance_base")), candidates[0])
    dist_km = haversine_km(amb_base["lat"], amb_base["lon"], req.patient_lat, req.patient_lon)
    eta_min = estimate_eta_minutes(dist_km, speed_kmh=42.0)

    now = datetime.now(timezone.utc).isoformat()
    dispatch_id = f"108-{uuid.uuid4().hex[:6].upper()}"
    unit = f"MH-32-108-{1 + len(_ACTIVE_ROUTES) % 9}"
    sms_sos = (
        f"SOS_108|{dispatch_id}|{req.patient_name}|{req.village}|"
        f"GPS={req.patient_lat:.4f},{req.patient_lon:.4f}|{req.triage_summary[:80]}"
    )

    dispatch = {
        "dispatch_id": dispatch_id,
        "patient_id": req.patient_id,
        "patient_name": req.patient_name,
        "village": req.village,
        "patient_lat": req.patient_lat,
        "patient_lon": req.patient_lon,
        "base_lat": amb_base["lat"],
        "base_lon": amb_base["lon"],
        "facility_id": amb_base["facility_id"],
        "facility_name": amb_base["name"],
        "status": "DISPATCHED",
        "ambulance_unit": unit,
        "driver_phone": "+91-98220-10801",
        "eta_minutes": eta_min,
        "total_distance_km": dist_km,
        "distance_km": dist_km,
        "ambulance_lat": amb_base["lat"],
        "ambulance_lon": amb_base["lon"],
        "progress_pct": 0.0,
        "sms_sos_payload": sms_sos,
        "created_at": now,
        "updated_at": now,
        "started_epoch": datetime.now(timezone.utc).timestamp(),
    }
    _ACTIVE_ROUTES[dispatch_id] = dispatch
    store.save_ambulance_dispatch(dispatch)
    return dispatch


@app.get("/api/ambulance/{dispatch_id}")
def track_ambulance(dispatch_id: str, step: float | None = Query(default=None, ge=0.0, le=1.0)) -> dict[str, Any]:
    route = _ACTIVE_ROUTES.get(dispatch_id)
    if not route:
        saved = [d for d in store.list_dispatches() if d["dispatch_id"] == dispatch_id]
        if not saved:
            raise HTTPException(status_code=404, detail="Dispatch ID not found")
        return saved[0]

    # Advance ambulance smoothly along route (demo speed: completes full trip in ~30 seconds)
    if step is not None:
        progress = step
    else:
        elapsed_sec = max(0.0, datetime.now(timezone.utc).timestamp() - route["started_epoch"])
        progress = min(1.0, elapsed_sec / 30.0)

    cur_lat = round(route["base_lat"] + (route["patient_lat"] - route["base_lat"]) * progress, 5)
    cur_lon = round(route["base_lon"] + (route["patient_lon"] - route["base_lon"]) * progress, 5)
    rem_km = round(route["total_distance_km"] * (1.0 - progress), 2)
    rem_eta = round(route["eta_minutes"] * (1.0 - progress), 1)

    if progress >= 0.99:
        status = "ON_SCENE"
    elif progress >= 0.75:
        status = "ARRIVING"
    elif progress >= 0.10:
        status = "EN_ROUTE"
    else:
        status = "DISPATCHED"

    route.update(
        {
            "ambulance_lat": cur_lat,
            "ambulance_lon": cur_lon,
            "distance_km": rem_km,
            "eta_minutes": rem_eta,
            "progress_pct": round(progress * 100.0, 1),
            "status": status,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    store.save_ambulance_dispatch(route)
    return route


@app.post("/api/gov/asha-report")
def submit_gov_asha_report(req: GovAshaLogRequest) -> dict[str, Any]:
    """Record an ASHA worker encounter for NHM ASHA-Soft / ABDM HMIS synchronization."""
    rec = store.record_gov_asha_log(
        asha_worker_id=req.asha_worker_id,
        patient_id=req.patient_id,
        patient_name=req.patient_name,
        village=req.village,
        triage_level=req.triage_level,
        activity_type=req.activity_type,
        abha_id=req.abha_id,
        visit_id=req.visit_id,
        patient_lat=req.patient_lat,
        patient_lon=req.patient_lon,
        log_id=req.log_id,
    )
    receipt = f"NHM-REC-{uuid.uuid4().hex[:8].upper()}"
    synced = store.mark_gov_log_synced(rec["log_id"], receipt)
    return {
        "synced": True,
        "portal": "NHM-ASHA-Soft / ABDM-Gateway",
        "gov_receipt_id": receipt,
        "record": synced,
    }


@app.get("/api/gov/asha-reports")
def list_gov_asha_reports() -> list[dict[str, Any]]:
    return store.list_gov_asha_logs()
