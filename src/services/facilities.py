"""Offline rural health facility finder with Haversine routing & capability matching."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import requests

from src.schema import TriageLevel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FACILITIES_PATH = PROJECT_ROOT / "data" / "facilities" / "rural_facilities.json"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return round(2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a)), 2)


def estimate_eta_minutes(distance_km: float, speed_kmh: float = 34.0) -> float:
    return round(max(2.0, (distance_km / max(5.0, speed_kmh)) * 60.0), 1)


def load_facilities(path: Path = DEFAULT_FACILITIES_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def required_capabilities_for_case(triage_level: TriageLevel, rule_ids: list[str]) -> list[str]:
    caps: list[str] = []
    if triage_level == TriageLevel.EMERGENCY:
        caps.append("EMERGENCY_24X7")
    if any(r in rule_ids for r in ("RF_ENVENOMATION_POISON",)):
        caps.append("ASV")
    if any(r in rule_ids for r in ("RF_STROKE_FAST", "RF_CHEST_PAIN")):
        caps.append("CT_STROKE")
    if any(r in rule_ids for r in ("RF_MATERNAL_HEMORRHAGE", "RF_PREGNANCY_PREECLAMPSIA")):
        caps.append("CEmOC_DELIVERY")
    if any(r in rule_ids for r in ("VT_NEONATAL_FEVER_HYPOTHERMIA", "RF_PEDIATRIC_DANGER")):
        caps.append("SNCU")
    if any(r in rule_ids for r in ("UR_TB_SUSPECT",)):
        caps.append("TB_DMC")
    return caps


def recommend_facilities(
    patient_lat: float,
    patient_lon: float,
    triage_level: TriageLevel,
    rule_ids: list[str] | None = None,
    limit: int = 5,
    facilities_path: Path = DEFAULT_FACILITIES_PATH,
) -> list[dict[str, Any]]:
    """Rank offline rural health facilities by capability match and Haversine distance."""
    rule_ids = rule_ids or []
    req_caps = required_capabilities_for_case(triage_level, rule_ids)
    facilities = load_facilities(facilities_path)

    ranked: list[dict[str, Any]] = []
    for fac in facilities:
        dist = haversine_km(patient_lat, patient_lon, fac["lat"], fac["lon"])
        eta = estimate_eta_minutes(dist, speed_kmh=36.0 if triage_level == TriageLevel.EMERGENCY else 22.0)
        fac_caps = set(fac.get("capabilities", []))
        matched = [c for c in req_caps if c in fac_caps]
        missing = [c for c in req_caps if c not in fac_caps]

        # Score: capability mismatches heavily penalized for emergencies
        penalty = len(missing) * (40.0 if triage_level == TriageLevel.EMERGENCY else 8.0)
        score = dist + penalty

        item = dict(fac)
        item["distance_km"] = dist
        item["eta_minutes"] = eta
        item["matched_capabilities"] = matched
        item["missing_capabilities"] = missing
        item["capability_match"] = len(missing) == 0
        item["_score"] = score
        ranked.append(item)

    ranked.sort(key=lambda x: x["_score"])
    for item in ranked:
        item.pop("_score", None)
    return ranked[:limit]


def fetch_live_nearby_facilities(
    patient_lat: float,
    patient_lon: float,
    triage_level: TriageLevel = TriageLevel.ROUTINE,
    radius_km: float = 10.0,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Fetch real nearby hospitals/clinics via OpenStreetMap Nominatim + Photon (zero API key needed)."""
    headers = {"User-Agent": "GraminTriageSLM/1.0 (rural-triage-research)"}
    delta = max(0.04, radius_km / 111.0)
    speed = 36.0 if triage_level == TriageLevel.EMERGENCY else 24.0
    raw_places: list[tuple[str, str, float, float, str, str, str]] = []

    try:
        r = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={
                "q": "hospital",
                "format": "jsonv2",
                "limit": max(limit * 2, 10),
                "viewbox": f"{patient_lon - delta},{patient_lat + delta},{patient_lon + delta},{patient_lat - delta}",
                "bounded": 1,
                "extratags": 1,
            },
            headers=headers,
            timeout=8,
        )
        if r.status_code == 200:
            for item in r.json():
                name = str(item.get("name") or item.get("display_name", "").split(",")[0]).strip()
                if not name:
                    continue
                extra = item.get("extratags") or {}
                raw_places.append((
                    f"OSM_{item.get('osm_id', len(raw_places))}",
                    name,
                    float(item["lat"]),
                    float(item["lon"]),
                    str(extra.get("phone") or extra.get("contact:phone") or "").strip(),
                    str(extra.get("opening_hours") or "24x7 / OPD").strip(),
                    str(item.get("type") or "HOSPITAL").upper(),
                ))
    except Exception:
        pass

    if not raw_places:
        try:
            r2 = requests.get(
                "https://photon.komoot.io/api/",
                params={"q": "hospital", "lat": patient_lat, "lon": patient_lon, "limit": max(limit * 2, 10)},
                headers=headers,
                timeout=8,
            )
            if r2.status_code == 200:
                for idx, feat in enumerate(r2.json().get("features", [])):
                    props = feat.get("properties") or {}
                    coords = (feat.get("geometry") or {}).get("coordinates") or []
                    name = str(props.get("name") or "").strip()
                    if not name or len(coords) < 2:
                        continue
                    raw_places.append((
                        f"OSM_PH_{props.get('osm_id', idx)}",
                        name,
                        float(coords[1]),
                        float(coords[0]),
                        "",
                        "24x7 / OPD",
                        str(props.get("osm_value") or "HOSPITAL").upper(),
                    ))
        except Exception:
            pass

    results: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for fid, name, lat, lon, phone, hours, tier in raw_places:
        if name.lower() in seen_names:
            continue
        seen_names.add(name.lower())
        dist = haversine_km(patient_lat, patient_lon, lat, lon)
        if dist > max(radius_km * 2.0, 25.0):
            continue
        eta = estimate_eta_minutes(dist, speed_kmh=speed)
        results.append(
            {
                "facility_id": fid,
                "name": name,
                "tier": tier,
                "lat": lat,
                "lon": lon,
                "distance_km": dist,
                "eta_minutes": eta,
                "duty_doctor": "Duty Medical Officer",
                "opd_hours": hours,
                "phone": phone or "Check Maps / 108",
                "capabilities": ["OPD", "EMERGENCY_24X7"] if "HOSPITAL" in tier else ["OPD"],
                "capability_match": True,
                "source": "OpenStreetMap Live",
            }
        )
    results.sort(key=lambda x: x["distance_km"])
    return results[:limit]
