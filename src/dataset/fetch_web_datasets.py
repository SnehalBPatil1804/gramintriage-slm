"""Live public medical dataset fetcher & normalizer for GraminTriage-SLM.

Fetches real open-access clinical symptom and triage datasets directly from
HuggingFace's Datasets Server REST API:
  1. `sweatSmile/medical-symptom-triage` (1,390 structured clinical triage cases)
  2. `gretelai/symptom_to_diagnosis` (1,065 Apache-2.0 patient symptom->diagnosis cases)

Normalizes downloaded rows into GraminTriage's 4-tier ChatML format
(`EMERGENCY`, `URGENT`, `ROUTINE`, `SELF_CARE`) and applies deterministic
red-flag safety checks to prevent unsafe labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.safety.guardrails import evaluate_deterministic_rules
from src.schema import (
    PatientVitals,
    TriageLevel,
    TriageRequest,
    TriageResponse,
    format_chatml_messages,
    format_first_aid_chatml,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEB_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "web"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

HF_ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"
HF_SIZE_ENDPOINT = "https://datasets-server.huggingface.co/size"
HF_PARQUET_ENDPOINT = "https://datasets-server.huggingface.co/parquet"

# Clinical acuity mapping for the 22 diagnoses in gretelai/symptom_to_diagnosis
DIAGNOSIS_TRIAGE_MAP: dict[str, tuple[TriageLevel, str]] = {
    "pneumonia": (TriageLevel.URGENT, "Suspected pneumonia requires same-day medical evaluation, pulse oximetry, and antibiotics."),
    "dengue": (TriageLevel.URGENT, "Suspected dengue requires same-day PHC CBC/platelet check and warning-sign monitoring."),
    "malaria": (TriageLevel.URGENT, "Suspected malaria requires same-day RDT/smear testing and prompt antimalarial therapy."),
    "typhoid": (TriageLevel.URGENT, "Suspected enteric fever requires medical assessment and targeted antibiotic therapy."),
    "jaundice": (TriageLevel.URGENT, "Jaundice requires same-day evaluation for viral hepatitis, biliary obstruction, or hemolysis."),
    "drug reaction": (TriageLevel.URGENT, "Adverse drug reaction needs prompt physician review to stop offending drug and rule out anaphylaxis/SJS."),
    "bronchial asthma": (TriageLevel.URGENT, "Acute asthma symptoms require same-day bronchodilator assessment and oxygenation check."),
    "urinary tract infection": (TriageLevel.ROUTINE, "Uncomplicated UTI symptoms warrant PHC OPD urine test and antibiotic prescription within 1-2 days."),
    "peptic ulcer disease": (TriageLevel.ROUTINE, "Suspected peptic ulcer requires OPD physician assessment and acid suppression; escalate if GI bleeding."),
    "hypertension": (TriageLevel.ROUTINE, "Elevated blood pressure symptoms warrant PHC NCD clinic BP check and medication review."),
    "diabetes": (TriageLevel.ROUTINE, "Hyperglycemic symptoms warrant PHC blood glucose testing and glycemic management."),
    "migraine": (TriageLevel.ROUTINE, "Recurrent migraine headaches without neurological red flags warrant OPD management."),
    "cervical spondylosis": (TriageLevel.ROUTINE, "Chronic neck/radicular pain without acute paralysis warrants routine OPD physiotherapy/review."),
    "arthritis": (TriageLevel.ROUTINE, "Joint pain and stiffness without acute septic joint signs warrant routine OPD evaluation."),
    "gastroesophageal reflux disease": (TriageLevel.SELF_CARE, "Mild acid reflux without cardiac chest pain can start with dietary precautions and antacids."),
    "common cold": (TriageLevel.SELF_CARE, "Uncomplicated viral upper respiratory symptoms respond to rest, fluids, and symptom monitoring."),
    "allergy": (TriageLevel.SELF_CARE, "Mild allergic rhinitis/skin irritation without airway swelling can be managed conservatively."),
    "fungal infection": (TriageLevel.SELF_CARE, "Localized superficial fungal skin infection responds to hygiene and topical antifungals."),
    "psoriasis": (TriageLevel.ROUTINE, "Chronic scaly plaques warrant routine dermatology/PHC OPD follow-up."),
    "impetigo": (TriageLevel.ROUTINE, "Localized bacterial skin sores warrant routine OPD topical/oral antibiotic care."),
    "chicken pox": (TriageLevel.ROUTINE, "Suspected varicella requires isolation advice, supportive fever care, and OPD monitoring for secondary infection."),
    "varicose veins": (TriageLevel.ROUTINE, "Chronic venous insufficiency without acute ulcer bleeding warrants routine OPD evaluation."),
    "dimorphic hemorrhoids": (TriageLevel.ROUTINE, "Hemorrhoids without heavy bleeding or severe anemia warrant routine OPD review."),
}


def _http_get_json(url: str, retries: int = 5) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "GraminTriage-SLM/1.0 (Academic Research Dataset Builder)"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_err = exc
            wait = 5.0 * (attempt + 1) if exc.code == 429 else 1.5 * (attempt + 1)
            time.sleep(wait)
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {url}: {last_err}")


def fetch_hf_split(dataset: str, config: str, split: str, max_rows: int | None = None) -> list[dict[str, Any]]:
    """Download all rows of a HuggingFace dataset split (Parquet single-shot preferred)."""
    # Fast single-request Parquet path avoids datasets-server pagination rate limits
    try:
        import io
        import pandas as pd

        pq_meta = _http_get_json(f"{HF_PARQUET_ENDPOINT}?dataset={urllib.parse.quote(dataset)}")
        urls = [
            p["url"]
            for p in pq_meta.get("parquet_files", [])
            if p.get("config") == config and p.get("split") == split
        ]
        if urls:
            frames = []
            for u in urls:
                req = urllib.request.Request(u, headers={"User-Agent": "GraminTriage-SLM/1.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    frames.append(pd.read_parquet(io.BytesIO(resp.read())))
            df = pd.concat(frames, ignore_index=True)
            if max_rows:
                df = df.head(max_rows)
            return df.to_dict(orient="records")
    except Exception:
        pass

    size_url = f"{HF_SIZE_ENDPOINT}?dataset={urllib.parse.quote(dataset)}"
    size_info = _http_get_json(size_url)
    split_rows = None
    for s in size_info.get("size", {}).get("splits", []):
        if s.get("config") == config and s.get("split") == split:
            split_rows = int(s["num_rows"])
            break
    if split_rows is None:
        raise ValueError(f"Split {config}/{split} not found for {dataset}")

    target_total = min(split_rows, max_rows) if max_rows else split_rows
    collected: list[dict[str, Any]] = []
    offset = 0
    page_size = 100

    while offset < target_total:
        length = min(page_size, target_total - offset)
        url = (
            f"{HF_ROWS_ENDPOINT}?dataset={urllib.parse.quote(dataset)}"
            f"&config={urllib.parse.quote(config)}&split={urllib.parse.quote(split)}"
            f"&offset={offset}&length={length}"
        )
        payload = _http_get_json(url)
        rows = payload.get("rows", [])
        if not rows:
            break
        for item in rows:
            collected.append(item["row"])
        offset += len(rows)
        time.sleep(0.35)
    return collected


def _extract_bullets(markdown_text: str, section_header: str) -> list[str]:
    pattern = rf"\*\*{re.escape(section_header)}:\*\*\s*(.*?)(?=\n\*\*|\Z)"
    m = re.search(pattern, markdown_text, flags=re.DOTALL | re.IGNORECASE)
    if not m:
        return []
    lines = [re.sub(r"^[•\-\*\d\.\s]+", "", ln).strip() for ln in m.group(1).splitlines()]
    return [ln for ln in lines if ln]


def _extract_paragraph(markdown_text: str, section_header: str) -> str:
    pattern = rf"\*\*{re.escape(section_header)}:\*\*\s*(.*?)(?=\n\*\*|\Z)"
    m = re.search(pattern, markdown_text, flags=re.DOTALL | re.IGNORECASE)
    return " ".join(m.group(1).split()).strip() if m else ""


def _parse_age_sex_from_text(text: str) -> tuple[float, str, bool]:
    age = 35.0
    m_yr = re.search(r"\b(\d{1,3})\s*[- ]?(?:year|yr)s?[- ]?old\b", text, flags=re.IGNORECASE)
    m_mo = re.search(r"\b(\d{1,2})\s*[- ]?month[- ]?old\b", text, flags=re.IGNORECASE)
    if m_yr:
        age = float(int(m_yr.group(1)))
    elif m_mo:
        age = round(int(m_mo.group(1)) / 12.0, 2)

    sex = "Female" if re.search(r"\b(female|woman|girl|pregnant|she|her)\b", text, flags=re.IGNORECASE) else "Male"
    pregnant = bool(re.search(r"\bpregnant|pregnancy|trimester|postpartum\b", text, flags=re.IGNORECASE))
    if pregnant:
        sex = "Female"
    return age, sex, pregnant


def _default_actions_for_level(level: TriageLevel, specialty: str = "Medical Officer") -> tuple[list[str], list[str]]:
    if level == TriageLevel.EMERGENCY:
        return (
            [
                "Call 108 ambulance immediately and arrange urgent transfer to CHC/District Hospital.",
                f"Alert receiving emergency/{specialty} team and monitor airway, breathing, and vitals.",
            ],
            [
                "तुरंत 108 एम्बुलेंस बुलाएं और मरीज को नजदीकी CHC या जिला अस्पताल रेफर करें।",
                "रास्ते में सांस, होश और वाइटल्स की लगातार निगरानी रखें।",
            ],
        )
    if level == TriageLevel.URGENT:
        return (
            [
                f"Refer to PHC/CHC {specialty} Medical Officer today (within 6-24 hours).",
                "Instruct patient/family to call 108 immediately if red-flag symptoms worsen.",
            ],
            [
                "आज ही नजदीकी PHC/CHC डॉक्टर को दिखाएं।",
                "यदि कोई गंभीर लक्षण बढ़े तो तुरंत 108 एम्बुलेंस से अस्पताल ले जाएं।",
            ],
        )
    if level == TriageLevel.ROUTINE:
        return (
            [
                f"Schedule Sub-Center / PHC OPD evaluation ({specialty}) within 2-3 days.",
                "Advise hydration, medication adherence, and watch for warning signs.",
            ],
            [
                "2-3 दिन के भीतर उप-स्वास्थ्य केंद्र या PHC OPD में जांच कराएं।",
                "पर्याप्त पानी पिएं और खतरे के लक्षण दिखने पर तुरंत केंद्र आएं।",
            ],
        )
    return (
        [
            "Provide supportive home-care counseling and ASHA follow-up in 48 hours.",
            "Advise immediate clinic visit if high fever, severe pain, or breathlessness appears.",
        ],
        [
            "घर पर आराम और देखभाल की सलाह दें; 48 घंटे में आशा द्वारा फॉलो-अप करें।",
            "तेज बुखार, गंभीर दर्द या सांस की तकलीफ होने पर तुरंत PHC जाएं।",
        ],
    )


def convert_sweatsmile_row(row: dict[str, Any], idx: int, split_name: str) -> dict[str, Any]:
    raw_input = str(row.get("input", "")).strip()
    raw_output = str(row.get("output", "")).strip()
    raw_urgency = str(row.get("urgency", "")).strip().lower()
    specialty = str(row.get("specialty", "General Medicine")).strip()

    urgency_map = {
        "emergency": TriageLevel.EMERGENCY,
        "critical": TriageLevel.EMERGENCY,
        "urgent": TriageLevel.URGENT,
        "high": TriageLevel.URGENT,
        "semi-urgent": TriageLevel.URGENT,
        "moderate": TriageLevel.ROUTINE,
        "medium": TriageLevel.ROUTINE,
        "routine": TriageLevel.ROUTINE,
        "non-urgent": TriageLevel.SELF_CARE,
        "low": TriageLevel.SELF_CARE,
        "self-care": TriageLevel.SELF_CARE,
    }
    level = urgency_map.get(raw_urgency, TriageLevel.URGENT)

    sym_match = re.search(r"Patient Symptoms:\s*(.*?)(?=\nDemographics:|\nDuration:|\Z)", raw_input, flags=re.DOTALL | re.IGNORECASE)
    symptoms_clean = sym_match.group(1).strip() if sym_match else raw_input
    age, sex, pregnant = _parse_age_sex_from_text(raw_input)

    dur = 1.0
    m_dur = re.search(r"(\d+(?:\.\d+)?)\s*(day|week|hour|month)", raw_input, flags=re.IGNORECASE)
    if m_dur:
        val = float(m_dur.group(1))
        unit = m_dur.group(2).lower()
        if unit.startswith("hour"):
            dur = round(max(0.1, val / 24.0), 1)
        elif unit.startswith("week"):
            dur = round(val * 7.0, 1)
        elif unit.startswith("month"):
            dur = round(val * 30.0, 1)
        else:
            dur = val

    req = TriageRequest(
        age_years=age,
        sex=sex,
        symptoms=symptoms_clean,
        duration_days=dur,
        pregnant=pregnant,
        vitals=PatientVitals(),
        language="en",
        case_id=f"WEB_SS_{split_name.upper()}_{idx:04d}",
        category=specialty.lower().replace(" ", "_"),
    )

    # Upward-only clinical rule verification on web labels
    hits = evaluate_deterministic_rules(req)
    if hits:
        rule_max = max(hits, key=lambda h: h.target_level.severity_rank).target_level
        if rule_max.severity_rank > level.severity_rank:
            level = rule_max

    red_flags = _extract_bullets(raw_output, "Red Flags")[:4]
    questions = _extract_bullets(raw_output, "Critical Questions")[:3]
    reasoning = _extract_paragraph(raw_output, "Clinical Reasoning") or f"Specialty: {specialty}. Triage priority: {level.value}."
    act_en, act_hi = _default_actions_for_level(level, specialty)

    resp = TriageResponse(
        triage_level=level,
        red_flags_detected=red_flags,
        clinical_reasoning=reasoning,
        recommended_actions_en=act_en,
        recommended_actions_hi=act_hi,
        follow_up_questions=questions,
    )
    return {
        "case_id": req.case_id,
        "source_dataset": "sweatSmile/medical-symptom-triage",
        "source_split": split_name,
        "category": req.category,
        "language": "en",
        "triage_level": level.value,
        "request": asdict(req),
        "ground_truth": resp.to_dict(),
        "messages": format_chatml_messages(req, resp),
    }


def convert_gretel_row(row: dict[str, Any], idx: int, split_name: str) -> dict[str, Any]:
    symptoms = str(row.get("input_text", "")).strip()
    diagnosis = str(row.get("output_text", "")).strip().lower()
    level, base_reason = DIAGNOSIS_TRIAGE_MAP.get(
        diagnosis,
        (TriageLevel.ROUTINE, f"Reported symptoms associated with {diagnosis}; evaluate at PHC OPD."),
    )
    age, sex, pregnant = _parse_age_sex_from_text(symptoms)

    req = TriageRequest(
        age_years=age,
        sex=sex,
        symptoms=symptoms,
        duration_days=2.0,
        pregnant=pregnant,
        vitals=PatientVitals(),
        language="en",
        case_id=f"WEB_GR_{split_name.upper()}_{idx:04d}",
        category=diagnosis.replace(" ", "_"),
    )

    red_flags: list[str] = []
    hits = evaluate_deterministic_rules(req)
    if hits:
        rule_max = max(hits, key=lambda h: h.target_level.severity_rank).target_level
        if rule_max.severity_rank > level.severity_rank:
            level = rule_max
        red_flags = [h.reason_en for h in hits]

    act_en, act_hi = _default_actions_for_level(level)
    resp = TriageResponse(
        triage_level=level,
        red_flags_detected=red_flags,
        clinical_reasoning=f"Possible condition: {diagnosis.title()}. {base_reason}",
        recommended_actions_en=act_en,
        recommended_actions_hi=act_hi,
        follow_up_questions=["Verify fever, SpO2, BP, and symptom onset duration."],
    )
    return {
        "case_id": req.case_id,
        "source_dataset": "gretelai/symptom_to_diagnosis",
        "source_split": split_name,
        "category": req.category,
        "language": "en",
        "triage_level": level.value,
        "request": asdict(req),
        "ground_truth": resp.to_dict(),
        "messages": format_chatml_messages(req, resp),
    }


def fetch_and_save_web_datasets(max_per_split: int | None = None) -> dict[str, Any]:
    """Download real web datasets, save raw snapshots, and normalize to GraminTriage JSONL."""
    WEB_RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    ss_train = fetch_hf_split("sweatSmile/medical-symptom-triage", "default", "train", max_per_split)
    ss_val = fetch_hf_split("sweatSmile/medical-symptom-triage", "default", "validation", max_per_split)
    gr_train = fetch_hf_split("gretelai/symptom_to_diagnosis", "default", "train", max_per_split)
    gr_test = fetch_hf_split("gretelai/symptom_to_diagnosis", "default", "test", max_per_split)

    def _dump_raw(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _dump_raw(WEB_RAW_DIR / "sweatsmile_train.jsonl", ss_train)
    _dump_raw(WEB_RAW_DIR / "sweatsmile_val.jsonl", ss_val)
    _dump_raw(WEB_RAW_DIR / "gretel_train.jsonl", gr_train)
    _dump_raw(WEB_RAW_DIR / "gretel_test.jsonl", gr_test)

    web_train = [convert_sweatsmile_row(r, i, "train") for i, r in enumerate(ss_train, 1)]
    web_train.extend(convert_gretel_row(r, i, "train") for i, r in enumerate(gr_train, 1))

    web_val = [convert_sweatsmile_row(r, i, "val") for i, r in enumerate(ss_val, 1)]
    web_eval = [convert_gretel_row(r, i, "test") for i, r in enumerate(gr_test, 1)]

    def _write_chatml(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"case_id": r["case_id"], "messages": r["messages"]}, ensure_ascii=False) + "\n")

    def _write_full(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_chatml(PROCESSED_DIR / "web_train.jsonl", web_train)
    _write_chatml(PROCESSED_DIR / "web_val.jsonl", web_val)
    _write_full(PROCESSED_DIR / "web_eval.jsonl", web_eval)

    summary = {
        "sources": [
            "sweatSmile/medical-symptom-triage",
            "gretelai/symptom_to_diagnosis",
        ],
        "web_train_count": len(web_train),
        "web_val_count": len(web_val),
        "web_eval_count": len(web_eval),
        "triage_distribution_web_train": {
            lvl.value: sum(1 for r in web_train if r["triage_level"] == lvl.value)
            for lvl in TriageLevel
        },
    }
    (WEB_RAW_DIR / "web_dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def load_kaggle_first_aid_files(kaggle_dir: Path | None = None) -> list[dict[str, str]]:
    """Load optional Kaggle `elvisblitti/first-aid` CSV/JSON files if placed locally."""
    kdir = kaggle_dir or (WEB_RAW_DIR / "kaggle_first_aid")
    if not kdir.exists():
        return []

    pairs: list[dict[str, str]] = []
    for csv_path in sorted(kdir.glob("*.csv")):
        with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                norm = {str(k).strip().lower(): str(v).strip() for k, v in row.items() if k}
                q = norm.get("question") or norm.get("prompt") or norm.get("patterns") or norm.get("input") or ""
                a = norm.get("answer") or norm.get("response") or norm.get("responses") or norm.get("output") or ""
                if q and a:
                    pairs.append({"question": q, "answer": a, "source": "kaggle:elvisblitti/first-aid"})

    for json_path in sorted(kdir.glob("*.json")):
        try:
            obj = json.loads(json_path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        items = obj.get("intents", obj) if isinstance(obj, dict) else obj
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            if "patterns" in item and "responses" in item:
                pats = item.get("patterns") or []
                resps = item.get("responses") or []
                if pats and resps:
                    ans = " ".join(str(r).strip() for r in resps if str(r).strip())
                    for p in pats:
                        if str(p).strip() and ans:
                            pairs.append({"question": str(p).strip(), "answer": ans, "source": "kaggle:elvisblitti/first-aid"})
            else:
                q = str(item.get("question") or item.get("prompt") or "").strip()
                a = str(item.get("answer") or item.get("response") or "").strip()
                if q and a:
                    pairs.append({"question": q, "answer": a, "source": "kaggle:elvisblitti/first-aid"})
    return pairs


def build_first_aid_fts_index(pairs: list[dict[str, str]], db_path: Path | None = None) -> Path:
    """Create a fast offline SQLite FTS5 knowledge base for instant first-aid Q&A fallback."""
    target = db_path or (PROJECT_ROOT / "data" / "first_aid_kb.db")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    conn = sqlite3.connect(str(target))
    try:
        conn.execute("CREATE VIRTUAL TABLE first_aid_fts USING fts5(question, answer, source)")
        conn.executemany(
            "INSERT INTO first_aid_fts (question, answer, source) VALUES (?, ?, ?)",
            [(p["question"], p["answer"], p["source"]) for p in pairs],
        )
        conn.commit()
    finally:
        conn.close()
    return target


def fetch_first_aid_datasets(max_per_split: int | None = None, seed: int = 42) -> dict[str, Any]:
    """Fetch `i-am-mushfiq/FirstAidQA` + optional Kaggle `elvisblitti/first-aid`."""
    WEB_RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    fa_rows = fetch_hf_split("i-am-mushfiq/FirstAidQA", "default", "train", max_per_split)
    raw_fa_path = WEB_RAW_DIR / "firstaid_qa.jsonl"
    with raw_fa_path.open("w", encoding="utf-8") as f:
        for r in fa_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dedup: dict[str, dict[str, str]] = {}
    for r in fa_rows:
        q = str(r.get("question", "")).strip()
        a = str(r.get("answer", "")).strip()
        if q and a:
            dedup[q.lower()] = {"question": q, "answer": a, "source": "hf:i-am-mushfiq/FirstAidQA"}

    kaggle_pairs = load_kaggle_first_aid_files()
    for p in kaggle_pairs:
        dedup[p["question"].lower()] = p

    all_pairs = list(dedup.values())
    rng = random.Random(seed)
    rng.shuffle(all_pairs)

    val_size = max(1, int(len(all_pairs) * 0.08))
    val_pairs = all_pairs[:val_size]
    train_pairs = all_pairs[val_size:]

    def _write_fa(path: Path, items: list[dict[str, str]], prefix: str) -> None:
        with path.open("w", encoding="utf-8") as f:
            for idx, item in enumerate(items, 1):
                rec = {
                    "case_id": f"{prefix}_{idx:05d}",
                    "task": "first_aid_qa",
                    "source": item["source"],
                    "messages": format_first_aid_chatml(item["question"], item["answer"]),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    _write_fa(PROCESSED_DIR / "first_aid_train.jsonl", train_pairs, "FA_TR")
    _write_fa(PROCESSED_DIR / "first_aid_val.jsonl", val_pairs, "FA_VA")
    kb_path = build_first_aid_fts_index(all_pairs)

    summary = {
        "hf_firstaid_qa_rows": len(fa_rows),
        "kaggle_first_aid_rows": len(kaggle_pairs),
        "dedup_total": len(all_pairs),
        "first_aid_train": len(train_pairs),
        "first_aid_val": len(val_pairs),
        "fts_db": str(kb_path),
    }
    (WEB_RAW_DIR / "first_aid_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch live medical triage & First-Aid datasets from HuggingFace")
    parser.add_argument("--max-per-split", type=int, default=None, help="Optional cap per split for quick tests")
    parser.add_argument("--first-aid-only", action="store_true", help="Only fetch/build FirstAidQA + Kaggle First-Aid")
    args = parser.parse_args()
    out: dict[str, Any] = {}
    if not args.first_aid_only:
        out["triage_web"] = fetch_and_save_web_datasets(max_per_split=args.max_per_split)
    out["first_aid"] = fetch_first_aid_datasets(max_per_split=args.max_per_split)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
