"""Fine-grained clinical domain & bilingual (EN vs HI) breakdown for real GGUF runs."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from src.safety.guardrails import apply_safety_guardrail
from src.schema import PatientVitals, TriageLevel, TriageRequest, parse_triage_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_FILE = PROJECT_ROOT / "data" / "processed" / "eval_benchmark.jsonl"
RUNS_DIR = PROJECT_ROOT / "results" / "runs"
OUT_DIR = PROJECT_ROOT / "results"


def compute_subgroup_metrics(
    pred_file: Path,
    eval_file: Path = EVAL_FILE,
    group_key: str = "language",
) -> pd.DataFrame:
    eval_gt = {
        r["case_id"]: r
        for r in (json.loads(l) for l in eval_file.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    preds = {
        r["case_id"]: r
        for r in (json.loads(l) for l in pred_file.read_text(encoding="utf-8").splitlines() if l.strip())
    }

    buckets: dict[str, list[tuple[str, str, str, bool]]] = defaultdict(list)
    for cid, gt in eval_gt.items():
        if cid not in preds:
            continue
        req_d = gt["request"]
        req = TriageRequest(
            age_years=req_d["age_years"],
            sex=req_d["sex"],
            symptoms=req_d["symptoms"],
            duration_days=req_d["duration_days"],
            pregnant=req_d["pregnant"],
            vitals=PatientVitals(**req_d["vitals"]),
            language=req_d["language"],
            case_id=cid,
            category=gt["category"],
        )
        raw_resp, json_ok = parse_triage_json(preds[cid]["raw_output"])
        slm_pred = raw_resp.triage_level.value
        hyb_resp = apply_safety_guardrail(raw_resp, req)
        hyb_pred = hyb_resp.triage_level.value
        grp = str(gt[group_key])
        buckets[grp].append((gt["triage_level"], slm_pred, hyb_pred, json_ok))

    rank_map = {lvl.value: lvl.severity_rank for lvl in TriageLevel}
    records: list[dict[str, Any]] = []
    for grp, items in sorted(buckets.items()):
        n = len(items)
        em_items = [x for x in items if x[0] == TriageLevel.EMERGENCY.value]
        slm_acc = sum(1 for t, s, _, _ in items if t == s) / n * 100.0
        hyb_acc = sum(1 for t, _, h, _ in items if t == h) / n * 100.0
        slm_utr = sum(1 for t, s, _, _ in items if rank_map[s] < rank_map[t]) / n * 100.0
        hyb_utr = sum(1 for t, _, h, _ in items if rank_map[h] < rank_map[t]) / n * 100.0
        slm_em_rec = (
            sum(1 for t, s, _, _ in em_items if s == TriageLevel.EMERGENCY.value) / len(em_items) * 100.0
            if em_items
            else None
        )
        hyb_em_rec = (
            sum(1 for t, _, h, _ in em_items if h == TriageLevel.EMERGENCY.value) / len(em_items) * 100.0
            if em_items
            else None
        )
        json_val = sum(1 for _, _, _, ok in items if ok) / n * 100.0
        records.append(
            {
                group_key: grp,
                "n_cases": n,
                "n_emergency": len(em_items),
                "slm_accuracy_pct": round(slm_acc, 2),
                "hybrid_accuracy_pct": round(hyb_acc, 2),
                "slm_utr_pct": round(slm_utr, 2),
                "hybrid_utr_pct": round(hyb_utr, 2),
                "slm_em_recall_pct": round(slm_em_rec, 2) if slm_em_rec is not None else None,
                "hybrid_em_recall_pct": round(hyb_em_rec, 2) if hyb_em_rec is not None else None,
                "json_validity_pct": round(json_val, 2),
            }
        )
    return pd.DataFrame(records)


def main() -> None:
    q4_file = RUNS_DIR / "q4_k_m_predictions.jsonl"
    if not q4_file.exists():
        raise FileNotFoundError(f"Missing {q4_file}")

    lang_df = compute_subgroup_metrics(q4_file, group_key="language")
    cat_df = compute_subgroup_metrics(q4_file, group_key="category")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lang_df.to_csv(OUT_DIR / "q4km_language_breakdown.csv", index=False)
    cat_df.to_csv(OUT_DIR / "q4km_domain_breakdown.csv", index=False)
    print("=== Q4_K_M Bilingual Parity (EN vs HI) ===")
    print(lang_df.to_string(index=False))
    print("\n=== Q4_K_M Clinical Domain Breakdown ===")
    print(cat_df.to_string(index=False))


if __name__ == "__main__":
    main()
