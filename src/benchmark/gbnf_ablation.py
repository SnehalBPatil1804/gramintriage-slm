"""Empirical GBNF grammar-constrained decoding ablation on Q4_K_M JSON failures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.inference.local_runner import LocalTriageEngine
from src.safety.guardrails import apply_safety_guardrail
from src.schema import PatientVitals, TriageRequest, parse_triage_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_FILE = PROJECT_ROOT / "data" / "processed" / "eval_benchmark.jsonl"
Q4_RUN_FILE = PROJECT_ROOT / "results" / "runs" / "q4_k_m_predictions.jsonl"
GGUF_PATH = PROJECT_ROOT / "artifacts" / "gguf" / "gramin-triage-qwen2.5-1.5b-q4_k_m.gguf"
OUT_DIR = PROJECT_ROOT / "results"


def run_gbnf_ablation() -> dict[str, Any]:
    eval_gt = {
        r["case_id"]: r
        for r in (json.loads(l) for l in EVAL_FILE.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    q4_rows = [json.loads(l) for l in Q4_RUN_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]

    failed_cases: list[dict[str, Any]] = []
    for row in q4_rows:
        _, valid = parse_triage_json(row["raw_output"])
        if not valid and row["case_id"] in eval_gt:
            failed_cases.append(row)

    print(f"Found {len(failed_cases)} unconstrained Q4_K_M JSON failures out of {len(q4_rows)} cases.")
    engine = LocalTriageEngine(gguf_path=GGUF_PATH, use_grammar=True, n_threads=4)
    if engine.backend == "protocol_fallback":
        raise RuntimeError(f"Real GGUF runner not active; verify {GGUF_PATH} and llama-completion.exe")

    details: list[dict[str, Any]] = []
    for row in failed_cases:
        cid = row["case_id"]
        gt = eval_gt[cid]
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

        # Unconstrained raw prediction
        un_resp, _ = parse_triage_json(row["raw_output"])
        un_hyb = apply_safety_guardrail(un_resp, req)

        # GBNF-constrained real prediction
        gb_resp, meta = engine.predict(req, enable_guardrail=False)
        gb_valid = gb_resp.json_valid
        gb_slm_level = gb_resp.triage_level.value
        gb_hyb = apply_safety_guardrail(gb_resp, req)

        details.append(
            {
                "case_id": cid,
                "language": gt["language"],
                "true_level": gt["triage_level"],
                "unconstrained_json_valid": False,
                "unconstrained_fallback_level": un_hyb.triage_level.value,
                "gbnf_json_valid": gb_valid,
                "gbnf_slm_level": gb_slm_level,
                "gbnf_hybrid_level": gb_hyb.triage_level.value,
                "gbnf_correct_slm": gb_slm_level == gt["triage_level"],
                "gbnf_correct_hybrid": gb_hyb.triage_level.value == gt["triage_level"],
                "latency_ms": gb_resp.latency_ms,
                "tokens_per_sec": gb_resp.tokens_per_sec,
            }
        )
        print(
            f"  [{cid}] True={gt['triage_level']} | GBNF_Valid={gb_valid} | "
            f"SLM={gb_slm_level} | Hybrid={gb_hyb.triage_level.value} | {gb_resp.latency_ms}ms"
        )

    n_total = len(q4_rows)
    n_fail = len(failed_cases)
    n_recovered = sum(1 for d in details if d["gbnf_json_valid"])
    summary = {
        "total_eval_cases": n_total,
        "unconstrained_json_failures": n_fail,
        "unconstrained_json_validity_pct": round((n_total - n_fail) / n_total * 100.0, 2),
        "gbnf_recovered_count": n_recovered,
        "gbnf_projected_full_json_validity_pct": round((n_total - n_fail + n_recovered) / n_total * 100.0, 2),
        "gbnf_failed_subset_slm_acc_pct": round(sum(1 for d in details if d["gbnf_correct_slm"]) / max(1, n_fail) * 100.0, 2),
        "gbnf_failed_subset_hybrid_acc_pct": round(sum(1 for d in details if d["gbnf_correct_hybrid"]) / max(1, n_fail) * 100.0, 2),
        "details": details,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "q4km_gbnf_ablation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(details).to_csv(OUT_DIR / "q4km_gbnf_ablation.csv", index=False)
    print("\nSummary:", json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))
    return summary


if __name__ == "__main__":
    run_gbnf_ablation()
