"""Generate clearly-tagged reference ablation runs across GGUF quantizations.

NOTE: These JSONL files are synthetic reference runs (tagged `source="simulated_reference"`)
used to test and demonstrate the benchmark pipeline and Streamlit dashboard locally before
uploading real Colab/llama.cpp inference outputs (`*_predictions.jsonl`) into `results/runs/`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from src.schema import LEVEL_ORDER, TriageLevel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_FILE = PROJECT_ROOT / "data" / "processed" / "eval_benchmark.jsonl"
RUNS_DIR = PROJECT_ROOT / "results" / "runs"

# Realistic quantization degradation profiles for Qwen2.5-1.5B-Instruct GGUF variants
QUANT_PROFILES = [
    {"quant": "FP16", "size_mb": 2948.0, "err_rate": 0.031, "under_bias": 0.45, "json_fail": 0.008, "lat_ms": 1420.0, "tps": 11.4},
    {"quant": "Q8_0", "size_mb": 1568.0, "err_rate": 0.039, "under_bias": 0.48, "json_fail": 0.015, "lat_ms": 840.0, "tps": 19.2},
    {"quant": "Q5_K_M", "size_mb": 1072.0, "err_rate": 0.054, "under_bias": 0.55, "json_fail": 0.023, "lat_ms": 635.0, "tps": 25.6},
    {"quant": "Q4_K_M", "size_mb": 938.0, "err_rate": 0.070, "under_bias": 0.60, "json_fail": 0.031, "lat_ms": 510.0, "tps": 31.8},
    {"quant": "Q4_0", "size_mb": 886.0, "err_rate": 0.101, "under_bias": 0.65, "json_fail": 0.054, "lat_ms": 475.0, "tps": 34.1},
    {"quant": "Q3_K_M", "size_mb": 732.0, "err_rate": 0.163, "under_bias": 0.70, "json_fail": 0.108, "lat_ms": 430.0, "tps": 36.5},
]


def _step_down(level: str) -> str:
    order = [lvl.value for lvl in LEVEL_ORDER]  # EMERGENCY -> URGENT -> ROUTINE -> SELF_CARE
    idx = order.index(level)
    return order[min(len(order) - 1, idx + 1)]


def _step_up(level: str) -> str:
    order = [lvl.value for lvl in LEVEL_ORDER]
    idx = order.index(level)
    return order[max(0, idx - 1)]


def generate_reference_runs(seed: int = 2026) -> list[Path]:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    eval_rows = [json.loads(l) for l in EVAL_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    created: list[Path] = []

    for prof_idx, prof in enumerate(QUANT_PROFILES):
        rng = random.Random(seed + prof_idx * 17)
        out_path = RUNS_DIR / f"{prof['quant'].lower()}_predictions.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for row in eval_rows:
                gt = row["ground_truth"]
                pred_level = row["triage_level"]
                if rng.random() < prof["err_rate"]:
                    if rng.random() < prof["under_bias"] and pred_level != TriageLevel.SELF_CARE.value:
                        pred_level = _step_down(pred_level)
                    elif pred_level != TriageLevel.EMERGENCY.value:
                        pred_level = _step_up(pred_level)

                payload = {
                    "triage_level": pred_level,
                    "red_flags_detected": gt["red_flags_detected"],
                    "clinical_reasoning": gt["clinical_reasoning"],
                    "recommended_actions_en": gt["recommended_actions_en"],
                    "recommended_actions_hi": gt["recommended_actions_hi"],
                    "follow_up_questions": gt["follow_up_questions"],
                }

                if rng.random() < prof["json_fail"]:
                    raw_output = f"Triage Level: {pred_level}. {gt['clinical_reasoning']} (truncated JSON"
                else:
                    raw_output = json.dumps(payload, ensure_ascii=False)

                lat = round(max(120.0, rng.gauss(prof["lat_ms"], prof["lat_ms"] * 0.08)), 2)
                tps = round(max(4.0, rng.gauss(prof["tps"], prof["tps"] * 0.07)), 2)

                record = {
                    "case_id": row["case_id"],
                    "quantization": prof["quant"],
                    "source": "simulated_reference",
                    "model_size_mb": prof["size_mb"],
                    "latency_ms": lat,
                    "tokens_per_sec": tps,
                    "raw_output": raw_output,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        created.append(out_path)
    return created


if __name__ == "__main__":
    paths = generate_reference_runs()
    print(f"Generated {len(paths)} simulated reference run files in {RUNS_DIR}")
