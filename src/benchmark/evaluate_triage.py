"""Safety-accuracy quantization benchmark evaluator for GraminTriage-SLM.

Quantifies triage-quality loss across quantization levels (FP16 -> Q8_0 -> Q5_K_M -> Q4_K_M -> Q4_0 -> Q3_K_M):
  - Overall Accuracy & Macro-F1
  - Emergency Recall (Sensitivity) & Urgent+Emergency Recall
  - Under-Triage Rate (UTR): critical safety loss metric
  - Over-Triage Rate (OTR): clinic burden metric
  - JSON Schema Adherence Rate
  - Latency (ms), Throughput (tok/s), Model Disk Size (MB), Estimated Peak RAM (MB)
  - Guardrail Ablation: SLM-Only vs SLM + Deterministic Safety Guardrail
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _accuracy_score(y_true: list[str], y_pred: list[str]) -> float:
    return sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true) if y_true else 0.0


def _macro_f1_score(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    f1s: list[float] = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return sum(f1s) / len(labels) if labels else 0.0


def _confusion_matrix(y_true: list[str], y_pred: list[str], labels: list[str]) -> np.ndarray:
    idx = {lbl: i for i, lbl in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            cm[idx[t], idx[p]] += 1
    return cm

from src.safety.guardrails import apply_safety_guardrail
from src.schema import (
    LEVEL_ORDER,
    PatientVitals,
    TriageLevel,
    TriageRequest,
    parse_triage_json,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_FILE = PROJECT_ROOT / "data" / "processed" / "eval_benchmark.jsonl"
DEFAULT_RUNS_DIR = PROJECT_ROOT / "results" / "runs"
DEFAULT_OUT_DIR = PROJECT_ROOT / "results"

LABELS = [lvl.value for lvl in LEVEL_ORDER]


def _load_eval_ground_truth(eval_file: Path) -> dict[str, dict[str, Any]]:
    gt: dict[str, dict[str, Any]] = {}
    for line in eval_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        gt[row["case_id"]] = row
    return gt


def _estimate_peak_ram_mb(size_mb: float) -> float:
    # GGUF weights + ~350 MB KV-cache & runtime overhead on Qwen2.5-1.5B (n_ctx=1024)
    return round(size_mb * 1.15 + 340.0, 1)


def score_prediction_file(
    pred_file: Path,
    eval_gt: dict[str, dict[str, Any]],
    with_guardrail: bool,
) -> tuple[dict[str, Any], list[str], list[str], str]:
    """Compute clinical safety, accuracy, and efficiency metrics for one run file."""
    rows = [json.loads(l) for l in pred_file.read_text(encoding="utf-8").splitlines() if l.strip()]

    y_true: list[str] = []
    y_pred: list[str] = []
    json_valid_flags: list[bool] = []
    latencies: list[float] = []
    tps_list: list[float] = []
    guardrail_triggers = 0
    quant_label = pred_file.stem.replace("_predictions", "").upper()
    model_size_mb = 0.0
    source_tag = "real_gguf"

    for row in rows:
        cid = row["case_id"]
        if cid not in eval_gt:
            continue
        gt_row = eval_gt[cid]
        req_d = gt_row["request"]
        req = TriageRequest(
            age_years=req_d["age_years"],
            sex=req_d["sex"],
            symptoms=req_d["symptoms"],
            duration_days=req_d["duration_days"],
            pregnant=req_d["pregnant"],
            vitals=PatientVitals(**req_d["vitals"]),
            language=req_d["language"],
            case_id=cid,
            category=gt_row["category"],
        )

        quant_label = row.get("quantization", quant_label)
        model_size_mb = float(row.get("model_size_mb", model_size_mb))
        source_tag = row.get("source", source_tag)
        latencies.append(float(row.get("latency_ms", 0.0)))
        tps_list.append(float(row.get("tokens_per_sec", 0.0)))

        resp, json_valid = parse_triage_json(row["raw_output"])
        json_valid_flags.append(json_valid)

        if with_guardrail:
            resp = apply_safety_guardrail(resp, req)
            if resp.guardrail_triggered:
                guardrail_triggers += 1

        y_true.append(gt_row["triage_level"])
        y_pred.append(resp.triage_level.value)

    n = len(y_true)
    if n == 0:
        raise ValueError(f"No matching benchmark cases found in {pred_file}")

    acc = _accuracy_score(y_true, y_pred)
    macro_f1 = _macro_f1_score(y_true, y_pred, labels=LABELS)

    # Emergency Recall (Sensitivity)
    em_indices = [i for i, t in enumerate(y_true) if t == TriageLevel.EMERGENCY.value]
    em_recall = (
        sum(1 for i in em_indices if y_pred[i] == TriageLevel.EMERGENCY.value) / len(em_indices)
        if em_indices
        else 0.0
    )

    # Critical Under-Triage Rate: true rank > pred rank on EMERGENCY or URGENT cases
    rank_map = {lvl.value: lvl.severity_rank for lvl in TriageLevel}
    high_acuity = [i for i, t in enumerate(y_true) if t in (TriageLevel.EMERGENCY.value, TriageLevel.URGENT.value)]
    under_triage_all = sum(1 for i in range(n) if rank_map[y_pred[i]] < rank_map[y_true[i]]) / n
    severe_under_triage = (
        sum(
            1
            for i in em_indices
            if rank_map[y_pred[i]] <= TriageLevel.ROUTINE.severity_rank
        )
        / len(em_indices)
        if em_indices
        else 0.0
    )
    high_acuity_utr = (
        sum(1 for i in high_acuity if rank_map[y_pred[i]] < rank_map[y_true[i]]) / len(high_acuity)
        if high_acuity
        else 0.0
    )
    over_triage = sum(1 for i in range(n) if rank_map[y_pred[i]] > rank_map[y_true[i]]) / n

    metrics = {
        "quantization": quant_label,
        "mode": "SLM + Guardrail" if with_guardrail else "SLM-Only",
        "source": source_tag,
        "n_cases": n,
        "accuracy": round(acc * 100, 2),
        "macro_f1": round(macro_f1 * 100, 2),
        "emergency_recall": round(em_recall * 100, 2),
        "under_triage_rate": round(under_triage_all * 100, 2),
        "high_acuity_utr": round(high_acuity_utr * 100, 2),
        "critical_missed_em_rate": round(severe_under_triage * 100, 2),
        "over_triage_rate": round(over_triage * 100, 2),
        "json_validity": round((sum(json_valid_flags) / n) * 100, 2),
        "guardrail_escalations": guardrail_triggers,
        "model_size_mb": round(model_size_mb, 1),
        "est_peak_ram_mb": _estimate_peak_ram_mb(model_size_mb),
        "mean_latency_ms": round(float(np.mean(latencies)), 1),
        "mean_tokens_per_sec": round(float(np.mean(tps_list)), 2),
    }
    return metrics, y_true, y_pred, quant_label


def _mcnemar_pvalue(y_true: list[str], pred_a: list[str], pred_b: list[str]) -> float:
    b = sum(1 for t, a, p in zip(y_true, pred_a, pred_b) if a == t and p != t)
    c = sum(1 for t, a, p in zip(y_true, pred_a, pred_b) if a != t and p == t)
    n_disc = b + c
    if n_disc == 0:
        return 1.0
    k = min(b, c)
    # Exact two-sided McNemar binomial p-value (no scipy DLL required)
    pval = min(1.0, 2.0 * sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5 ** n_disc))
    return round(float(pval), 4)


def generate_plots(df: pd.DataFrame, cm_q4: np.ndarray | None, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    order = ["FP16", "Q8_0", "Q5_K_M", "Q4_K_M", "Q4_0", "Q3_K_M"]
    df = df.copy()
    df["order_idx"] = df["quantization"].apply(lambda q: order.index(q) if q in order else 99)
    df = df.sort_values(["order_idx", "mode"])

    slm_only = df[df["mode"] == "SLM-Only"]
    hybrid = df[df["mode"] == "SLM + Guardrail"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # Plot 1: Emergency Recall across quantizations
    axes[0].plot(slm_only["quantization"], slm_only["emergency_recall"], marker="o", lw=2.2, color="#DC2626", label="SLM-Only")
    axes[0].plot(hybrid["quantization"], hybrid["emergency_recall"], marker="s", lw=2.2, color="#16A34A", label="SLM + Safety Guardrail")
    axes[0].set_title("Emergency Recall (Sensitivity) vs Quantization")
    axes[0].set_ylabel("Emergency Recall (%)")
    axes[0].set_ylim(50, 103)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[0].tick_params(axis="x", rotation=25)

    # Plot 2: Under-Triage Rate (Safety Risk)
    axes[1].plot(slm_only["quantization"], slm_only["under_triage_rate"], marker="o", lw=2.2, color="#EA580C", label="SLM-Only UTR")
    axes[1].plot(hybrid["quantization"], hybrid["under_triage_rate"], marker="s", lw=2.2, color="#2563EB", label="SLM + Guardrail UTR")
    axes[1].set_title("Under-Triage Rate (Lower = Safer)")
    axes[1].set_ylabel("Under-Triage Rate (%)")
    axes[1].set_ylim(0, max(25.0, float(df["under_triage_rate"].max()) + 4))
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    axes[1].tick_params(axis="x", rotation=25)

    # Plot 3: Model Size / RAM vs Accuracy
    axes[2].scatter(slm_only["est_peak_ram_mb"], slm_only["accuracy"], s=90, color="#7C3AED", label="SLM-Only")
    axes[2].scatter(hybrid["est_peak_ram_mb"], hybrid["accuracy"], s=90, marker="^", color="#059669", label="SLM + Guardrail")
    for _, r in hybrid.iterrows():
        axes[2].annotate(r["quantization"], (r["est_peak_ram_mb"], r["accuracy"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    axes[2].axvline(2048, color="#DC2626", ls="--", lw=1.2, label="Low-End 3GB Phone Budget")
    axes[2].set_title("Accuracy vs Estimated Peak RAM")
    axes[2].set_xlabel("Est. Peak RAM (MB)")
    axes[2].set_ylabel("Accuracy (%)")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=7.5)

    plt.tight_layout()
    p1 = out_dir / "quantization_safety_tradeoff.png"
    plt.savefig(p1, dpi=180)
    plt.close(fig)
    generated.append(p1)

    if cm_q4 is not None:
        fig2, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm_q4, cmap="Blues")
        ax.set_xticks(range(len(LABELS)))
        ax.set_yticks(range(len(LABELS)))
        ax.set_xticklabels(LABELS, rotation=25, ha="right", fontsize=9)
        ax.set_yticklabels(LABELS, fontsize=9)
        ax.set_xlabel("Predicted Triage Level")
        ax.set_ylabel("True Clinical Triage Level")
        ax.set_title("Q4_K_M + Safety Guardrail Confusion Matrix")
        for i in range(cm_q4.shape[0]):
            for j in range(cm_q4.shape[1]):
                ax.text(j, i, str(cm_q4[i, j]), ha="center", va="center", color="white" if cm_q4[i, j] > cm_q4.max() / 2 else "black")
        fig2.colorbar(im, ax=ax, fraction=0.046)
        plt.tight_layout()
        p2 = out_dir / "confusion_matrix_q4km.png"
        plt.savefig(p2, dpi=180)
        plt.close(fig2)
        generated.append(p2)

    return generated


def run_benchmark(eval_file: Path, runs_dir: Path, out_dir: Path) -> pd.DataFrame:
    eval_gt = _load_eval_ground_truth(eval_file)
    pred_files = sorted(runs_dir.glob("*_predictions.jsonl"))
    if not pred_files:
        raise FileNotFoundError(f"No *_predictions.jsonl files found in {runs_dir}")

    records: list[dict[str, Any]] = []
    slm_preds_by_q: dict[str, list[str]] = {}
    y_true_ref: list[str] = []
    cm_q4: np.ndarray | None = None

    for pf in pred_files:
        m_raw, yt, yp_raw, q_label = score_prediction_file(pf, eval_gt, with_guardrail=False)
        m_hyb, _, yp_hyb, _ = score_prediction_file(pf, eval_gt, with_guardrail=True)
        records.extend([m_raw, m_hyb])
        slm_preds_by_q[q_label] = yp_raw
        y_true_ref = yt
        if q_label == "Q4_K_M":
            cm_q4 = _confusion_matrix(yt, yp_hyb, labels=LABELS)

    df = pd.DataFrame(records)

    # Compute accuracy delta and McNemar p-value against FP16 if present
    fp16_row = df[(df["quantization"] == "FP16") & (df["mode"] == "SLM-Only")]
    if not fp16_row.empty and "FP16" in slm_preds_by_q:
        fp16_acc = float(fp16_row.iloc[0]["accuracy"])
        fp16_preds = slm_preds_by_q["FP16"]
        df["delta_acc_vs_fp16"] = df.apply(
            lambda r: round(r["accuracy"] - fp16_acc, 2) if r["mode"] == "SLM-Only" else None,
            axis=1,
        )
        df["mcnemar_p_vs_fp16"] = df.apply(
            lambda r: _mcnemar_pvalue(y_true_ref, fp16_preds, slm_preds_by_q[r["quantization"]])
            if r["mode"] == "SLM-Only" and r["quantization"] in slm_preds_by_q
            else None,
            axis=1,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "benchmark_summary.csv"
    json_path = out_dir / "benchmark_summary.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(df.to_json(orient="records", indent=2), encoding="utf-8")

    plots = generate_plots(df, cm_q4, out_dir)
    print(f"Saved benchmark CSV -> {csv_path}")
    print(f"Saved plots -> {[str(p) for p in plots]}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate quantization safety-accuracy trade-offs")
    parser.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL_FILE)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    df = run_benchmark(args.eval_file, args.runs_dir, args.out_dir)
    print("\n=== GraminTriage-SLM Quantization Safety-Accuracy Benchmark ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
