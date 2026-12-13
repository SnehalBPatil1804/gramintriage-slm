"""Automated GGUF conversion, multi-precision quantization, and raw eval runner.

Requires a built llama.cpp checkout containing:
  - convert_hf_to_gguf.py
  - build/bin/llama-quantize (or llama-quantize in PATH)
  - build/bin/llama-cli (or llama-cpp-python)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from src.schema import PatientVitals, TriageRequest, format_chatml_messages

DEFAULT_QUANTS = ["Q8_0", "Q5_K_M", "Q4_K_M", "Q4_0", "Q3_K_M"]


def run_cmd(cmd: list[str]) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def convert_and_quantize(
    hf_model_dir: Path,
    llama_cpp_dir: Path,
    out_dir: Path,
    quants: list[str],
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    f16_path = out_dir / "gramin-triage-qwen2.5-1.5b-f16.gguf"

    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    quantize_bin = llama_cpp_dir / "build" / "bin" / "llama-quantize"
    if not quantize_bin.exists():
        quantize_bin = Path("llama-quantize")

    if not f16_path.exists():
        run_cmd(
            [
                "python",
                str(convert_script),
                str(hf_model_dir),
                "--outfile",
                str(f16_path),
                "--outtype",
                "f16",
            ]
        )

    outputs: dict[str, Path] = {"FP16": f16_path}
    for q in quants:
        q_path = out_dir / f"gramin-triage-qwen2.5-1.5b-{q.lower()}.gguf"
        if not q_path.exists():
            run_cmd([str(quantize_bin), str(f16_path), str(q_path), q])
        outputs[q] = q_path
    return outputs


def evaluate_gguf_file(
    gguf_path: Path,
    eval_file: Path,
    output_jsonl: Path,
    quant_label: str,
    n_threads: int = 4,
    use_grammar: bool = False,
) -> None:
    """Run deterministic inference over eval_benchmark.jsonl using llama-cpp-python."""
    from llama_cpp import Llama, LlamaGrammar  # type: ignore

    llm = Llama(
        model_path=str(gguf_path),
        n_ctx=1024,
        n_threads=n_threads,
        verbose=False,
    )
    grammar = None
    gbnf_path = Path(__file__).resolve().parents[1] / "src" / "inference" / "triage_json.gbnf"
    if use_grammar and gbnf_path.exists():
        grammar = LlamaGrammar.from_file(str(gbnf_path))
    model_size_mb = round(gguf_path.stat().st_size / (1024 * 1024), 2)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in eval_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    with output_jsonl.open("w", encoding="utf-8") as out_f:
        for row in rows:
            req_d = row["request"]
            vitals = PatientVitals(**req_d["vitals"])
            req = TriageRequest(
                age_years=req_d["age_years"],
                sex=req_d["sex"],
                symptoms=req_d["symptoms"],
                duration_days=req_d["duration_days"],
                pregnant=req_d["pregnant"],
                vitals=vitals,
                language=req_d["language"],
                case_id=row["case_id"],
                category=row["category"],
            )
            messages = format_chatml_messages(req, target=None)
            t0 = time.perf_counter()
            kwargs = {"messages": messages, "temperature": 0.0, "max_tokens": 320}
            if grammar is not None:
                kwargs["grammar"] = grammar
            res = llm.create_chat_completion(**kwargs)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            raw_text = res["choices"][0]["message"]["content"]
            completion_tokens = res.get("usage", {}).get("completion_tokens", max(1, len(raw_text) // 4))
            tps = completion_tokens / max(0.001, elapsed_ms / 1000.0)

            record = {
                "case_id": row["case_id"],
                "quantization": quant_label,
                "model_size_mb": model_size_mb,
                "latency_ms": round(elapsed_ms, 2),
                "tokens_per_sec": round(tps, 2),
                "raw_output": raw_text,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} predictions for {quant_label} -> {output_jsonl}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert & quantize fine-tuned HF model to GGUF variants")
    parser.add_argument("--hf-model-dir", default="artifacts/qwen2.5-1.5b-triage-fp16")
    parser.add_argument("--llama-cpp-dir", default="llama.cpp")
    parser.add_argument("--out-dir", default="artifacts/gguf")
    parser.add_argument("--eval-file", default="data/processed/eval_benchmark.jsonl")
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--quants", nargs="+", default=DEFAULT_QUANTS)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--use-grammar", action="store_true", help="Enable GBNF JSON grammar during evaluation")
    args = parser.parse_args()

    outputs = convert_and_quantize(
        Path(args.hf_model_dir),
        Path(args.llama_cpp_dir),
        Path(args.out_dir),
        args.quants,
    )
    if not args.skip_eval:
        for q_label, gguf_path in outputs.items():
            out_jsonl = Path(args.runs_dir) / f"{q_label.lower()}_predictions.jsonl"
            evaluate_gguf_file(gguf_path, Path(args.eval_file), out_jsonl, q_label, use_grammar=args.use_grammar)


if __name__ == "__main__":
    main()
