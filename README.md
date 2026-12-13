# GraminTriage-SLM: On-Device Sub-2B SLM for Offline Rural Healthcare Triage

A complete, end-to-end research & engineering system for **offline preliminary clinical symptom triage** on low-end Android smartphones in rural and remote healthcare settings (e.g., ASHA / ANM community health workers in India).

## Core Research Contributions & Deliverables

1. **Fine-Tuned Sub-2B SLM (`Qwen2.5-1.5B-Instruct` QLoRA)**
   - Specialized for structured 4-tier clinical symptom triage (`EMERGENCY`, `URGENT`, `ROUTINE`, `SELF_CARE`) aligned with **WHO IMCI** and **NHM India ASHA** danger-sign guidelines.
   - Bilingual **English + Hindi (हिंदी)** patient guidance and structured JSON output.
2. **Quantized Offline GGUF Deployment Package (`Q8_0`, `Q5_K_M`, `Q4_K_M`, `Q4_0`, `Q3_K_M`)**
   - Reproducible conversion and quantization scripts (`llama.cpp`) targeting **< 1.1 GB disk / < 2.2 GB RAM** for 3–4 GB RAM budget Android devices.
3. **Hybrid Deterministic Safety Guardrail**
   - An **upward-only** clinical red-flag rule engine (SpO₂, vitals, maternal/neonatal danger signs, snakebite, poisoning, chest pain, stroke) that prevents quantization-induced under-triage.
4. **Safety-Accuracy Quantization Benchmark Suite**
   - Quantifies triage quality loss across precisions (`FP16` → `Q8_0` → `Q5_K_M` → `Q4_K_M` → `Q4_0`) using **Emergency Recall (Sensitivity)**, **Under-Triage Rate (UTR)**, **Over-Triage Rate (OTR)**, **Macro-F1**, **JSON Schema Validity**, **Tokens/sec**, and **Peak RAM**.
5. **Dual User Interfaces**
   - **Native Offline Android App** (`android/`): Kotlin + Jetpack Compose + `llama.cpp` NDK/JNI (`arm64-v8a`), bilingual English/हिंदी UI, offline GGUF model loader, and zero cloud dependency.
   - **Laptop Viva & Research Dashboard** (`app/dashboard.py`): Streamlit interactive CHW simulator + live quantization benchmark explorer.

---

## Project Structure

```text
rural-triage-slm/
├── data/
│   ├── raw/                     # Curated bilingual clinical triage scenarios & protocols
│   └── processed/               # Stratified train.jsonl, val.jsonl, eval_benchmark.jsonl
├── notebooks/
│   ├── 01_finetune_qwen2_5_1_5b_triage.ipynb   # Google Colab / Kaggle T4 QLoRA fine-tuning
│   └── 02_quantize_gguf_and_eval.ipynb         # llama.cpp GGUF conversion + multi-quant eval
├── training/
│   ├── train_qlora.py           # Standalone QLoRA fine-tuning script
│   └── quantize_gguf.py         # Automated GGUF conversion & quantization pipeline
├── src/
│   ├── schema.py                # Triage schema, prompt templates, JSON parser
│   ├── dataset/
│   │   └── build_dataset.py     # Clinical triage dataset generator & validator
│   ├── safety/
│   │   └── guardrails.py        # Bilingual deterministic red-flag escalation engine
│   ├── inference/
│   │   └── local_runner.py      # Unified runner (llama-cpp-python / llama-cli / fallback)
│   └── benchmark/
│       ├── evaluate_triage.py   # Clinical safety-accuracy & quantization degradation benchmark
│       └── generate_baseline_runs.py  # Reference evaluation & ablation generator
├── app/
│   └── dashboard.py             # Streamlit Bilingual CHW Simulator & Benchmark Lab
├── android/                     # Native Kotlin + Jetpack Compose + llama.cpp JNI Android app
├── tests/                       # Unit & safety-regression tests (pytest)
├── results/                     # Benchmark metrics, CSVs, and publication-ready PNG plots
└── requirements.txt
```

---

## Quick Start (Local Workstation)

### 1. Fetch Live Public Medical Datasets & Build Training Splits
```bash
python -m src.dataset.fetch_web_datasets
python -m src.dataset.build_dataset
```
Downloads open-access clinical & First-Aid datasets (`sweatSmile/medical-symptom-triage`, `gretelai/symptom_to_diagnosis`, and `i-am-mushfiq/FirstAidQA`) from HuggingFace and merges them with the bilingual EN/Hindi rural ASHA/IMCI dataset (`4,543` train / `591` val / `129` rural benchmark + `212` web eval), plus builds the offline `data/first_aid_kb.db` FTS5 index.
- *(Optional Kaggle `elvisblitti/first-aid`)*: Download its CSV/JSON into `data/raw/web/kaggle_first_aid/` (or run `kaggle datasets download -d elvisblitti/first-aid -p data/raw/web/kaggle_first_aid --unzip`) and re-run `fetch_web_datasets` + `build_dataset`.

### 2. Run Safety & Benchmark Suite
```bash
pytest -v
python -m src.benchmark.evaluate_triage --all-quants
```

### 3. Launch Hospital & 108 Dispatch Server + Viva Dashboard
Terminal 1 (Optional Hospital Confirmation & Live 108 GPS Simulator):
```bash
uvicorn backend.clinic_server:app --host 0.0.0.0 --port 8000
```
Terminal 2 (CHW Triage Console, Appointment Booking, 108 Tracker & Benchmark Lab):
```bash
streamlit run app/dashboard.py
```

### 4. Fine-Tune & Quantize on Free T4 GPU (Google Colab / Kaggle)
1. Upload `notebooks/01_finetune_qwen2_5_1_5b_triage.ipynb` and `data/processed/` to Google Colab (T4 GPU).
2. Run fine-tuning to produce the merged FP16 triage model.
3. Run `notebooks/02_quantize_gguf_and_eval.ipynb` to generate `Q8_0`, `Q5_K_M`, `Q4_K_M`, and `Q4_0` `.gguf` packages + real inference predictions.
4. Drop the resulting `.gguf` predictions into `results/runs/` and re-run `python -m src.benchmark.evaluate_triage` to update your thesis tables and charts, and sideload `gramin-triage-q4_k_m.gguf` onto your Android phone!

### 5. Build the Offline Android APK
See [`android/README.md`](android/README.md) for building the native Kotlin + `llama.cpp` NDK APK and sideloading the quantized GGUF model onto a low-end Android phone.
