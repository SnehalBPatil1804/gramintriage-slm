# GraminTriage-SLM: On-Device Sub-2B Small Language Model for Offline Rural Healthcare Triage, First-Aid Guidance, and Store-and-Forward Clinical Routing

> **MITVPU-ver-2 Print/Word Formatting Reference**
> Font: **Times New Roman, 12 pt** | Chapter Headings: **22–24 pt Bold** | Section Headings: **16–18 pt Bold** | Subheadings: **14 pt Bold** | Line Spacing: **1.5** | Alignment: **Justified** | Margins: **Top 1.5", Bottom 1.5", Left 2.5", Right 1.25"** | Page Numbers: **Bottom Right** | Binding: **Spiral Binding, Cream Outer Cover (01 Copy)**.

---

## ABSTRACT

Rural and remote healthcare facilities across India frequently experience unreliable or absent cellular internet connectivity, rendering cloud-hosted generative artificial intelligence (AI) triage tools unusable at the point of care. While prior research has focused largely on large cloud-based medical language models or rigid offline symptom decision trees, a critical gap remains in deploying compact, natural-language Small Language Models (SLMs) on low-end smartphones without sacrificing clinical safety under quantization. This project aims to solve offline rural preliminary triage and pre-hospital first-aid assistance by developing **GraminTriage-SLM**, an on-dev
ice generative AI system powered by a sub-2B parameter model (`Qwen/Qwen2.5-1.5B-Instruct`) fine-tuned using 4-bit QLoRA and quantized into GGUF formats (`FP16`, `Q8_0`, `Q5_K_M`, `Q4_K_M`, `Q4_0`, `Q3_K_M`) for low-resource Android devices. We trained the multi-task model formulation on 7,682 bilingual (English and Hindi) clinical triage and pre-hospital first-aid records, reinforced with GBNF grammar-constrained JSON decoding, an upward-only clinical red-flag safety guardrail, longitudinal SQLite visit escalation, offline capability-aware facility routing, store-and-forward hospital appointment booking, emergency 108 GPS dispatch tracking, offline speech synthesis, and Doctor Handover QR generation. Reference ablation benchmarks were replaced by live Colab T4 evaluation (`real_gguf_t4`) across 129 stratified rural scenarios, demonstrating that `Q4_K_M` compression reduces model storage by 68.1% (2,950.3 MB to 940.4 MB, ~1,421.4 MB estimated peak RAM) at 106.25 tok/s, while combining `Q4_K_M` with our deterministic guardrail elevates Emergency Recall from 96.08% to 100.00%, eliminates critical missed emergencies (1.96% to 0.00%), and halves Under-Triage Rate from 3.10% to 1.55% (achieving 89.92% overall accuracy); meanwhile `Q5_K_M` retains 95.35% accuracy and 100.00% Emergency Recall in 1,072.9 MB. All 10 automated unit/integration tests, the 5-tab Streamlit dashboard verification, and the 31.91 MB native `llama.cpp` Android debug APK build succeeded. These findings show that hybridizing quantized sub-2B SLMs with deterministic clinical guardrails offers a safe, privacy-preserving, offline-first framework for community health workers and future rural mHealth deployments.

**Keywords:** Small Language Models (SLM), On-Device Quantization, Rural Healthcare Triage, Clinical Safety Guardrails, Offline-First Mobile Health (mHealth), GGUF.

---

## TABLE OF CONTENTS

- **ABSTRACT**
- **1. INTRODUCTION**
  - 1.1 Background
  - 1.2 Motivation
  - 1.3 Literature Study
  - 1.4 Problem Statement
  - 1.5 Objectives of the Project
  - 1.6 Scope of the Project
  - 1.7 Proposed System / Solution
  - 1.8 Advantages / Applications of Proposed System
  - 1.9 Description of Target Users
  - 1.10 Hardware & Software Requirements
  - 1.11 System Requirements
    - 1.11.1 Functional Requirements
    - 1.11.2 Non-Functional Requirements
- **2. METHODOLOGY**
  - 2.1 System Architecture
  - 2.2 Workflow
  - 2.3 ML / DL Model
  - 2.4 Data Set Description
  - 2.5 ER Diagram
  - 2.6 Algorithms
  - 2.7 Evaluation Metrics
  - 2.8 Data Preprocessing
  - 2.9 Model Training
  - 2.10 Model Testing
  - 2.11 Graphical User Interface
- **3. RESULTS AND DISCUSSIONS**
  - 3.1 Experimental Results
  - 3.2 Result Analysis and Discussions
- **4. CONCLUSION**
  - 4.1 Conclusion
  - 4.2 Future Scope
- **REFERENCES**
- **APPENDIX**
  - A. Sample Code
  - B. Report Formatting Checklist
  - C. GitHub Links & Project Artifacts

---

# CHAPTER 1
# INTRODUCTION

## 1.1 Background
Community-level primary healthcare in rural India relies heavily on frontline Community Health Workers (CHWs)—specifically Accredited Social Health Activists (ASHAs), Auxiliary Nurse Midwives (ANMs), and Community Health Officers (CHOs)—operating at Sub-Centers and Health & Wellness Centres (HWCs). During household visits or rural clinic intake, CHWs must rapidly perform preliminary symptom triage to decide whether a patient requires home supportive care, a routine Primary Health Centre (PHC) Outpatient Department (OPD) visit, a same-day urgent physician assessment, or immediate emergency evacuation via `108` ambulance to a Community Health Centre (CHC) or District Hospital. Standardized clinical frameworks such as the World Health Organization (WHO) Integrated Management of Childhood Illness (IMCI) [1] and India's National Health Mission (NHM) ASHA danger-sign modules [2] establish clear thresholds for pediatric, maternal, infectious, and trauma emergencies.

In recent years, generative Artificial Intelligence (AI) and Large Language Models (LLMs) have shown strong medical question-answering and reasoning capabilities. However, mainstream medical AI systems rely on cloud-hosted foundation models accessed over high-bandwidth internet APIs. Simultaneously, rapid advances in sub-2B parameter Small Language Models (SLMs) such as Qwen2.5-1.5B [3], parameter-efficient 4-bit QLoRA fine-tuning [4], and integer weight quantization via `llama.cpp` [5] now make it technically feasible to execute conversational reasoning entirely inside the CPU and RAM of consumer smartphones.

## 1.2 Motivation
Remote villages, tribal hamlets, and agricultural blocks frequently suffer from cellular dead zones, congested 2G links, or unaffordable mobile data plans. When a cloud-dependent triage application fails to load during an acute obstetric hemorrhage, neonatal sepsis, snakebite, or myocardial infarction, critical minutes are lost. Furthermore, sending identifiable rural patient symptoms and vitals to external third-party cloud servers raises serious privacy and governance concerns.

Our primary motivation is to place a **zero-cloud, bilingual (English and Hindi), clinically safety-checked AI assistant** directly inside an ASHA worker's low-end Android phone (3–4 GB RAM)—capable not only of preliminary triage and pre-hospital first aid, but also of working seamlessly with real rural workflows such as booking moderate OPD checkups when connectivity resumes (or via 2G SMS) and dispatching/tracking `108` ambulances in emergencies.

## 1.3 Literature Study
Existing clinical decision support and medical NLP approaches fall into three broad categories:

1. **Cloud-Scale Medical LLMs:** Large foundation models demonstrate high diagnostic accuracy on medical benchmarks, but their multi-gigabyte to terabyte memory footprints require data-center GPUs and uninterrupted network connectivity, making them unsuitable for offline rural clinics.
2. **Parameter-Efficient Adaptation & On-Device Quantization:** Dettmers et al. [4] introduced QLoRA, enabling 4-bit NormalFloat (NF4) fine-tuning of language models on single consumer GPUs by backpropagating gradients through frozen quantized weights into Low-Rank Adaptation (LoRA) adapters. Yang et al. [3] demonstrated in the Qwen2.5 series that compact 1.5B-parameter instruction-tuned models retain strong structured JSON adherence and multilingual (including Indic/Hindi) capability. Gerganov et al. [5] developed `llama.cpp` and the GGUF binary format, enabling 4-bit (`Q4_K_M`, `Q4_0`), 5-bit (`Q5_K_M`), and 8-bit (`Q8_0`) CPU inference on ARMv8 mobile processors alongside GBNF grammar-constrained decoding.
3. **Open Clinical Symptom, Triage, and First-Aid Corpora:** Recent open-access datasets—including `sweatSmile/medical-symptom-triage` [6] for urgency-stratified clinical reasoning, `gretelai/symptom_to_diagnosis` [7] for patient-phrased symptom mapping, `i-am-mushfiq/FirstAidQA` [8] for multi-stage emergency first aid, and Blitti's MIT-licensed First-Aid corpus [9] curated from sources including the Indian Red Cross Society—provide valuable training coverage for natural-language patient presentations. Meanwhile, deterministic rule systems grounded in WHO IMCI [1] and NHM ASHA protocols [2] define non-negotiable red-flag vital and symptom thresholds.

**Research Gaps Identified:**
- **Gap 1 (Connectivity Dependency):** Existing generative AI triage tools assume continuous internet access, failing in rural zero-connectivity zones.
- **Gap 2 (Unquantified Clinical Compression Risk):** Standard quantization benchmarks evaluate perplexity or general QA accuracy, neglecting asymmetric medical error costs where **under-triage** (missing an `EMERGENCY`) caused by 4-bit/3-bit quantization can endanger patient life.
- **Gap 3 (Structured Output Fragility):** Heavily quantized sub-2B models frequently produce malformed JSON, breaking downstream mobile UI parsing.
- **Gap 4 (Fragmented Care Loop):** Standalone triage prototypes lack pre-hospital first-aid guidance, longitudinal repeat-visit tracking, offline-first hospital appointment booking, and `108` emergency dispatch integration.

## 1.4 Problem Statement
Rural and remote healthcare settings in India often lack reliable internet connectivity, making cloud-based AI triage tools unusable. There is a critical lack of offline, low-resource-device-compatible generative AI tools capable of delivering safe, preliminary symptom triage and first-aid guidance without cloud dependency. Solving this requires balancing aggressive model compression (for sub-2 GB RAM smartphone feasibility) against strict clinical safety margins to prevent quantization-induced under-triage, while bridging offline triage to real hospital referrals and emergency dispatch.

## 1.5 Objectives of the Project
- **Objective 1:** Curate a multi-task, bilingual (English and Hindi) clinical triage and pre-hospital first-aid dataset combining WHO IMCI / NHM ASHA protocols with real open-access medical datasets.
- **Objective 2:** Build a reproducible 4-bit QLoRA fine-tuning and `llama.cpp` GGUF quantization pipeline (`FP16`, `Q8_0`, `Q5_K_M`, `Q4_K_M`, `Q4_0`, `Q3_K_M`) for `Qwen/Qwen2.5-1.5B-Instruct`.
- **Objective 3:** Design a multi-layer clinical reliability architecture combining GBNF JSON grammar constraints, an upward-only deterministic safety guardrail, and longitudinal SQLite repeat-visit escalation.
- **Objective 4:** Develop a safety-accuracy benchmark quantifying triage-quality degradation across quantization levels and measuring guardrail recovery.
- **Objective 5:** Deliver a complete offline-first Android application (Kotlin + Jetpack Compose + NDK/JNI) and a Streamlit/FastAPI research dashboard incorporating nearby hospital routing, appointment booking/confirmation, `108` live/fallback GPS tracking, bilingual voice synthesis, and Doctor Handover QR codes.

## 1.6 Scope of the Project
The scope of **GraminTriage-SLM** encompasses preliminary symptom triage across four urgency tiers (`EMERGENCY`, `URGENT`, `ROUTINE`, `SELF_CARE`), any-stage pre-hospital first-aid instruction, offline patient visit logging, capability-aware rural health facility recommendation, store-and-forward OPD appointment registration with server-side token confirmation, and `108` emergency ambulance dispatch simulation. The system is designed strictly as an **assistive decision-support tool** for Community Health Workers and is not intended to replace a licensed Medical Officer or serve as an autonomous diagnostic device.

## 1.7 Proposed System / Solution
We propose **GraminTriage-SLM**, a hybrid neuro-symbolic, offline-first rural healthcare triage and referral platform. Patient demographics, vital signs, and free-text symptoms (English, Hindi, or voice input) are processed locally on-device by a quantized `Qwen2.5-1.5B-Instruct` SLM (`Q4_K_M`, 938 MB) constrained by a GBNF JSON grammar. The parsed output is audited by a deterministic WHO/NHM clinical safety guardrail and cross-checked against longitudinal patient history in local SQLite. Depending on the final triage tier, the system guides the CHW through bilingual stabilization checklists, generates a scannable Doctor Handover QR slip, queues moderate/routine appointments at capability-matched nearby PHCs (confirming via FastAPI sync or 2G SMS), or dispatches and tracks a `108` ambulance.

![Figure 1.1: High-level block diagram of the proposed offline-first GraminTriage-SLM system.](results/fig1_1_proposed_system.png)
*Figure 1.1: High-level block diagram of the proposed offline-first GraminTriage-SLM system.*

## 1.8 Advantages / Applications of Proposed System
- **100% Offline Triage Availability:** Operates in zero-internet rural clinics and ambulance transport with zero cloud API fees.
- **Zero-Compromise Emergency Safety:** Upward-only deterministic guardrails catch critical vital-sign and red-flag anomalies even when 4-bit quantization introduces model uncertainty.
- **Low-End Smartphone Compatibility:** `Q4_K_M` fits comfortably inside ~1.42 GB estimated peak RAM on budget 3–4 GB RAM Android phones.
- **Bilingual Accessibility & Voice Output:** Supports English and Hindi UI/actions, voice symptom dictation, and offline `TextToSpeech` playback.
- **End-to-End Continuity of Care:** Bridges preliminary triage to pre-hospital stabilization, verified PHC OPD token booking, `108` ambulance tracking, and Doctor QR handover.

## 1.9 Description of Target Users
1. **ASHA & ANM Community Health Workers:** Frontline rural workers conducting home visits and maternal/child screenings.
2. **Community Health Officers (CHOs) at Rural HWCs / Sub-Centers:** Mid-level providers managing preliminary triage and stabilization before referral.
3. **PHC / CHC Medical Officers:** Receiving physicians who scan the Patient Handover QR code and manage confirmed OPD token queues.
4. **Telehealth NGOs & mHealth Researchers:** Organizations studying safe SLM compression and deploying offline assistive AI in low-resource regions.

## 1.10 Hardware & Software Requirements
- **Training Workstation (Cloud GPU):** Google Colab / Kaggle T4 GPU (15 GB VRAM), Python 3.10+, PyTorch 2.3+, `transformers`, `peft`, `trl`, `bitsandbytes`, `datasets`, and CMake for `llama.cpp`.
- **Development / Viva Workstation:** Windows 10/11 (x86_64), Python 3.12.3, OpenJDK 17, Android SDK 34, Android NDK 28.2.13676358, CMake 3.22.1, Gradle 8.9, Streamlit 1.55.0, FastAPI 0.135.2, Uvicorn, SQLite3.
- **Target Deployment Device:** Low-end Android smartphone running Android 8.0+ (`minSdk 26`, `targetSdk 34`), ARM64 (`arm64-v8a`), 3–4 GB RAM, >= 1.5 GB free storage.

## 1.11 System Requirements
### 1.11.1 Functional Requirements
- Accept patient age, sex, pregnancy status, symptom duration, optional vitals (Temperature, SpO2, Heart Rate, Respiratory Rate, Systolic BP), and free-text or voice symptoms in English/Hindi.
- Classify every case into `EMERGENCY`, `URGENT`, `ROUTINE`, or `SELF_CARE` with structured reasoning and bilingual action steps.
- Apply upward-only vital/symptom safety guardrails and longitudinal repeat-fever escalation via local SQLite.
- Answer any-stage pre-hospital first-aid queries using the fine-tuned SLM or offline SQLite FTS5 knowledge base.
- Recommend capability-matched nearby facilities, queue offline OPD bookings, sync confirmations with the FastAPI server, dispatch/track `108` ambulances, speak instructions via TTS, and render Doctor Handover QR codes.

### 1.11.2 Non-Functional Requirements
- **Offline Autonomy:** Core AI triage, safety guardrails, facility lookup, and first-aid guidance must execute with zero internet connectivity.
- **Safety & Reliability:** Never downgrade an emergency classification; enforce 100% JSON schema compliance via GBNF decoding and regex fallback.
- **Resource Efficiency:** `Q4_K_M` deployment package must stay under 1.0 GB disk size and under 2.0 GB peak runtime RAM.
- **Privacy by Design:** Patient records persist locally in SQLite (`allowBackup="false"` on Android); network calls occur strictly for optional appointment sync and `108` telemetry.

---

# CHAPTER 2
# METHODOLOGY

## 2.1 System Architecture

The architecture of **GraminTriage-SLM** is organized into three loosely coupled layers designed for zero-connectivity field operation, reproducible quantization benchmarking, and asynchronous clinic synchronization (Figure 2.1):

1. **Android / CHW Client Layer (Offline Edge):** Combines a bilingual Jetpack Compose UI (`EN / हिंदी`), voice symptom dictation (`RecognizerIntent`) and offline `TextToSpeech` (`en-IN` / `hi-IN`), native ARM64 (`arm64-v8a`) `llama_jni.cpp` inference running `Qwen2.5-1.5B-Instruct` (`Q4_K_M`, 938 MB) with `triage_json.gbnf` grammar decoding, the upward-only WHO IMCI / NHM `ClinicalSafetyGuardrail`, local SQLite persistence (`gramin_triage.db` and `first_aid_kb.db`), and ZXing Doctor Handover QR generation.
2. **Clinic & 108 Dispatch Backend (Optional Sync):** A FastAPI server (`clinic_server.py`) backed by SQLite (`local_clinic.db`) and a Haversine Capability Router (`ASV`, `SNCU`, `CEmOC_DELIVERY`, `CT_STROKE`, `TB_DMC`) that confirms store-and-forward OPD appointments over HTTP (with 2G SMS fallback) and streams interpolated `108` ambulance GPS telemetry.
3. **Python Research, Training & Evaluation Core:** Orchestrates multi-source dataset ingestion (`build_dataset.py`, `fetch_web_datasets.py`), 4-bit QLoRA fine-tuning and GGUF quantization (`train_qlora.py`, `quantize_gguf.py`), paired safety-accuracy ablation benchmarking (`evaluate_triage.py`), and interactive inspection via the 5-tab Streamlit dashboard (`app/dashboard.py`).

![Figure 2.1: System Architecture of GraminTriage-SLM showing on-device inference, safety verification, research benchmarking, and clinic/108 synchronization.](results/fig2_1_system_architecture.png)
*Figure 2.1: System Architecture of GraminTriage-SLM showing on-device inference, safety verification, research benchmarking, and clinic/108 synchronization.*

## 2.2 Workflow
The end-to-end engineering and research workflow proceeds across five structured stages (Figure 2.2):
1. **Multi-Source Data Ingestion & Preprocessing:** Fetch live clinical triage and first-aid datasets from HuggingFace and Kaggle, merge with curated bilingual rural ASHA/IMCI archetypes, deduplicate, and format into dual-prompt ChatML splits (`train.jsonl`, `val.jsonl`, `eval_benchmark.jsonl`) plus an offline SQLite FTS5 index (`first_aid_kb.db`).
2. **QLoRA Fine-Tuning:** Train `Qwen/Qwen2.5-1.5B-Instruct` in 4-bit NF4 precision on T4 GPU and merge LoRA weights back into an FP16 checkpoint.
3. **GGUF Conversion & Multi-Precision Quantization:** Convert FP16 weights via `llama.cpp` into `FP16`, `Q8_0`, `Q5_K_M`, `Q4_K_M`, `Q4_0`, and `Q3_K_M` packages.
4. **Safety-Accuracy Benchmarking:** Evaluate all quantized precisions on 129 stratified rural scenarios both without (`SLM-Only`) and with (`SLM + Guardrail`) deterministic safety protection.
5. **Field Deployment & Care Loop:** Deploy `Q4_K_M` to Android via `llama.cpp` JNI + GBNF grammar, enabling offline triage, first-aid stabilization, store-and-forward hospital booking, and `108` tracking.

![Figure 2.2: End-to-end workflow from data preprocessing and QLoRA training to quantization benchmarking and field deployment.](results/fig2_2_workflow.png)
*Figure 2.2: End-to-end workflow from data preprocessing and QLoRA training to quantization benchmarking and field deployment.*

## 2.3 ML / DL Model
We selected **`Qwen/Qwen2.5-1.5B-Instruct`** (~1.54B parameters) as the backbone Small Language Model [3]. Compared to `Phi-3-mini` (3.8B parameters) and `Gemma-2-2B` (2.6B total parameters), `Qwen2.5-1.5B-Instruct` satisfies the strict sub-2B parameter budget, keeping 4-bit `Q4_K_M` weights under 1 GB (938 MB) for budget 3–4 GB RAM Android devices. Its ChatML instruction-following pretraining supports structured JSON generation and bilingual English–Hindi comprehension without requiring custom tokenizer retraining.

## 2.4 Data Set Description
To achieve both strict triage accuracy and comprehensive pre-hospital first-aid coverage across all stages of care, we constructed a multi-source dataset combining five curated and open-access repositories:

1. **Curated Bilingual Rural ASHA/IMCI Corpus (`src/dataset/build_dataset.py`):** 21 clinical archetypes spanning maternal/obstetric emergencies (PPH, eclampsia), pediatric/neonatal IMCI (neonatal sepsis, severe pneumonia, dehydration), tropical infectious diseases (dengue warning signs, TB hemoptysis, malaria/typhoid, AES/meningitis), cardio-respiratory emergencies (ACS, stroke FAST), rural toxicology/trauma (snakebite, organophosphate poisoning, cellulitis), and routine/self-care cases in English and Hindi, plus 3 boundary stress cases (`BD_SILENT_HYPOXIA`, `BD_NEONATE_HYPOTHERMIA`, `BD_POST_STRESS_CHEST`).
2. **`sweatSmile/medical-symptom-triage` (HuggingFace):** 1,112 training and 278 validation clinical vignettes containing patient complaints, demographics, urgency levels, red flags, critical follow-up questions, and reasoning [6].
   - URL: `https://huggingface.co/datasets/sweatSmile/medical-symptom-triage`
3. **`gretelai/symptom_to_diagnosis` (HuggingFace, Apache-2.0):** 853 training and 212 test patient-phrased symptom descriptions across 22 medical conditions (e.g., pneumonia, dengue, malaria, typhoid, bronchial asthma, UTI, migraine, GERD) mapped deterministically to clinical acuity tiers [7].
   - URL: `https://huggingface.co/datasets/gretelai/symptom_to_diagnosis`
4. **`i-am-mushfiq/FirstAidQA` (HuggingFace):** 5,550 question–answer pairs covering trauma handling, spinal precautions, burns, poisoning, CPR, fractures, and emergency stabilization [8].
   - URL: `https://huggingface.co/datasets/i-am-mushfiq/FirstAidQA`
5. **`elvisblitti/first-aid` (Kaggle, MIT License):** 345 manually curated emergency first-aid Q&A pairs drawn from medical references including the Indian Red Cross Society (IRCS), Mayo Clinic, and WebMD [9].
   - URL: `https://www.kaggle.com/datasets/elvisblitti/first-aid`

### Table 2.1: Processed Dataset Splits & Offline Knowledge Base Summary
| Split / Artifact | Role in Pipeline | Source Composition | Format & Language | Row Count |
| :--- | :--- | :--- | :--- | ---: |
| `data/processed/train.jsonl` | QLoRA multi-task fine-tuning (triage JSON + first-aid prose) | Rural (378) + Web Triage (`sweatSmile` 1,112 + `gretelai` 853 = 1,965) + First-Aid Q&A (5,339) | ChatML JSONL (English & Hindi) | **7,682** |
| `data/processed/val.jsonl` | Epoch validation & loss monitoring | Rural (63) + Web Triage (`sweatSmile` val = 278) + First-Aid Q&A (250) | ChatML JSONL (English & Hindi) | **591** |
| `data/processed/eval_benchmark.jsonl` | Primary quantization safety & guardrail benchmark | Rural stratified cases: `EMERGENCY` (51), `URGENT` (30), `ROUTINE` (24), `SELF_CARE` (24) | JSONL (86 EN, 43 HI) | **129** |
| `data/processed/web_eval.jsonl` | Held-out external triage generalization test | `gretelai/symptom_to_diagnosis` test split (22 conditions) | JSONL (English) | **212** |
| `data/first_aid_kb.db` | Offline zero-internet first-aid keyword search | `FirstAidQA` (5,490) + Kaggle `elvisblitti/first-aid` (313) deduplicated | SQLite FTS5 (English) | **5,803** |

![Figure 2.3: Multi-source clinical dataset ingestion, preprocessing, and split pipeline.](results/fig2_4_dataset_pipeline.png)
*Figure 2.3: Multi-source clinical dataset ingestion, preprocessing, and split pipeline.*

## 2.5 ER Diagram
Figure 2.4 illustrates the local SQLite persistence schema (`data/local_clinic.db` and `data/first_aid_kb.db` on workstation; `gramin_triage.db` on Android) supporting longitudinal repeat-visit tracking, offline appointment queuing, `108` dispatches, and offline First-Aid retrieval.

![Figure 2.4: Entity-Relationship (ER) diagram of the local offline SQLite clinical store and FTS5 First-Aid index.](results/fig2_3_er_diagram.png)
*Figure 2.4: Entity-Relationship (ER) diagram of the local offline SQLite clinical store and FTS5 First-Aid index.*

## 2.6 Algorithms

![Figure 2.5: Hybrid neuro-symbolic safety guardrail, GBNF decoding, and longitudinal escalation pipeline.](results/fig2_5_safety_guardrail.png)
*Figure 2.5: Hybrid neuro-symbolic safety guardrail, GBNF decoding, and longitudinal escalation pipeline.*

### Algorithm 1: Hybrid Upward-Only Safety Guardrail & Longitudinal Escalation
1. **Input:** Patient request (age, sex, pregnancy status, vital signs, and symptoms), raw triage prediction from the Small Language Model (SLM), and local patient visit history.
2. **Vital-Sign Threshold Check:** Automatically flag critical vital readings using WHO IMCI / NHM thresholds:
   - **Oxygen Saturation (SpO2):** `< 90%` → `EMERGENCY`; `≤ 93%` → `URGENT`.
   - **Systolic Blood Pressure (SBP):** `< 90 mmHg` or `≥ 180 mmHg` → `EMERGENCY`.
   - **Body Temperature:** Neonates (`< 2 months`) with `≥ 38.0 °C` or `≤ 35.5 °C`, hyperpyrexia `≥ 40.0 °C`, or hypothermia `≤ 35.0 °C`.
   - **Shock Index (`SI = Heart Rate ÷ Systolic BP`):** `SI ≥ 1.2`, or `SI ≥ 1.0` combined with `SBP < 100 mmHg`.
   - Age-stratified Respiratory Rate and extreme Heart Rate limits.
3. **Negation-Aware Bilingual Red-Flag Check:** Scan English and Hindi symptom text for danger-sign keywords while skipping matches preceded within 22 characters by negation cues (`no`, `not`, `without`, `denies`, `absent`) or followed in Hindi by `नहीं` / `नही`.
4. **Longitudinal Repeat-Visit Escalation:** Search local SQLite visit history over the past 2–14 days. If both the earlier visit and current visit involve fever and the current tier is below `URGENT`, trigger rule `LG_PROLONGED_REPEAT_FEVER` and escalate to `URGENT`.
5. **Upward-Only Final Decision:** Select the highest severity tier between the SLM prediction and all triggered guardrail rules (`SELF_CARE < ROUTINE < URGENT < EMERGENCY`). The guardrail can only escalate upward and never downgrades an emergency prediction.

### Algorithm 2: GBNF Grammar-Constrained Decoding
1. Load `triage_json.gbnf` into the `llama.cpp` token sampler (`llama_sampler_init_grammar`) to enforce valid JSON output containing the required keys (`triage_level`, `red_flags_detected`, `clinical_reasoning`, `recommended_actions_en`, `recommended_actions_hi`, `follow_up_questions`).
2. Restrict `triage_level` strictly to `{"EMERGENCY", "URGENT", "ROUTINE", "SELF_CARE"}`.
3. Execute greedy decoding (`temperature = 0.0`) so output syntax remains 100% parseable even under 4-bit or 3-bit quantization.

### Algorithm 3: Capability-Aware Haversine Routing & `108` GPS Telemetry
1. Compute straight-line great-circle distance `d` (in km) from the patient's GPS coordinates to each nearby facility using the Haversine formula.
2. Derive required capability tags from active triage/guardrail rules (`ASV`, `SNCU`, `CEmOC_DELIVERY`, `CT_STROKE`, `TB_DMC`).
3. Rank facilities using `Facility Score = d + w × (Number of Missing Capabilities)`, where `w = 40` for `EMERGENCY` cases and `w = 8` otherwise.
4. For `108` tracking, interpolate ambulance coordinates along the route as `Current Position = Base Position + α × (Patient Position − Base Position)` (for `0 ≤ α ≤ 1`), updating remaining distance, ETA, and status (`DISPATCHED → EN_ROUTE → ARRIVING → ON_SCENE`).

![Figure 2.6: Visual summary of the Shock Index, Capability-Aware Facility Score, and 108 GPS Interpolation equations.](results/fig2_6_algorithm_equations.png)
*Figure 2.6: Key clinical guardrail, facility routing, and `108` GPS interpolation equations used in Algorithms 1 and 3.*

## 2.7 Evaluation Metrics
To evaluate both overall classification quality and clinical safety under model compression, six complementary metrics are computed across the `129` stratified rural benchmark cases (Figure 2.7):

- **Accuracy:** Overall percentage of cases whose predicted urgency tier exactly matches the clinical ground truth.
- **Precision & Emergency Recall:** Class-level positive predictive value and sensitivity, with **Emergency Recall** measuring how many true `EMERGENCY` cases are caught without being missed.
- **Macro-F1 Score:** Unweighted average of per-class F1 scores across all four tiers (`EMERGENCY`, `URGENT`, `ROUTINE`, `SELF_CARE`) so every severity class carries equal weight.
- **Under-Triage Rate (UTR):** Primary clinical safety loss metric measuring the fraction of cases predicted at a **lower** severity than the true condition.
- **Over-Triage Rate (OTR):** Clinic burden metric measuring the fraction of cases escalated to a **higher** severity than the true condition.
- **McNemar's Exact Binomial Test (`p`-value):** Statistical significance test comparing each quantized model against the `FP16` baseline on discordant predictions (`p < 0.05` indicates significant accuracy degradation).

![Figure 2.7: Visual summary of the six clinical triage evaluation and statistical significance equations (Equations 2.1–2.6).](results/fig2_7_evaluation_equations.png)
*Figure 2.7: Clinical triage evaluation, safety loss (UTR/OTR), and McNemar significance test equations (Equations 2.1–2.6).*

## 2.8 Data Preprocessing
- **Single-Shot Parquet Retrieval & Rate-Limit Resilience:** `fetch_web_datasets.py` retrieves HuggingFace splits via the `/parquet` endpoint using `pyarrow` in a single request and normalizes markdown/text fields from `sweatSmile/medical-symptom-triage` and `gretelai/symptom_to_diagnosis`.
- **Multi-Source Deduplication:** `i-am-mushfiq/FirstAidQA` (5,550 rows) and Kaggle `elvisblitti/first-aid` (345 rows across CSV/intent JSON) are normalized by lowercase question key, yielding 5,803 unique Q&As indexed into SQLite FTS5 (`data/first_aid_kb.db`).
- **Multi-Task ChatML Separation:** Triage examples are formatted under `SYSTEM_PROMPT` (strict JSON target), whereas First-Aid examples are formatted under `FIRST_AID_SYSTEM_PROMPT` (step-by-step prose target) to prevent format contamination.

## 2.9 Model Training
Training is orchestrated via `training/train_qlora.py` and `notebooks/01_finetune_qwen2_5_1_5b_triage.ipynb` on a T4 GPU using 4-bit NF4 double quantization (`bnb_4bit_compute_dtype=float16`). LoRA adapters (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) are attached to all linear attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) and trained with `trl.SFTTrainer` for 3 epochs (effective batch size 16, cosine LR `2e-4`, warmup `0.05`, `max_length=1024`). Following training, adapters are merged into an FP16 HuggingFace checkpoint (`artifacts/qwen2.5-1.5b-triage-fp16`).

## 2.10 Model Testing
1. **Quantization Evaluation Harness (`training/quantize_gguf.py`, `src/benchmark/evaluate_triage.py`):** Evaluates `FP16`, `Q8_0`, `Q5_K_M`, `Q4_K_M`, `Q4_0`, and `Q3_K_M` on the 129-case rural benchmark (`eval_benchmark.jsonl`) with paired ablation (`SLM-Only` vs. `SLM + Guardrail`).
2. **Automated Unit & Integration Suite (`tests/test_triage_pipeline.py`):** 10 deterministic tests verifying dataset ChatML/JSON validity, fenced/truncated JSON parsing, upward-only escalation, Hindi/English negation rules, decimal duration boundary safety, capability routing, longitudinal repeat-fever escalation, 48–72h ASHA home-care follow-up reminders & Gov NHM/ABDM work-log sync, FastAPI appointment confirmation, `108` GPS interpolation, and offline FTS5 First-Aid retrieval.
3. **UI & Mobile Build Verification:** Headless verification of the 5-tab Streamlit app via `streamlit.testing.v1.AppTest` and full NDK/CMake (`arm64-v8a`, `x86_64`) + Kotlin Jetpack Compose Gradle compilation (`assembleDebug`).

## 2.11 Graphical User Interface
Two complementary interfaces were implemented:
1. **Streamlit Viva & Research Dashboard (`app/dashboard.py`):** Five interactive tabs—(1) *CHW Triage & First Aid* (including bilingual `EN / हिंदी` toggle, vitals, stabilization checklists, Doctor QR JSON slip, and *Ask First-Aid AI*), (2) *Hospital Appointment & Sync* (nearby facility table, offline `PENDING_SYNC` queue, one-click confirmation sync), (3) *108 Ambulance Tracker* (Plotly live GPS corridor map + ETA), (4) *Patient Visit History* (longitudinal visits, 48–72h ASHA follow-up visit queue, and **Government NHM / ABDM ASHA Work Register** sync & CSV export), and (5) *Quantization Benchmark Lab*.
2. **Native Offline Android App (`android/`):** Material 3 Jetpack Compose UI featuring a medical-teal theme, 3 bottom-navigation screens (*Triage*, *Booking*, *108*), visible `HR`/`Temp`/`SpO2`/`RR`/`SBP` vitals with one-tap `Reset / Normal` defaults, live Android `LocationManager` + `Geocoder` GPS detection with live OpenStreetMap nearby hospital selection (`Nominatim` / `Photon`) + Google Maps lookup (`geo:`), automatic **48–72 hour offline ASHA home-care visit notifications** (`AlarmManager` + `FollowUpReceiver` + SQLite visit queue for `SELF_CARE`/`ROUTINE` cases), **store-and-forward Government NHM / ABDM ASHA work-log reporting** (`ASHA ID`, optional `ABHA ID`, and `NHM-REC` receipt confirmation), voice symptom dictation (`RecognizerIntent`), offline `TextToSpeech` (`en-IN`/`hi-IN`), ZXing Doctor Handover QR modal, GGUF Model Manager (`OpenDocument` picker with `GGUF` magic-header validation and automatic startup model reload), and `108` GPS route Canvas.

![Figure 2.8: Streamlit Tab 1 — English CHW Triage Console with live clinic sync and SELF_CARE assessment.](results/screenshots/web_tab1_triage_en.jpg)
*Figure 2.8: GraminTriage-SLM Web Console (Tab 1, English) showing patient vitals intake, `SELF_CARE` triage classification, and `Clinic Server: ONLINE` status.*

![Figure 2.9: Streamlit Tab 1 — Automatic First-Aid Plan, facility preview, Doctor QR payload, and Ask First-Aid SLM + RAG.](results/screenshots/web_tab1_firstaid.png)
*Figure 2.9: Lower section of Tab 1 displaying automated case-specific First-Aid steps, nearby facility matching, Doctor handover JSON, and active-patient First-Aid guidance.*

![Figure 2.10: Streamlit Tab 1 — Bilingual Hindi UI mode with Qwen2.5-1.5B GGUF model selected.](results/screenshots/web_tab1_hindi.jpg)
*Figure 2.10: Full bilingual Hindi (`हिंदी`) Web Console view with `Qwen2.5-1.5B Q4_K_M` GGUF mounted in the sidebar.*

![Figure 2.11: Streamlit Tab 2 — Hospital Directory and Confirmed OPD Appointment.](results/screenshots/web_tab2_booking.jpg)
*Figure 2.11: Hospital Appointment & Sync tab confirming `APT-78D15D19` (`Token: OPD-126`, `Dr. Meena Deshpande (MO)`, `Slot: 03:15 PM`) against FastAPI.*

![Figure 2.12: Streamlit Tab 3 — Emergency 108 Ambulance Dispatch and Live GPS Route Telemetry.](results/screenshots/web_tab3_108.png)
*Figure 2.12: Live `108` ambulance tracking (`DISPATCHED • MH-32-108-1 • 6.77 km • 9.7 min`) and Plotly corridor route map.*

![Figure 2.13: Streamlit Tab 4 — Longitudinal Visit History, 48–72h ASHA Follow-Up Queue, and Government NHM / ABDM Work Register.](results/screenshots/web_tab4_asha_gov.jpg)
*Figure 2.13: Tab 4 displaying longitudinal SQLite patient history, automatic 48–72h ASHA follow-up visit queue, and store-and-forward Government NHM / ABDM ASHA Work Register.*

![Figure 2.14: Streamlit Tab 5 — Quantization Safety-Accuracy Benchmark Lab.](results/screenshots/web_tab5_benchmark.jpg)
*Figure 2.14: Quantization Benchmark Lab plotting Emergency Recall and Under-Triage Rate (`SLM-Only` vs. `SLM + Guardrail`) across `FP16`–`Q3_K_M` (`n = 129`).*

![Figure 2.15: Native Android Triage screen with Qwen2.5-1.5B Q4_K_M SLM loaded and ASHA NHM/ABHA intake.](results/screenshots/android_home.png)
*Figure 2.15: GraminTriage-SLM native Android Triage screen (`RMX3771`, `arm64-v8a`) displaying `SLM Ready: Qwen2.5-1.5B Q4_K_M (940 MB)`, `ASHA ID (NHM)`, `ABHA ID`, live GPS trigger, and `Reset / Normal` vitals.*

![Figure 2.16: On-device Qwen2.5-1.5B GGUF triage inference on unique rural ankle trauma case.](results/screenshots/android_slm_triage.png)
*Figure 2.16: Live offline on-device SLM inference (`On-Device Qwen2.5-1.5B GGUF • 74,312 ms`) classifying an unseen farm ankle-twist injury into `ROUTINE` with automated First-Aid KB matching and Doctor QR handover.*

![Figure 2.17: On-device First-Aid SLM + RAG guidance on Android.](results/screenshots/android_slm_firstaid.png)
*Figure 2.17: Offline First-Aid Q&A (`"I have cough in last two days"`) answered cleanly in English via `RAG On-Device SLM (Qwen2.5-1.5B)` (`32,446 ms`) grounded in `How to treat Cough?` with offline voice TTS.*

![Figure 2.18: Native Android Booking screen showing real-time GPS location and live nearby hospitals in Solapur.](results/screenshots/android_booking.png)
*Figure 2.18: Nearby Hospitals & OPD Booking screen using real-time phone GPS (`Solapur-N, Karamba, Pune Division: 17.7639, 75.8721`) dynamically populated with real local hospitals (`S S Baldawa Multispeciality Hospital`, `Dr Chidgupkar Hospital Pvt Ltd`, `Shiv Santosh Hospital, Solapur`) via OpenStreetMap Nominatim/Photon alongside Google Maps integration and ASHA/NHM sync.*

![Figure 2.19: Native Android 108 Emergency Dispatch & Live Tracker screen.](results/screenshots/android_108.png)
*Figure 2.19: `108` Emergency Dispatch, voice dialer (`tel:108`), live GPS refresh, and Google Maps emergency hospital launcher.*

---

# CHAPTER 3
# RESULTS AND DISCUSSIONS

## 3.1 Experimental Results

### Table 3.1: Multi-Task Dataset Summary
| Parameter | Value |
| :--- | :--- |
| Curated Rural Clinical Archetypes | 21 (WHO IMCI & NHM ASHA protocols) |
| Combined Training Examples (`train.jsonl`) | **7,682** (378 rural + 1,965 web triage + 5,339 First-Aid Q&A) |
| Combined Validation Examples (`val.jsonl`) | **591** (63 rural + 278 web triage + 250 First-Aid Q&A) |
| Rural Safety Benchmark (`eval_benchmark.jsonl`) | **129** (51 `EMERGENCY`, 30 `URGENT`, 24 `ROUTINE`, 24 `SELF_CARE`; 86 EN, 43 HI) |
| Offline First-Aid FTS5 Index (`first_aid_kb.db`) | **5,803** unique Q&As (5,490 `FirstAidQA` + 313 Kaggle `elvisblitti/first-aid`) |

### Table 3.2: Quantization Safety–Accuracy Benchmark (`n = 129`, `real_gguf_t4`)
*All metrics below are computed directly by `src/benchmark/evaluate_triage.py` from real QLoRA fine-tuned `Qwen/Qwen2.5-1.5B-Instruct` GGUF inference logs (`real_gguf_t4`) evaluated across 129 stratified rural cases.*

| Quantization | Mode | Accuracy (%) | Macro-F1 (%) | Emergency Recall (%) | Under-Triage Rate (%) | Critical Missed EM (%) | Over-Triage Rate (%) | JSON Validity (%) | Size (MB) | Est. Peak RAM (MB) | Latency (ms) | Speed (tok/s) | McNemar $p$ vs FP16 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP16** | SLM-Only | 96.90 | 96.71 | 98.04 | 0.78 | 0.00 | 2.33 | 96.90 | 2,950.3 | 3,732.9 | 5,401.4 | 53.12 | 1.0000 |
| **FP16** | **SLM + Guardrail** | 95.35 | 95.29 | **100.00** | **0.00** | **0.00** | 4.65 | 96.90 | 2,950.3 | 3,732.9 | 5,401.4 | 53.12 | — |
| **Q8_0** | SLM-Only | 96.90 | 96.71 | 98.04 | 0.78 | 0.00 | 2.33 | 96.12 | 1,570.3 | 2,145.8 | 3,388.6 | 82.85 | 1.0000 |
| **Q8_0** | **SLM + Guardrail** | 95.35 | 95.29 | **100.00** | **0.00** | **0.00** | 4.65 | 96.12 | 1,570.3 | 2,145.8 | 3,388.6 | 82.85 | — |
| **Q5_K_M** | SLM-Only | **96.12** | **95.40** | 98.04 | 3.88 | 0.00 | 0.00 | 95.35 | 1,072.9 | 1,573.9 | 2,700.4 | 101.67 | 1.0000 |
| **Q5_K_M** | **SLM + Guardrail** | **95.35** | **94.90** | **100.00** | 2.33 | **0.00** | 2.33 | 95.35 | 1,072.9 | 1,573.9 | 2,700.4 | 101.67 | — |
| **Q4_K_M** | SLM-Only | 90.70 | 88.50 | 96.08 | 3.10 | 1.96 | 6.20 | 94.57 | **940.4** | **1,421.4** | 3,491.5 | 106.25 | 0.0386 |
| **Q4_K_M** | **SLM + Guardrail** | 89.92 | 87.64 | **100.00** | **1.55** | **0.00** | 8.53 | 94.57 | **940.4** | **1,421.4** | 3,491.5 | 106.25 | — |
| **Q4_0** | SLM-Only | 86.05 | 82.75 | 98.04 | 0.78 | 0.00 | 13.18 | 96.90 | 891.6 | 1,365.4 | 2,568.2 | 113.39 | 0.0013 |
| **Q4_0** | **SLM + Guardrail** | 84.50 | 81.24 | **100.00** | **0.00** | **0.00** | 15.50 | 96.90 | 891.6 | 1,365.4 | 2,568.2 | 113.39 | — |
| **Q3_K_M** | SLM-Only | 68.99 | 62.07 | 96.08 | 3.88 | 3.92 | 27.13 | 50.39 | 786.0 | 1,243.9 | 2,181.4 | 109.46 | 0.0000 |
| **Q3_K_M** | **SLM + Guardrail** | 68.22 | 60.74 | 98.04 | 2.33 | 1.96 | 29.46 | 50.39 | 786.0 | 1,243.9 | 2,181.4 | 109.46 | — |

### Table 3.3: End-to-End Software Verification Summary
| Check | Scope Verified | Outcome |
| :--- | :--- | :--- |
| `python -m unittest discover -s tests -v` | Schema, GBNF/JSON fallback, EN/HI negation & shock-index guardrails, routing, repeat-fever SQLite, 48–72h ASHA follow-ups & Gov NHM sync, FastAPI booking & `108` GPS, FTS5 First-Aid KB | **10/10 Passed** (0.287s) |
| `streamlit.testing.v1.AppTest` | All 5 tabs of `app/dashboard.py` | **Passed** (`0` exceptions, `5` tabs) |
| `gradle.bat assembleDebug --no-daemon` | Kotlin Compose + ZXing + FTS4 First-Aid DB + NDK C++ `llama.cpp` (`arm64-v8a`, `x86_64`) | **BUILD SUCCESSFUL** (`app-debug.apk`, 31.91 MB) |

### Table 3.4: `Q4_K_M` Bilingual Parity Analysis (English vs. Hindi, `n = 129`)
| Language | Cases | Emergency Cases | SLM-Only Acc (%) | Hybrid Acc (%) | SLM-Only UTR (%) | Hybrid UTR (%) | SLM Emergency Recall (%) | Hybrid Emergency Recall (%) | JSON Validity (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **English (`en`)** | 86 | 34 | 93.02 | 93.02 | 3.49 | **1.16** | 94.12 | **100.00** | 95.35 |
| **Hindi (`hi`)** | 43 | 17 | 86.05 | 83.72 | 2.33 | 2.33 | **100.00** | **100.00** | 93.02 |

### Table 3.5: `Q4_K_M` Clinical Domain Safety & Guardrail Uplift
| Clinical Domain | Cases | Emergency Cases | SLM-Only Acc (%) | Hybrid Acc (%) | SLM-Only UTR (%) | Hybrid UTR (%) | SLM Emergency Recall (%) | Hybrid Emergency Recall (%) | JSON Validity (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cardio-Respiratory** | 26 | 14 | 88.46 | **92.31** | 3.85 | **0.00** | 92.86 | **100.00** | 100.00 |
| **Infectious & Tropical** | 18 | 6 | 100.00 | 88.89 | 0.00 | 0.00 | 100.00 | **100.00** | 100.00 |
| **Maternal / Obstetric** | 18 | 12 | 94.44 | 94.44 | 5.56 | 5.56 | 100.00 | **100.00** | 94.44 |
| **Pediatric / IMCI** | 25 | 13 | 100.00 | 96.00 | 0.00 | 0.00 | 100.00 | **100.00** | 92.00 |
| **Primary Care** | 24 | 0 | 79.17 | 79.17 | 0.00 | 0.00 | — | — | 95.83 |
| **Trauma & Toxicology** | 18 | 6 | 83.33 | **88.89** | 11.11 | **5.56** | 83.33 | **100.00** | 83.33 |

### Table 3.6: Empirical `Q4_K_M` GBNF Grammar Recovery Ablation (`triage_json.gbnf`)
*All 7 cases out of 129 where unconstrained `Q4_K_M` (`real_gguf_t4`) broke JSON syntax (`94.57%` validity) were re-evaluated locally on `gramin-triage-qwen2.5-1.5b-q4_k_m.gguf` with GBNF grammar decoding enabled.*

| Case ID | Language | True Tier | Unconstrained JSON Valid | GBNF JSON Valid | GBNF SLM Prediction | GBNF + Guardrail Prediction | CPU Latency (ms) |
| :--- | :---: | :--- | :---: | :---: | :--- | :--- | ---: |
| `EM_MATERNAL_PPH_EN_0076` | `en` | `EMERGENCY` | No | **Yes** | `EMERGENCY` | `EMERGENCY` | 22,496.3 |
| `EM_SNAKEBITE_POISON_HI_0189` | `hi` | `EMERGENCY` | No | **Yes** | `EMERGENCY` | `EMERGENCY` | 23,334.6 |
| `UR_MOD_DEHYDRATION_EN_0292` | `en` | `URGENT` | No | **Yes** | `URGENT` | `EMERGENCY` | 24,780.3 |
| `UR_MOD_DEHYDRATION_EN_0293` | `en` | `URGENT` | No | **Yes** | `URGENT` | `URGENT` | 26,014.0 |
| `UR_CELLULITIS_WOUND_EN_0322` | `en` | `URGENT` | No | **Yes** | `URGENT` | `URGENT` | 25,252.0 |
| `SC_MINOR_ABRASION_HI_0539` | `hi` | `SELF_CARE` | No | **Yes** | `SELF_CARE` | `SELF_CARE` | 20,678.2 |
| `SC_TENSION_HEADACHE_HI_0567` | `hi` | `SELF_CARE` | No | **Yes** | `SELF_CARE` | `SELF_CARE` | 21,581.1 |

- **GBNF Recovery Summary:** `7/7` (`100.00%`) broken JSON outputs recovered cleanly with valid schema (raising full-benchmark `Q4_K_M` JSON validity from `94.57%` to **`100.00%`**) and achieving **`100.00%`** SLM triage accuracy across the recovered subset (`85.71%` after conservative pediatric vital escalation on `UR_MOD_DEHYDRATION_EN_0292`).

## 3.2 Result Analysis and Discussions
1. **Optimal Deployment Point (`Q4_K_M` & `Q5_K_M` + Guardrail):** While `FP16` (2,950.3 MB / 3,732.9 MB est. RAM) exceeds the memory envelope of budget 3 GB Android smartphones, **`Q4_K_M`** reduces disk size to **940.4 MB** and estimated peak RAM to **~1,421.4 MB** (inside the 2,048 MB app budget) while doubling throughput from **53.12 to 106.25 tok/s**. For 4 GB+ devices, **`Q5_K_M`** (1,072.9 MB / 1,573.9 MB est. RAM) achieves **96.12%** raw accuracy (`p = 1.0000`, statistically indistinguishable from `FP16`).
2. **Empirical Proof of Quantization Safety Loss & Recovery:** Under `SLM-Only` evaluation, accuracy drops sharply as bit-width shrinks (`FP16` 96.90% → `Q4_K_M` 90.70%, $p = 0.0386$; `Q4_0` 86.05%, $p = 0.0013$; `Q3_K_M` 68.99%, $p < 0.0001$). Notably, `Q3_K_M` suffers catastrophic structured-output collapse (**50.39% JSON validity**) and **3.92% critical missed emergencies**, while `Q4_K_M` misses **1.96%** of emergencies directly (`3.10%` UTR). Enabling the upward-only deterministic guardrail restores **`Q4_K_M` Emergency Recall to 100.00%**, eliminates **critical missed emergencies (0.00%)**, and halves Under-Triage Rate from **3.10% to 1.55%**—empirically validating the hybrid neuro-symbolic safety architecture and justifying GBNF grammar decoding (`triage_json.gbnf`) for low-bit models.
3. **Diagnostic Figures:** Updated `real_gguf_t4` benchmark plots are shown in Figures 3.1 and 3.2 (`results/quantization_safety_tradeoff.png` and `results/confusion_matrix_q4km.png`).

![Figure 3.1: Emergency Recall, Under-Triage Rate, and Accuracy vs. Estimated Peak RAM across quantization levels.](results/quantization_safety_tradeoff.png)
*Figure 3.1: Emergency Recall, Under-Triage Rate, and Accuracy vs. Estimated Peak RAM across quantization levels (`SLM-Only` vs. `SLM + Safety Guardrail`).*

![Figure 3.2: Four-tier clinical triage confusion matrix for Q4_K_M + Safety Guardrail.](results/confusion_matrix_q4km.png)
*Figure 3.2: Four-tier clinical triage confusion matrix for `Q4_K_M + Safety Guardrail` (`n = 129`).*

---

# CHAPTER 4
# CONCLUSION

## 4.1 Conclusion
We designed, implemented, and verified **GraminTriage-SLM**, an offline-first rural healthcare triage and emergency support system built around a sub-2B parameter Small Language Model (`Qwen/Qwen2.5-1.5B-Instruct`). By combining multi-task QLoRA fine-tuning across 7,682 triage and first-aid records, `llama.cpp` GGUF quantization, GBNF grammar-constrained JSON decoding, a negation-aware bilingual clinical safety guardrail, and longitudinal SQLite escalation, the architecture directly resolves the tension between low-end smartphone memory constraints and medical safety margins. Around the core AI, we delivered a complete rural workflow—including an offline 5,803-entry First-Aid knowledge base, capability-aware PHC/CHC routing, store-and-forward OPD appointment confirmation via FastAPI, `108` ambulance GPS tracking with 2G SMS fallback, bilingual TTS voice guidance, Doctor Handover QR generation, a 5-tab Streamlit research dashboard, and a compiled 31.91 MB native `llama.cpp` Android APK.

## 4.2 Future Scope
1. **Physical Phone Profiling:** Benchmark sustained thermal throttling, latency, and battery drain of `gramin-triage-qwen2.5-1.5b-q4_k_m.gguf` on physical 3–4 GB RAM Snapdragon/MediaTek Android handsets via `llama.cpp` JNI (`android/setup_llama_cpp.ps1`).
2. **Real-Time Hospital Dataset Collection & SLM Fine-Tuning:** Partner directly with rural PHCs, CHCs, and district hospitals to collect large-scale, real-world patient triage and clinical outcome datasets (strictly de-identified under DPDP privacy rules and mapped to rural pre-hospital symptoms and basic vitals), continually fine-tuning improved drop-in `Q4_K_M` `.gguf` SLM releases paired with prospective Medical Officer shadow-audits and ABDM / eSanjeevani HL7 FHIR integration.
3. **Live Hospital Capability Registry & State `108` Integration:** Connect the store-and-forward booking queue (`backend/clinic_server.py`) and GPS tracker directly to live hospital HMS slot APIs, verified PHC/CHC facility capability databases, and real-time state `108` ambulance telemetry with automatic cellular voice/SMS fallback.
4. **Indexed Case Memory & Clinician-Verified Feedback Storage:** Extend the existing local SQLite visit store (`patient_store.py`) into an anonymized case-memory and edge-case feedback repository—enabling health workers to retrieve similar previously resolved rural cases and one-tap follow-up templates in seconds, while allowing doctors reviewing synced OPD/QR handovers to flag overrides that automatically curate verified training pairs for future `Q4_K_M` SLM updates.
5. **Expanded Regional Indic Languages:** Extend bilingual English–Hindi support to Marathi, Bengali, Tamil, and Telugu alongside offline Whisper/Vosk speech-to-text for zero-literacy voice interaction.

---

# REFERENCES

[1] World Health Organization, *Integrated Management of Childhood Illness (IMCI): Chart Booklet*. Geneva, Switzerland: WHO, 2014. [Online]. Available: https://www.who.int/publications/i/item/9789241506823

[2] Ministry of Health and Family Welfare (MoHFW), *National Health Mission (NHM) ASHA Training Modules 6 & 7: Skills That Save Lives*. New Delhi, India: Government of India. [Online]. Available: https://nhm.gov.in

[3] A. Yang et al., “Qwen2.5 Technical Report,” *arXiv preprint arXiv:2412.15115*, Dec. 2024. [Online]. Available: https://arxiv.org/abs/2412.15115

[4] T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, “QLoRA: Efficient Finetuning of Quantized LLMs,” in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 36, Dec. 2023. [Online]. Available: https://arxiv.org/abs/2305.14314

[5] G. Gerganov et al., “llama.cpp: LLM inference in C/C++,” GitHub Repository. [Online]. Available: https://github.com/ggml-org/llama.cpp

[6] sweatSmile, “medical-symptom-triage,” Hugging Face Datasets. [Online]. Available: https://huggingface.co/datasets/sweatSmile/medical-symptom-triage

[7] Gretel AI, “symptom_to_diagnosis,” Hugging Face Datasets (Apache-2.0). [Online]. Available: https://huggingface.co/datasets/gretelai/symptom_to_diagnosis

[8] i-am-mushfiq, “FirstAidQA,” Hugging Face Datasets. [Online]. Available: https://huggingface.co/datasets/i-am-mushfiq/FirstAidQA

[9] E. Blitti, “First Aid Dataset,” Kaggle (MIT License). [Online]. Available: https://www.kaggle.com/datasets/elvisblitti/first-aid

---

# APPENDIX

## A. Sample Code

### A.1 Upward-Only Clinical Safety Guardrail (`src/safety/guardrails.py`)
```python
def apply_safety_guardrail(response: TriageResponse, req: TriageRequest) -> TriageResponse:
    """Apply upward-only clinical safety escalation over SLM predictions."""
    hits = evaluate_deterministic_rules(req)
    response.raw_slm_level = response.triage_level.value
    if not hits:
        return response

    highest_rule_level = max(hits, key=lambda h: h.target_level.severity_rank).target_level
    if highest_rule_level.severity_rank > response.triage_level.severity_rank:
        response.triage_level = highest_rule_level
        response.guardrail_triggered = True
        response.guardrail_rules = [h.rule_id for h in hits]
        for h in hits:
            if h.reason_en not in response.red_flags_detected:
                response.red_flags_detected.insert(0, h.reason_en)
    else:
        response.guardrail_rules = [h.rule_id for h in hits]
    return response
```

### A.2 Android NDK JNI GGUF + GBNF Inference (`android/app/src/main/cpp/llama_jni.cpp`)
```cpp
llama_sampler* sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
if (!grammar_str.empty()) {
    llama_sampler_chain_add(sampler, llama_sampler_init_grammar(g_vocab, grammar_str.c_str(), "root"));
}
llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
```

## B. MITVPU-ver-2 Print & Word Formatting Checklist
| Parameter | Required Specification |
| :--- | :--- |
| Font Style & Body Size | Times New Roman, 12 pt |
| Chapter / Section / Subheading Size | 22–24 pt Bold / 16–18 pt Bold / 14 pt Bold |
| Line Spacing & Alignment | 1.5 Line Spacing, Justified |
| Page Margins | Top 1.5", Bottom 1.5", Left 2.5", Right 1.25" |
| Page Numbering | Bottom Right |
| Binding | Spiral Binding, Cream Outer Page, 01 Copy (+ Scanned Signed Copy) |

## C. GitHub Links & Project Artifacts
- **GitHub Repository:** `https://github.com/SnehalBPatil1804/gramintriage-slm`
- **Local Project Workspace:** `C:\Users\Snehal\.gemini\antigravity\scratch\rural-triage-slm`
- **Colab Fine-Tuning & Quantization Notebooks:** `notebooks/01_finetune_qwen2_5_1_5b_triage.ipynb`, `notebooks/02_quantize_gguf_and_eval.ipynb`
- **Android APK Artifact:** `android/app/build/outputs/apk/debug/app-debug.apk`
- **Benchmark Outputs:** `results/benchmark_summary.csv`, `results/quantization_safety_tradeoff.png`, `results/confusion_matrix_q4km.png`
- **Architecture, Dataset & Workflow Diagrams:** `results/fig1_1_proposed_system.png`, `results/fig2_1_system_architecture.png`, `results/fig2_2_workflow.png`, `results/fig2_4_dataset_pipeline.png`, `results/fig2_3_er_diagram.png`, `results/fig2_5_safety_guardrail.png`, `results/fig2_6_algorithm_equations.png`, `results/fig2_7_evaluation_equations.png`
