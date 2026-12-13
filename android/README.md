# GraminTriage-SLM Android App (100% Offline, No Internet Permission)

Native **Kotlin + Jetpack Compose + `llama.cpp` NDK/JNI** Android application designed for low-end rural Android devices (Android 8.0+ / `minSdk 26`, 3–4 GB RAM).

## Key Features
- **Zero Cloud Dependency**: `AndroidManifest.xml` intentionally omits `android.permission.INTERNET`.
- **On-Device GGUF Inference**: Runs quantized `Qwen2.5-1.5B-Instruct` (`Q4_K_M` ~938 MB) via `llama.cpp` JNI (`arm64-v8a`).
- **Hybrid Safety Guardrail**: Deterministic WHO IMCI / NHM ASHA upward-only escalation layer in Kotlin protects against quantization-induced under-triage.
- **Bilingual Field UI**: Instant `English / हिंदी` toggle tailored for ASHA and ANM workers.

## Setup & Build

### 1. (Recommended) Enable Full Native `llama.cpp` C++ Engine
Run the helper script from `android/` to fetch `llama.cpp` into `app/src/main/cpp/third_party/llama.cpp`:
```powershell
.\setup_llama_cpp.ps1
```
*(If skipped, CMake automatically builds in guardrail/protocol-ready mode so the APK still compiles and runs cleanly.)*

### 2. Build Debug APK
```powershell
gradle assembleDebug
```
Output APK: `app/build/outputs/apk/debug/app-debug.apk`

### 3. Sideload APK & Quantized `.gguf` Model onto Android Phone
```powershell
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb push ..\artifacts\gguf\gramin-triage-qwen2.5-1.5b-q4_k_m.gguf /sdcard/Download/
```
Then open **GraminTriage** on the phone, tap **Model**, and select the `.gguf` file from Downloads.
