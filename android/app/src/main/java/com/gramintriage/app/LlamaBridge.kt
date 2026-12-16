package com.gramintriage.app

import android.content.Context
import android.net.Uri
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream

data class FirstAidQaResult(
    val answer: String,
    val backend: String,
    val references: List<FirstAidKbEntry>,
    val latencyMs: Long
)

object LlamaBridge {

    private var nativeLibLoaded = false
    private var modelLoaded = false
    var loadedModelPath: String? = null
        private set

    init {
        nativeLibLoaded = try {
            System.loadLibrary("gramintriage_jni")
            true
        } catch (_: UnsatisfiedLinkError) {
            false
        }
    }

    private external fun nativeIsCompiledWithLlama(): Boolean
    private external fun nativeLoadModel(modelPath: String, nThreads: Int, nCtx: Int): Boolean
    private external fun nativeInfer(prompt: String, grammarText: String, maxTokens: Int): String
    private external fun nativeUnload()

    private var cachedGrammar: String? = null

    fun loadGrammarAsset(context: Context): String {
        if (cachedGrammar == null) {
            cachedGrammar = runCatching {
                context.assets.open("triage_json.gbnf").bufferedReader().use { it.readText() }
            }.getOrDefault("")
        }
        return cachedGrammar ?: ""
    }

    fun isLlamaCppReady(): Boolean = nativeLibLoaded && runCatching { nativeIsCompiledWithLlama() }.getOrDefault(false)

    fun isModelLoaded(): Boolean = modelLoaded

    fun verifyGgufHeader(file: File): Boolean {
        if (!file.exists() || file.length() < 16) return false
        return runCatching {
            FileInputStream(file).use { fis ->
                val magic = ByteArray(4)
                fis.read(magic) == 4 && String(magic, Charsets.US_ASCII) == "GGUF"
            }
        }.getOrDefault(false)
    }

    fun copyModelFromUri(context: Context, uri: Uri): File? {
        return runCatching {
            val modelsDir = File(context.filesDir, "models").apply { mkdirs() }
            val outFile = File(modelsDir, "selected_triage_model.gguf")
            context.contentResolver.openInputStream(uri)?.use { input ->
                FileOutputStream(outFile).use { output ->
                    input.copyTo(output, bufferSize = 64 * 1024)
                }
            }
            if (verifyGgufHeader(outFile)) outFile else {
                outFile.delete()
                null
            }
        }.getOrNull()
    }

    fun loadModel(path: String, nThreads: Int = 4, nCtx: Int = 1024): Boolean {
        if (!isLlamaCppReady()) {
            modelLoaded = false
            return false
        }
        val ok = nativeLoadModel(path, nThreads, nCtx)
        modelLoaded = ok
        loadedModelPath = if (ok) path else null
        return ok
    }

    fun unloadModel() {
        if (nativeLibLoaded) {
            runCatching { nativeUnload() }
        }
        modelLoaded = false
        loadedModelPath = null
    }

    fun formatChatMlPrompt(req: TriageRequest): String {
        val ageStr = if (req.ageYears < 1.0) "${(req.ageYears * 12).toInt()} months" else "${req.ageYears} years"
        val pregStr = if (req.pregnant) "Yes" else "No"
        val userMsg = "Patient: $ageStr, ${req.sex}, Pregnant: $pregStr\nDuration: ${req.durationDays} days\nVitals: ${req.vitals.toSummary()}\nSymptoms: ${req.symptoms.trim()}"
        val sysMsg = "You are GraminTriage, an offline clinical triage assistant for rural Community Health Workers (ASHA/ANM) in India following WHO IMCI and NHM guidelines. Classify into EMERGENCY, URGENT, ROUTINE, or SELF_CARE. Respond ONLY with valid JSON."
        return "<|im_start|>system\n$sysMsg<|im_end|>\n<|im_start|>user\n$userMsg<|im_end|>\n<|im_start|>assistant\n"
    }

    fun assessPatient(req: TriageRequest, enableGuardrail: Boolean = true, grammarText: String = ""): TriageResult {
        val start = System.currentTimeMillis()
        when (FirstAidKbHelper.classifyNonClinicalInput(req.symptoms, req.vitals)) {
            "wellness" -> {
                return TriageResult(
                    triageLevel = TriageLevel.SELF_CARE,
                    redFlagsDetected = emptyList(),
                    clinicalReasoning = "Patient reports feeling well and entered vital signs are within normal limits.",
                    actionsEn = listOf(
                        "No medical intervention or hospital visit needed right now.",
                        "Enter actual symptoms and re-run triage if discomfort develops later."
                    ),
                    actionsHi = listOf(
                        "मरीज सामान्य महसूस कर रहा है और वाइटल्स सामान्य हैं। अभी अस्पताल जाने की आवश्यकता नहीं है।",
                        "यदि बाद में कोई लक्षण दिखे तो दर्ज करके पुनः जांच करें।"
                    ),
                    followUpQuestions = emptyList(),
                    guardrailTriggered = false,
                    guardrailRules = emptyList(),
                    engineMode = "Clinical Input Check",
                    latencyMs = (System.currentTimeMillis() - start).coerceAtLeast(1L)
                )
            }
            "greeting" -> {
                return TriageResult(
                    triageLevel = TriageLevel.SELF_CARE,
                    redFlagsDetected = emptyList(),
                    clinicalReasoning = "Conversational greeting entered without clinical symptoms.",
                    actionsEn = listOf(
                        "Please enter actual patient symptoms (e.g., fever, cough, chest pain, snakebite) before running Offline Triage."
                    ),
                    actionsHi = listOf(
                        "कृपया ऑफलाइन ट्रायज से पहले वास्तविक लक्षण लिखें (जैसे: बुखार, खांसी, सीने में दर्द, सांप का काटना)।"
                    ),
                    followUpQuestions = emptyList(),
                    guardrailTriggered = false,
                    guardrailRules = emptyList(),
                    engineMode = "Clinical Input Prompt",
                    latencyMs = (System.currentTimeMillis() - start).coerceAtLeast(1L)
                )
            }
        }
        val rawResult = if (modelLoaded && isLlamaCppReady()) {
            val rawText = nativeInfer(formatChatMlPrompt(req), grammarText, 320)
            parseSlmJson(rawText, System.currentTimeMillis() - start)
        } else {
            protocolFallbackPredict(req, System.currentTimeMillis() - start)
        }
        return if (enableGuardrail) {
            ClinicalSafetyGuardrail.applyUpwardGuardrail(rawResult, req)
        } else {
            rawResult
        }
    }

    fun answerFirstAid(
        context: Context,
        question: String,
        activeReq: TriageRequest? = null,
        activeRes: TriageResult? = null,
        isHindi: Boolean = false,
        useRagSlm: Boolean = true
    ): FirstAidQaResult {
        val start = System.currentTimeMillis()
        val nonClinical = FirstAidKbHelper.classifyNonClinicalInput(question, null)
        if (nonClinical == "wellness") {
            val msg = if (isHindi) {
                "अच्छा लगा कि मरीज ठीक महसूस कर रहा है! यदि बाद में कोई चोट, बुखार या लक्षण दिखे तो यहाँ लिखें।"
            } else {
                "Glad to hear the patient is feeling fine! If any injury, fever, or symptom occurs later, describe it here for instant First-Aid steps."
            }
            return FirstAidQaResult(msg, "Offline Health Check", emptyList(), (System.currentTimeMillis() - start).coerceAtLeast(1L))
        }
        if (nonClinical == "greeting" && !(activeReq != null && "inko" in question.lowercase())) {
            val msg = if (isHindi) {
                "नमस्ते! मैं GraminTriage-SLM हूँ। कृपया चोट, लक्षण या आपात स्थिति पूछें (जैसे: जलना, सांप काटना, खांसी, बुखार, खून बहना)।"
            } else {
                "Hello! I am GraminTriage-SLM, your offline health assistant. Ask any First-Aid or injury question (e.g., burn, snakebite, bleeding, cough, fever)."
            }
            return FirstAidQaResult(msg, "Offline Assistant", emptyList(), (System.currentTimeMillis() - start).coerceAtLeast(1L))
        }

        val terms = FirstAidKbHelper.extractClinicalTerms(question)
        val primaries = FirstAidKbHelper.extractPrimaryConcepts(question)
        val activeIsClinical = activeReq != null && FirstAidKbHelper.classifyNonClinicalInput(activeReq.symptoms, activeReq.vitals) == null
        val canUseRag = useRagSlm && modelLoaded && isLlamaCppReady() && (terms.isNotEmpty() || (activeIsClinical && activeRes != null))
        val searchQ = if (terms.isNotEmpty()) question else (if (activeIsClinical) activeReq?.symptoms ?: question else "")
        val refs = if (searchQ.isNotBlank()) FirstAidKbHelper.search(context, searchQ, limit = 3) else emptyList()

        val ctxText = if (terms.isEmpty() && activeIsClinical && activeReq != null && activeRes != null) {
            "Active Patient: Symptoms=${activeReq.symptoms}; RedFlags=${activeRes.redFlagsDetected.joinToString(", ")}."
        } else ""

        if (canUseRag) {
            val sysMsg = "You are a Rural First-Aid Guide in India. Respond ONLY in clear English (never Chinese). Summarize the Reference Protocol below into 4 accurate, practical numbered care steps strictly matching the patient's problem. Do NOT invent unrelated procedures like CPR unless the patient is unconscious or not breathing."
            val ragText = refs.take(2).joinToString("\n") { "- ${it.question}: ${it.answer.take(280)}" }
            val parts = mutableListOf<String>()
            if (ctxText.isNotEmpty()) parts.add(ctxText)
            if (ragText.isNotEmpty()) parts.add("Reference Protocol:\n$ragText")
            parts.add("Question: ${question.trim()}\nWrite 4 short numbered steps grounded strictly in the Reference Protocol above, plus when to visit PHC or call 108 if breathing difficulty occurs.")
            val userMsg = parts.joinToString("\n\n")
            val prompt = "<|im_start|>system\n$sysMsg<|im_end|>\n<|im_start|>user\n$userMsg<|im_end|>\n<|im_start|>assistant\n1. "
            val rawOut = nativeInfer(prompt, "", 160).trim()
            if (rawOut.isNotEmpty()) {
                val prefixed = if (rawOut.startsWith("1.")) rawOut else "1. $rawOut"
                val slmOut = prefixed.replace(Regex("""^1\.\s*\d+\.\s*"""), "1. ")
                return FirstAidQaResult(slmOut, "RAG On-Device SLM (Qwen2.5-1.5B)", refs, System.currentTimeMillis() - start)
            }
        }

        if (terms.isEmpty() && activeIsClinical && activeReq != null && activeRes != null) {
            val plan = FirstAidGuides.buildAutoPlan(activeReq, activeRes)
            val text = if (plan.cards.isNotEmpty()) {
                val c = plan.cards.first()
                val title = if (isHindi) c.titleHi else c.titleEn
                val steps = (if (isHindi) c.stepsHi else c.stepsEn).joinToString("\n• ", prefix = "• ")
                val donts = (if (isHindi) c.doNotHi else c.doNotEn).joinToString("\n⛔ ", prefix = "⛔ ")
                "$title\n$steps\n$donts"
            } else {
                val acts = if (isHindi) activeRes.actionsHi else activeRes.actionsEn
                "${activeRes.triageLevel.name}: ${acts.joinToString(" | ")}"
            }
            return FirstAidQaResult(text, "Offline Context Stabilization", refs, System.currentTimeMillis() - start)
        }

        if (terms.isEmpty()) {
            val msg = if (isHindi) {
                "कृपया चोट या स्थिति लिखें (जैसे: सांप ने काटा, जलना, खून बहना, बेहोशी) — या पहले ऊपर ट्रायज चलाएं।"
            } else {
                "Describe the injury or what is happening (e.g., burn, snakebite, bleeding, fracture, choking), or run patient triage above first."
            }
            return FirstAidQaResult(msg, "Clarification Prompt", emptyList(), System.currentTimeMillis() - start)
        }

        val ans = refs.firstOrNull()?.answer
            ?: "Keep airway clear, control bleeding with firm direct pressure, keep patient warm/calm, and call 108 if unstable."
        return FirstAidQaResult(ans, "Instant Offline First-Aid KB (5,803)", refs, System.currentTimeMillis() - start)
    }

    private fun parseSlmJson(rawText: String, latencyMs: Long): TriageResult {
        return runCatching {
            val startIdx = rawText.indexOf('{')
            val endIdx = rawText.lastIndexOf('}')
            val jsonStr = if (startIdx >= 0 && endIdx > startIdx) rawText.substring(startIdx, endIdx + 1) else rawText
            val obj = JSONObject(jsonStr)
            val level = TriageLevel.valueOf(obj.optString("triage_level", "URGENT").trim().uppercase())

            fun toList(key: String): List<String> {
                val arr = obj.optJSONArray(key) ?: return emptyList()
                return (0 until arr.length()).mapNotNull { arr.optString(it).takeIf { s -> s.isNotBlank() } }
            }

            TriageResult(
                triageLevel = level,
                redFlagsDetected = toList("red_flags_detected"),
                clinicalReasoning = obj.optString("clinical_reasoning", ""),
                actionsEn = toList("recommended_actions_en"),
                actionsHi = toList("recommended_actions_hi"),
                followUpQuestions = toList("follow_up_questions"),
                guardrailTriggered = false,
                guardrailRules = emptyList(),
                engineMode = "On-Device Qwen2.5-1.5B GGUF",
                latencyMs = latencyMs
            )
        }.getOrElse {
            TriageResult(
                triageLevel = TriageLevel.URGENT,
                redFlagsDetected = emptyList(),
                clinicalReasoning = "Quantized model output parse fallback; manual PHC verification advised.",
                actionsEn = listOf("Verify patient vitals and consult PHC Medical Officer if symptoms worsen."),
                actionsHi = listOf("वाइटल्स दोबारा जांचें और लक्षण बढ़ने पर PHC डॉक्टर से संपर्क करें।"),
                followUpQuestions = emptyList(),
                guardrailTriggered = false,
                guardrailRules = emptyList(),
                engineMode = "On-Device GGUF (Parse Fallback)",
                latencyMs = latencyMs
            )
        }
    }

    private fun protocolFallbackPredict(req: TriageRequest, latencyMs: Long): TriageResult {
        val hits = ClinicalSafetyGuardrail.evaluateRules(req)
        if (hits.isNotEmpty()) {
            val highest = hits.maxBy { it.targetLevel.severityRank }.targetLevel
            return TriageResult(
                triageLevel = highest,
                redFlagsDetected = hits.map { it.reasonEn },
                clinicalReasoning = "Offline WHO/NHM clinical protocol engine matched danger signs (no GGUF loaded).",
                actionsEn = hits.map { it.reasonEn },
                actionsHi = hits.map { it.reasonHi },
                followUpQuestions = listOf("Check airway, breathing, consciousness, and arrange transport."),
                guardrailTriggered = false,
                guardrailRules = hits.map { it.ruleId },
                engineMode = "Offline Protocol Engine",
                latencyMs = latencyMs
            )
        }

        val lower = req.symptoms.lowercase()
        val isRoutine = (req.vitals.tempC ?: 0.0) >= 37.8 ||
            (req.vitals.systolicBp ?: 0) >= 140 ||
            req.durationDays >= 3.0 ||
            listOf("ear", "rash", "itching", "कान", "दाने", "खुजली").any { it in lower }

        return if (isRoutine) {
            TriageResult(
                triageLevel = TriageLevel.ROUTINE,
                redFlagsDetected = emptyList(),
                clinicalReasoning = "No red flags detected; sub-acute symptoms suitable for PHC OPD evaluation.",
                actionsEn = listOf("Visit Sub-Center / PHC OPD within 1-2 days.", "Maintain hydration and monitor temperature."),
                actionsHi = listOf("1-2 दिन में उप-केंद्र या PHC OPD में दिखाएं।", "पर्याप्त पानी पिएं और बुखार की निगरानी करें।"),
                followUpQuestions = listOf("Have symptoms worsened in the last 24 hours?"),
                guardrailTriggered = false,
                guardrailRules = emptyList(),
                engineMode = "Offline Protocol Engine",
                latencyMs = latencyMs
            )
        } else {
            TriageResult(
                triageLevel = TriageLevel.SELF_CARE,
                redFlagsDetected = emptyList(),
                clinicalReasoning = "Mild acute symptoms with normal vitals and no WHO/NHM danger signs.",
                actionsEn = listOf("Manage at home with rest and fluids for 48 hours.", "Visit PHC immediately if fever or breathing difficulty develops."),
                actionsHi = listOf("घर पर आराम करें और पर्याप्त तरल पदार्थ लें।", "तेज बुखार या सांस की तकलीफ होने पर तुरंत PHC जाएं।"),
                followUpQuestions = listOf("Are symptoms improving after 48 hours?"),
                guardrailTriggered = false,
                guardrailRules = emptyList(),
                engineMode = "Offline Protocol Engine",
                latencyMs = latencyMs
            )
        }
    }
}
