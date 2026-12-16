package com.gramintriage.app

import android.content.Context
import android.database.sqlite.SQLiteDatabase
import java.io.File
import java.io.FileOutputStream

data class FirstAidKbEntry(
    val question: String,
    val answer: String,
    val source: String
)

object FirstAidKbHelper {
    private val STOPWORDS = setOf(
        "the", "and", "for", "with", "what", "when", "how", "why", "who", "where", "should", "could",
        "would", "can", "you", "your", "yours", "help", "first", "aid", "treat", "treatment", "care",
        "person", "patient", "someone", "anyone", "they", "them", "this", "that", "have", "has", "had",
        "main", "symptoms", "symptom", "do", "not", "does", "did", "are", "was", "were", "being", "been",
        "fine", "well", "good", "bad", "great", "awesome", "cool", "super", "happy", "nice", "meet",
        "okay", "ok", "alright", "hello", "helo", "hey", "hii", "namaste", "namaskar",
        "thanks", "thank", "thx", "welcome", "morning", "evening", "afternoon", "night", "doing", "going", "tell",
        "something", "anything", "nothing", "everything", "there", "here", "just", "very", "much",
        "more", "most", "some", "any", "only", "about", "know", "want", "need", "used", "using",
        "mild", "minor", "slight", "little", "normal", "healthy", "right", "now", "today", "yesterday",
        "after", "before", "during", "again", "really", "still", "already",
        "dinner", "lunch", "breakfast", "meal",
        "wrong", "problem", "issue", "complaints", "checking", "testing", "test",
        "name", "whats", "sup", "bye", "goodbye", "later", "joke", "weather", "made", "built", "created",
        "mein", "me", "inko", "isko", "unko", "kaise", "karu", "kare", "karna", "kya", "kaun", "naam", "madad",
        "batao", "hai", "hain", "tha", "thi", "gaya", "liye", "aur", "bahut", "lag", "hua", "hui",
        "raha", "rahi", "par", "koi", "nahi", "theek", "thik", "accha", "achha", "badhiya", "sab",
        "haal", "chaal", "hum", "aap", "tum", "kaisa", "kaisi", "hoon", "hu", "नमस्ते", "ठीक", "अच्छा",
        "last", "two", "one", "three", "four", "five", "day", "days", "week", "weeks", "since",
        "got", "feel", "feeling", "please", "sir", "madam", "doctor"
    )

    private val NON_CLINICAL_WORDS = STOPWORDS + setOf(
        "i", "im", "hi", "am", "is", "be", "for", "me", "my", "we", "our", "us",
        "but", "all", "no", "none", "who", "mai", "up", "time", "app", "bot", "slm",
        "ai", "gramintriage", "say", "talk", "chat", "bro", "friend", "yes", "yeah",
        "yep", "nope", "nah", "lol", "haha", "hehe", "hmm", "gm", "gn", "ty", "tq"
    )

    private val UNWELL_NEGATIONS = listOf(
        "not fine", "not well", "not good", "not feeling", "not ok", "not okay",
        "not healthy", "theek nahi", "thik nahi", "अच्छा नहीं", "ठीक नहीं"
    )

    private val WELLNESS_PHRASES = listOf(
        "i am fine", "i'm fine", "im fine", "am fine", "feeling fine", "feeling good",
        "feeling well", "feeling great", "doing fine", "doing well", "doing good",
        "all good", "all well", "i am good", "i'm good", "i am great", "i am ok",
        "i'm ok", "i am okay", "i'm okay", "nothing wrong", "no problem",
        "no symptoms", "no complaints", "healthy", "sab theek", "sab thik", "main theek",
        "mai theek", "सब ठीक", "मैं ठीक", "कोई समस्या नहीं", "कोई दिक्कत नहीं"
    )

    private val GREETING_PHRASES = listOf(
        "how are you", "how r u", "how do you do", "who are you", "what can you do",
        "what is your name", "whats your name", "what's your name", "whats up", "what's up",
        "nice to meet you", "who made you", "who built you", "who created you", "tell me a joke",
        "good morning", "good afternoon", "good evening", "good night", "good job",
        "hello", "hi", "hey", "namaste", "namaskar", "thank you", "thanks", "bye", "goodbye", "see you", "take care", "नमस्ते"
    )

    fun hasAbnormalVitals(vitals: PatientVitals?): Boolean {
        if (vitals == null) return false
        vitals.tempC?.let { if (it < 35.8 || it >= 37.8) return true }
        vitals.spo2?.let { if (it <= 93) return true }
        vitals.heartRate?.let { if (it > 110 || it < 50) return true }
        vitals.respRate?.let { if (it > 24 || it < 12) return true }
        vitals.systolicBp?.let { if (it < 95 || it >= 140) return true }
        return false
    }

    fun classifyNonClinicalInput(text: String, vitals: PatientVitals? = null): String? {
        val cleaned = Regex("""[^\w\s\u0900-\u097F']+""").replace(text.lowercase(), " ").trim()
        if (cleaned.isEmpty()) return "greeting"
        if (hasAbnormalVitals(vitals)) return null

        val rawTokens = Regex("""[\w\u0900-\u097F']+""").findAll(cleaned).map { it.value.trim('\'') }.toList()
        if (rawTokens.isEmpty()) return "greeting"

        val joinedRaw = rawTokens.joinToString(" ")
        if (UNWELL_NEGATIONS.any { it in joinedRaw }) return null

        val tokens = rawTokens.map { t ->
            if (t in NON_CLINICAL_WORDS) t else Regex("""(.)\1{2,}""").replace(t, "$1")
        }
        if (!tokens.all { it in NON_CLINICAL_WORDS || it.all(Char::isDigit) }) return null

        val joined = tokens.joinToString(" ")
        if (WELLNESS_PHRASES.any { it in joined }) return "wellness"
        if (GREETING_PHRASES.any { it in joined } || tokens.size <= 6) return "greeting"
        return "greeting"
    }

    private val HINGLISH_MAP = mapOf(
        "saanp" to listOf("snakebite", "snake", "venom"),
        "saamp" to listOf("snakebite", "snake", "venom"),
        "सांप" to listOf("snakebite", "snake", "venom"),
        "सर्पदंश" to listOf("snakebite", "snake", "venom"),
        "bichhu" to listOf("scorpion", "sting", "venom"),
        "बिच्छू" to listOf("scorpion", "sting"),
        "madhumakkhi" to listOf("bee", "sting", "wasp"),
        "tataiya" to listOf("wasp", "bee", "sting"),
        "jal" to listOf("burn", "scald"),
        "jala" to listOf("burn", "scald"),
        "जलन" to listOf("burn", "scald"),
        "khoon" to listOf("bleeding", "hemorrhage"),
        "nakseer" to listOf("nosebleed", "bleeding", "nose"),
        "खून" to listOf("bleeding", "hemorrhage"),
        "haddi" to listOf("fracture", "broken", "bone"),
        "हड्डी" to listOf("fracture", "bone"),
        "moch" to listOf("sprain", "strain", "joint"),
        "sujan" to listOf("swelling", "sprain"),
        "pair" to listOf("foot", "ankle", "sprain"),
        "haath" to listOf("hand", "arm"),
        "behosh" to listOf("unconscious", "fainting"),
        "chakkar" to listOf("dizzy", "fainting", "shock"),
        "बेहोश" to listOf("unconscious", "fainting"),
        "daure" to listOf("seizure", "convulsion"),
        "jhatke" to listOf("seizure", "convulsion"),
        "दौरे" to listOf("seizure", "convulsion"),
        "seene" to listOf("chest", "pain", "cardiac"),
        "chhati" to listOf("chest", "pain", "cardiac"),
        "सीने" to listOf("chest", "pain", "cardiac"),
        "sans" to listOf("breathing", "choking", "airway"),
        "dama" to listOf("asthma", "breathing"),
        "khansi" to listOf("cough"),
        "khasi" to listOf("cough"),
        "खांसी" to listOf("cough"),
        "sardi" to listOf("cold"),
        "zukam" to listOf("cold"),
        "jukham" to listOf("cold"),
        "जुकाम" to listOf("cold"),
        "सर्दी" to listOf("cold"),
        "gala" to listOf("throat", "cough"),
        "kharab" to listOf("sore", "throat", "cough"),
        "fanda" to listOf("choking"),
        "dard" to listOf("pain", "ache"),
        "sirdard" to listOf("headache"),
        "सिरदर्द" to listOf("headache"),
        "सांस" to listOf("breathing", "airway"),
        "zahar" to listOf("poisoning", "poison"),
        "zeher" to listOf("poisoning", "poison"),
        "keetnashak" to listOf("pesticide", "poisoning"),
        "जहर" to listOf("poisoning", "poison"),
        "chot" to listOf("wound", "injury"),
        "ghav" to listOf("wound", "cut"),
        "चोट" to listOf("wound", "injury"),
        "dast" to listOf("diarrhea", "dehydration"),
        "ulti" to listOf("vomiting", "dehydration"),
        "pet" to listOf("abdominal", "stomach", "pain"),
        "दस्त" to listOf("diarrhea", "dehydration"),
        "bukhar" to listOf("fever"),
        "बुखार" to listOf("fever"),
        "loo" to listOf("heatstroke", "heat"),
        "kutta" to listOf("dog", "bite", "rabies"),
        "कुत्ता" to listOf("dog", "bite", "rabies"),
        "aankh" to listOf("eye", "injury"),
        "kaan" to listOf("ear", "pain"),
        "bijli" to listOf("electric", "shock"),
        "doob" to listOf("drowning")
    )

    @Volatile
    private var dbFile: File? = null

    private fun ensureDb(context: Context): File? {
        dbFile?.takeIf { it.exists() && it.length() > 0 }?.let { return it }
        return runCatching {
            val out = File(context.filesDir, "first_aid_mobile.db")
            if (!out.exists() || out.length() < 1024) {
                context.assets.open("first_aid_mobile.db").use { input ->
                    FileOutputStream(out).use { output -> input.copyTo(output, bufferSize = 32 * 1024) }
                }
            }
            dbFile = out
            out
        }.getOrNull()
    }

    private fun stripNegatedPhrases(query: String): String {
        val noEn = Regex("""\b(?:no|not|without|denies|absent)\s+(?:[\w/-]+\s+){0,2}[\w/-]+""", RegexOption.IGNORE_CASE).replace(query, " ")
        return Regex("""[\u0900-\u097F]+\s+(?:नहीं|नही)""").replace(noEn, " ")
    }

    fun extractClinicalTerms(query: String): List<String> {
        val raw = Regex("""[\w\u0900-\u097F]+""").findAll(stripNegatedPhrases(query).lowercase()).map { it.value }.toList()
        val out = linkedSetOf<String>()
        for (w in raw) {
            val mapped = HINGLISH_MAP[w]
            if (mapped != null) {
                out.addAll(mapped)
            } else if (w !in STOPWORDS && w.length > 2 && w.all { it.code < 128 }) {
                out.add(w)
            }
        }
        return out.toList()
    }

    fun extractPrimaryConcepts(query: String): List<String> {
        val raw = Regex("""[\w\u0900-\u097F]+""").findAll(stripNegatedPhrases(query).lowercase()).map { it.value }.toList()
        val out = linkedSetOf<String>()
        for (w in raw) {
            val mapped = HINGLISH_MAP[w]
            if (mapped != null) {
                out.add(mapped.first())
            } else if (w !in STOPWORDS && w.length > 2 && w.all { it.code < 128 }) {
                out.add(w)
            }
        }
        return out.toList()
    }

    private fun cleanKbText(raw: String): String {
        val s = raw.trim()
        if (s.startsWith("[") && s.endsWith("]")) {
            val m = Regex("""['"]([^'"]+)['"]""").find(s)
            if (m != null) return m.groupValues[1].trim()
        }
        return s
    }

    private fun actionPriority(entry: FirstAidKbEntry, primaryTerms: List<String>): Int {
        val q = entry.question.lowercase()
        val text = "$q ${entry.answer.lowercase()}"
        var score = 0
        for (pt in primaryTerms) {
            if (text.contains(pt)) score += 12
            if (q.contains(pt)) score += 6
            if (q.contains("treat $pt") || q.contains("first aid for $pt")) score += 10
        }
        if (q.contains("unable to cough") || q.contains("cannot cough")) score -= 12
        val actionTerms = listOf(
            "first aid", "treat", "treating", "treatment", "how to ", "what should",
            "what do you do", "care", "apply", "compress", "remove", "wash", "clean",
            "elevate", "pressure", "emergency", "108", "911", "ambulance", "prevent",
            "antihistamine", "anaphylaxis", "step", "manage"
        )
        val descriptiveTerms = listOf(
            "difference between", "main symptoms", "definition", "what is a ", "what are the symptoms"
        )
        for (tok in actionTerms) {
            if (text.contains(tok)) score += 2
            if (q.contains(tok)) score += 2
        }
        for (tok in descriptiveTerms) {
            if (q.contains(tok)) score -= 4
        }
        return score
    }

    fun search(context: Context, query: String, limit: Int = 3): List<FirstAidKbEntry> {
        val terms = extractClinicalTerms(query)
        if (terms.isEmpty()) return emptyList()
        val primaries = extractPrimaryConcepts(query)
        val specific = primaries.filterNot { it in setOf("foot", "hand", "head", "back", "eye", "ear") }
        val andCandidates = if (specific.size >= 2) specific else primaries
        val file = ensureDb(context) ?: return emptyList()
        val fetchLimit = maxOf(limit * 6, 20)

        return runCatching {
            SQLiteDatabase.openDatabase(file.absolutePath, null, SQLiteDatabase.OPEN_READONLY).use { db ->
                val results = mutableListOf<FirstAidKbEntry>()
                if (andCandidates.size >= 2) {
                    val andMatch = andCandidates.take(3).joinToString(" ")
                    db.rawQuery(
                        "SELECT question, answer, source FROM first_aid_fts WHERE first_aid_fts MATCH ? LIMIT ?",
                        arrayOf(andMatch, fetchLimit.toString())
                    ).use { c ->
                        while (c.moveToNext()) {
                            results.add(FirstAidKbEntry(cleanKbText(c.getString(0)), cleanKbText(c.getString(1)), c.getString(2)))
                        }
                    }
                }
                if (results.size < limit) {
                    val seenQ = results.map { it.question }.toMutableSet()
                    val orMatch = terms.take(10).joinToString(" OR ")
                    db.rawQuery(
                        "SELECT question, answer, source FROM first_aid_fts WHERE first_aid_fts MATCH ? LIMIT ?",
                        arrayOf(orMatch, fetchLimit.toString())
                    ).use { c ->
                        while (c.moveToNext()) {
                            val entry = FirstAidKbEntry(cleanKbText(c.getString(0)), cleanKbText(c.getString(1)), c.getString(2))
                            if (seenQ.add(entry.question)) results.add(entry)
                        }
                    }
                }
                val rankKeys = if (specific.isNotEmpty()) specific else primaries
                results
                    .filter { entry ->
                        val txt = "${entry.question} ${entry.answer}".lowercase()
                        rankKeys.any { txt.contains(it) }
                    }
                    .sortedWith(compareByDescending<FirstAidKbEntry> { actionPriority(it, rankKeys) }.thenBy { it.question.length })
                    .take(limit)
            }
        }.getOrDefault(emptyList())
    }
}
