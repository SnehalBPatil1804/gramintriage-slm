package com.gramintriage.app

import android.Manifest
import android.app.Activity
import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.location.Geocoder
import android.location.Location
import android.location.LocationManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.speech.RecognizerIntent
import android.speech.tts.TextToSpeech
import androidx.core.content.ContextCompat
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            val healthcareScheme = lightColorScheme(
                primary = Color(0xFF0F766E),
                onPrimary = Color.White,
                primaryContainer = Color(0xFFCCFBF1),
                onPrimaryContainer = Color(0xFF134E4A),
                secondary = Color(0xFF0284C7),
                secondaryContainer = Color(0xFFE0F2FE),
                background = Color(0xFFF3F7F6),
                surface = Color.White,
                surfaceVariant = Color(0xFFE6F0EE)
            )
            MaterialTheme(colorScheme = healthcareScheme) {
                Surface(modifier = Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
                    GraminTriageScreen()
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun GraminTriageScreen() {
    val context = LocalContext.current
    val focusManager = LocalFocusManager.current
    val scope = rememberCoroutineScope()
    val db = remember { ClinicDatabaseHelper(context) }

    var selectedTab by remember { mutableIntStateOf(0) }
    var isHindi by remember { mutableStateOf(false) }
    var enableGuardrail by remember { mutableStateOf(true) }
    var showModelSheet by remember { mutableStateOf(false) }
    var showQrDialog by remember { mutableStateOf(false) }
    var serverUrl by remember { mutableStateOf("http://10.0.2.2:8000") }

    var modelStatus by remember {
        mutableStateOf(
            if (LlamaBridge.isLlamaCppReady()) "Native llama.cpp + GBNF Ready"
            else "Offline Protocol Engine + Guardrail"
        )
    }

    // TTS Engine (Offline Android Speech)
    var ttsReady by remember { mutableStateOf(false) }
    val tts = remember {
        var instance: TextToSpeech? = null
        instance = TextToSpeech(context) { status ->
            ttsReady = (status == TextToSpeech.SUCCESS)
        }
        instance
    }
    DisposableEffect(Unit) {
        onDispose { tts.stop(); tts.shutdown() }
    }

    // Patient & Live GPS Location State
    var patientId by remember { mutableStateOf("VILL-1042") }
    var patientName by remember { mutableStateOf("Rameshwar Patil") }
    var villageName by remember { mutableStateOf("Kelzar Village (Default)") }
    var patientLat by remember { mutableDoubleStateOf(20.8220) }
    var patientLon by remember { mutableDoubleStateOf(78.7350) }
    var gpsStatus by remember { mutableStateOf("Tap GPS to detect your live location") }
    var smsPhoneOverride by remember { mutableStateOf("") }
    var liveFacilities by remember { mutableStateOf<List<RuralFacility>>(emptyList()) }
    var isLoadingHospitals by remember { mutableStateOf(false) }

    fun loadNearbyHospitals(lat: Double, lon: Double, triageLevel: TriageLevel = TriageLevel.ROUTINE) {
        isLoadingHospitals = true
        scope.launch(Dispatchers.IO) {
            val found = ClinicSyncClient.fetchRealNearbyHospitals(lat, lon, triageLevel)
            withContext(Dispatchers.Main) {
                liveFacilities = found
                isLoadingHospitals = false
            }
        }
    }

    fun fetchPhoneGpsLocation() {
        val hasFine = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
        val hasCoarse = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
        if (!hasFine && !hasCoarse) return

        val lm = context.getSystemService(Context.LOCATION_SERVICE) as? LocationManager ?: return
        val providers = listOf(LocationManager.GPS_PROVIDER, LocationManager.NETWORK_PROVIDER, LocationManager.PASSIVE_PROVIDER)
        var best: Location? = null
        for (p in providers) {
            val loc = runCatching { lm.getLastKnownLocation(p) }.getOrNull() ?: continue
            if (best == null || loc.accuracy < best.accuracy) best = loc
        }
        if (best != null) {
            patientLat = best.latitude
            patientLon = best.longitude
            gpsStatus = "Live GPS: ${String.format("%.4f", patientLat)}, ${String.format("%.4f", patientLon)}"
            loadNearbyHospitals(best.latitude, best.longitude)
            scope.launch(Dispatchers.IO) {
                val place = runCatching {
                    @Suppress("DEPRECATION")
                    Geocoder(context, Locale.getDefault()).getFromLocation(best.latitude, best.longitude, 1)?.firstOrNull()
                }.getOrNull()
                val label = listOfNotNull(place?.subLocality, place?.locality, place?.subAdminArea).distinct().joinToString(", ")
                if (label.isNotBlank()) {
                    withContext(Dispatchers.Main) { villageName = label }
                }
            }
        } else {
            gpsStatus = "Turn on Phone Location / GPS & retry"
        }
    }

    val locationPermLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { perms ->
        if (perms[Manifest.permission.ACCESS_FINE_LOCATION] == true || perms[Manifest.permission.ACCESS_COARSE_LOCATION] == true) {
            fetchPhoneGpsLocation()
        } else {
            gpsStatus = "Location permission denied — using manual/default GPS"
        }
    }

    fun requestLiveGps() {
        val hasFine = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
        val hasCoarse = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
        if (hasFine || hasCoarse) {
            fetchPhoneGpsLocation()
        } else {
            locationPermLauncher.launch(arrayOf(Manifest.permission.ACCESS_FINE_LOCATION, Manifest.permission.ACCESS_COARSE_LOCATION))
        }
    }

    var ageStr by remember { mutableStateOf("32") }
    var sex by remember { mutableStateOf("Female") }
    var pregnant by remember { mutableStateOf(false) }
    var durationStr by remember { mutableStateOf("1") }
    var tempStr by remember { mutableStateOf("37.0") }
    var spo2Str by remember { mutableStateOf("98") }
    var hrStr by remember { mutableStateOf("84") }
    var rrStr by remember { mutableStateOf("18") }
    var sbpStr by remember { mutableStateOf("118") }
    var symptoms by remember { mutableStateOf("") }

    var isRunning by remember { mutableStateOf(false) }
    var lastRequest by remember { mutableStateOf<TriageRequest?>(null) }
    var result by remember { mutableStateOf<TriageResult?>(null) }
    var firstAidQuestion by remember { mutableStateOf("") }
    var useFirstAidRagSlm by remember { mutableStateOf(true) }
    var isFirstAidRunning by remember { mutableStateOf(false) }
    var firstAidAnswer by remember { mutableStateOf<FirstAidQaResult?>(null) }
    var appointments by remember { mutableStateOf(db.listAppointments()) }
    var followUps by remember { mutableStateOf(db.listFollowUps()) }
    var govLogs by remember { mutableStateOf(db.listGovAshaLogs()) }
    var latestFollowUp by remember { mutableStateOf<FollowUpRecord?>(null) }
    var ashaWorkerId by remember { mutableStateOf("ASHA-MH-WRD-104") }
    var abhaId by remember { mutableStateOf("") }
    var activeDispatch by remember { mutableStateOf<AmbulanceDispatchRecord?>(null) }

    val notifPermLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { _ -> }

    // Voice Symptom Dictation Launcher
    val voiceLauncher = rememberLauncherForActivityResult(ActivityResultContracts.StartActivityForResult()) { actRes ->
        if (actRes.resultCode == Activity.RESULT_OK) {
            val spoken = actRes.data?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)?.firstOrNull()
            if (!spoken.isNullOrBlank()) {
                symptoms = if (symptoms.isBlank()) spoken else "$symptoms, $spoken"
            }
        }
    }

    val faVoiceLauncher = rememberLauncherForActivityResult(ActivityResultContracts.StartActivityForResult()) { actRes ->
        if (actRes.resultCode == Activity.RESULT_OK) {
            val spoken = actRes.data?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)?.firstOrNull()
            if (!spoken.isNullOrBlank()) {
                firstAidQuestion = spoken
            }
        }
    }

    // GGUF File Picker
    val filePicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            scope.launch {
                modelStatus = "Importing & verifying GGUF header..."
                val copied = withContext(Dispatchers.IO) { LlamaBridge.copyModelFromUri(context, uri) }
                if (copied != null) {
                    val ok = withContext(Dispatchers.IO) { LlamaBridge.loadModel(copied.absolutePath) }
                    modelStatus = if (ok) "Loaded: ${copied.name} (${copied.length() / (1024 * 1024)} MB)"
                    else "GGUF verified — rebuild with setup_llama_cpp.ps1 for neural inference"
                } else modelStatus = "Invalid GGUF file"
            }
        }
    }

    // Auto-load previously imported or pushed Q4_K_M GGUF SLM on app startup
    LaunchedEffect(Unit) {
        if (!LlamaBridge.isModelLoaded() && LlamaBridge.isLlamaCppReady()) {
            val saved = File(context.filesDir, "models/selected_triage_model.gguf")
            val candidate = if (LlamaBridge.verifyGgufHeader(saved)) saved else null
            if (candidate != null) {
                modelStatus = "Loading ${candidate.name}..."
                val ok = withContext(Dispatchers.IO) { LlamaBridge.loadModel(candidate.absolutePath) }
                modelStatus = if (ok) {
                    "SLM Ready: Qwen2.5-1.5B Q4_K_M (${candidate.length() / (1024 * 1024)} MB)"
                } else {
                    "Native llama.cpp + GBNF Ready"
                }
            }
        }
    }

    // Auto-poll live ambulance position when tracking an online dispatch
    LaunchedEffect(activeDispatch?.dispatchId, activeDispatch?.status) {
        val d = activeDispatch ?: return@LaunchedEffect
        if (!d.status.startsWith("OFFLINE") && d.status != "ON_SCENE") {
            delay(2500)
            val updated = withContext(Dispatchers.IO) { ClinicSyncClient.poll108(serverUrl, d.dispatchId) }
            if (updated != null) activeDispatch = updated
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = Color(0xFF0F766E),
                    titleContentColor = Color.White,
                    actionIconContentColor = Color.White
                ),
                title = {
                    Column {
                        Text(if (isHindi) "🏥 ग्रामीण ट्रायज SLM" else "🏥 GraminTriage-SLM", fontWeight = FontWeight.Bold)
                        Text(modelStatus, style = MaterialTheme.typography.labelSmall, color = Color.White.copy(alpha = 0.85f))
                    }
                },
                actions = {
                    TextButton(onClick = { isHindi = !isHindi }) {
                        Text(if (isHindi) "EN" else "हिंदी", fontWeight = FontWeight.Bold, color = Color.White)
                    }
                    IconButton(onClick = { showModelSheet = true }) {
                        Icon(Icons.Default.Memory, contentDescription = "Model & Server", tint = Color.White)
                    }
                }
            )
        },
        bottomBar = {
            val navColors = NavigationBarItemDefaults.colors(
                indicatorColor = Color(0xFFCCFBF1),
                selectedIconColor = Color(0xFF0F766E),
                selectedTextColor = Color(0xFF0F766E)
            )
            NavigationBar(containerColor = Color.White, tonalElevation = 6.dp) {
                NavigationBarItem(
                    selected = selectedTab == 0,
                    onClick = { selectedTab = 0 },
                    colors = navColors,
                    icon = { Icon(Icons.Default.MedicalServices, contentDescription = null) },
                    label = { Text(if (isHindi) "ट्रायज" else "Triage") }
                )
                NavigationBarItem(
                    selected = selectedTab == 1,
                    onClick = { selectedTab = 1; appointments = db.listAppointments() },
                    colors = navColors,
                    icon = { Icon(Icons.Default.LocalHospital, contentDescription = null) },
                    label = { Text(if (isHindi) "अस्पताल" else "Booking") }
                )
                NavigationBarItem(
                    selected = selectedTab == 2,
                    onClick = { selectedTab = 2 },
                    colors = navColors,
                    icon = { Icon(Icons.Default.DirectionsCar, contentDescription = null) },
                    label = { Text("108") }
                )
            }
        }
    ) { padding ->
        when (selectedTab) {
            0 -> Column(
                modifier = Modifier.padding(padding).verticalScroll(rememberScrollState()).padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    SuggestionChip(
                        onClick = {
                            ageStr = "30"; sex = "Female"; pregnant = false; durationStr = "1"
                            tempStr = "37.0"; spo2Str = "98"; hrStr = "80"; rrStr = "18"; sbpStr = "118"
                            symptoms = ""; result = null
                        },
                        label = { Text(if (isHindi) "🔄 नया मरीज / सामान्य" else "🔄 Reset / Normal", fontWeight = FontWeight.SemiBold, style = MaterialTheme.typography.labelMedium) }
                    )
                    RURAL_PRESETS.forEach { preset ->
                        SuggestionChip(
                            onClick = {
                                ageStr = preset.ageYears; sex = preset.sex; pregnant = preset.pregnant
                                durationStr = preset.durationDays; tempStr = preset.tempC; spo2Str = preset.spo2
                                hrStr = preset.hr; rrStr = preset.rr; sbpStr = preset.sbp; symptoms = preset.symptoms
                                result = null
                            },
                            label = { Text(if (isHindi) preset.nameHi else preset.nameEn, style = MaterialTheme.typography.labelMedium) }
                        )
                    }
                }

                ElevatedCard(
                    colors = CardDefaults.elevatedCardColors(containerColor = Color.White),
                    elevation = CardDefaults.elevatedCardElevation(defaultElevation = 2.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.SpaceBetween, modifier = Modifier.fillMaxWidth()) {
                            Text(
                                if (isHindi) "👤 मरीज का विवरण एवं GPS" else "👤 Patient & Live GPS",
                                style = MaterialTheme.typography.titleSmall,
                                fontWeight = FontWeight.Bold,
                                color = Color(0xFF0F766E)
                            )
                            TextButton(onClick = { requestLiveGps() }, contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp)) {
                                Text(if (isHindi) "📍 लाइव GPS लें" else "📍 Get Live GPS", style = MaterialTheme.typography.labelSmall)
                            }
                        }
                        Text("$villageName • $gpsStatus", style = MaterialTheme.typography.labelSmall, color = Color(0xFF475569))
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                            OutlinedTextField(value = patientId, onValueChange = { patientId = it }, label = { Text("ID") }, modifier = Modifier.weight(1f), singleLine = true)
                            OutlinedTextField(value = patientName, onValueChange = { patientName = it }, label = { Text(if (isHindi) "नाम" else "Name") }, modifier = Modifier.weight(1.4f), singleLine = true)
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                            OutlinedTextField(value = ashaWorkerId, onValueChange = { ashaWorkerId = it }, label = { Text("ASHA ID (NHM)") }, modifier = Modifier.weight(1f), singleLine = true)
                            OutlinedTextField(value = abhaId, onValueChange = { abhaId = it }, label = { Text(if (isHindi) "ABHA ID (वैकल्पिक)" else "ABHA ID (Opt)") }, modifier = Modifier.weight(1f), singleLine = true)
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                            OutlinedTextField(value = ageStr, onValueChange = { ageStr = it }, label = { Text(if (isHindi) "उम्र" else "Age") }, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal), modifier = Modifier.weight(1f), singleLine = true)
                            OutlinedTextField(value = durationStr, onValueChange = { durationStr = it }, label = { Text(if (isHindi) "दिन" else "Days") }, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal), modifier = Modifier.weight(1f), singleLine = true)
                            FilterChip(
                                selected = sex == "Female",
                                onClick = { sex = if (sex == "Female") "Male" else "Female" },
                                label = { Text(if (sex == "Female") (if (isHindi) "महिला" else "Female") else (if (isHindi) "पुरुष" else "Male")) },
                                modifier = Modifier.align(Alignment.CenterVertically)
                            )
                        }
                        if (sex == "Female") {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Checkbox(checked = pregnant, onCheckedChange = { pregnant = it })
                                Text(if (isHindi) "गर्भवती महिला (Pregnant)" else "Pregnant Patient", style = MaterialTheme.typography.bodySmall)
                            }
                        }
                    }
                }

                ElevatedCard(
                    colors = CardDefaults.elevatedCardColors(containerColor = Color.White),
                    elevation = CardDefaults.elevatedCardElevation(defaultElevation = 2.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.SpaceBetween, modifier = Modifier.fillMaxWidth()) {
                            Text(
                                if (isHindi) "🩺 वाइटल संकेत (Clinical Vitals)" else "🩺 Clinical Vitals",
                                style = MaterialTheme.typography.titleSmall,
                                fontWeight = FontWeight.Bold,
                                color = Color(0xFF0F766E)
                            )
                            TextButton(
                                onClick = {
                                    tempStr = "37.0"; spo2Str = "98"; hrStr = "80"; rrStr = "18"; sbpStr = "118"
                                },
                                contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp)
                            ) {
                                Text(if (isHindi) "सामान्य करें" else "Reset Vitals", style = MaterialTheme.typography.labelSmall)
                            }
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                            OutlinedTextField(value = tempStr, onValueChange = { tempStr = it }, label = { Text("Temp °C") }, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal), modifier = Modifier.weight(1f), singleLine = true)
                            OutlinedTextField(value = spo2Str, onValueChange = { spo2Str = it }, label = { Text("SpO2 %") }, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number), modifier = Modifier.weight(1f), singleLine = true)
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                            OutlinedTextField(value = hrStr, onValueChange = { hrStr = it }, label = { Text("HR bpm") }, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number), modifier = Modifier.weight(1f), singleLine = true)
                            OutlinedTextField(value = rrStr, onValueChange = { rrStr = it }, label = { Text("RR /min") }, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number), modifier = Modifier.weight(1f), singleLine = true)
                            OutlinedTextField(value = sbpStr, onValueChange = { sbpStr = it }, label = { Text("SBP") }, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number), modifier = Modifier.weight(1f), singleLine = true)
                        }
                    }
                }

                ElevatedCard(
                    colors = CardDefaults.elevatedCardColors(containerColor = Color.White),
                    elevation = CardDefaults.elevatedCardElevation(defaultElevation = 2.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text(
                            if (isHindi) "📝 लक्षण एवं जांच" else "📝 Symptoms & Assessment",
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.Bold,
                            color = Color(0xFF0F766E)
                        )
                        OutlinedTextField(
                            value = symptoms,
                            onValueChange = { symptoms = it },
                            label = { Text(if (isHindi) "लक्षण (बोलकर या लिखकर दर्ज करें)" else "Symptoms (Type or Tap Mic)") },
                            trailingIcon = {
                                IconButton(onClick = {
                                    val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                                        putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                                        putExtra(RecognizerIntent.EXTRA_LANGUAGE, if (isHindi) "hi-IN" else "en-IN")
                                    }
                                    runCatching { voiceLauncher.launch(intent) }
                                }) { Icon(Icons.Default.Mic, contentDescription = "Voice Input", tint = Color(0xFF0F766E)) }
                            },
                            modifier = Modifier.fillMaxWidth().heightIn(min = 90.dp),
                            maxLines = 4
                        )
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.SpaceBetween, modifier = Modifier.fillMaxWidth()) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Icon(Icons.Default.Shield, contentDescription = null, tint = Color(0xFF0F766E))
                                Spacer(Modifier.width(6.dp))
                                Text(if (isHindi) "सुरक्षा गार्डरेल" else "WHO/NHM Safety Guardrail", style = MaterialTheme.typography.bodyMedium)
                            }
                            Switch(checked = enableGuardrail, onCheckedChange = { enableGuardrail = it })
                        }
                    }
                }

                Button(
                    onClick = {
                        if (symptoms.isBlank()) return@Button
                        isRunning = true
                        val req = TriageRequest(
                            ageYears = ageStr.toDoubleOrNull() ?: 30.0,
                            sex = sex,
                            pregnant = sex == "Female" && pregnant,
                            durationDays = durationStr.toDoubleOrNull() ?: 1.0,
                            vitals = PatientVitals(tempStr.toDoubleOrNull(), spo2Str.toIntOrNull(), hrStr.toIntOrNull(), rrStr.toIntOrNull(), sbpStr.toIntOrNull()),
                            symptoms = symptoms
                        )
                        scope.launch {
                            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                                ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
                            ) {
                                notifPermLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
                            }
                            var scheduledFup: FollowUpRecord? = null
                            val res = withContext(Dispatchers.Default) {
                                val grammar = LlamaBridge.loadGrammarAsset(context)
                                val baseRes = LlamaBridge.assessPatient(req, enableGuardrail, grammar)
                                val isInputCheck = baseRes.engineMode == "Clinical Input Check" || baseRes.engineMode == "Clinical Input Prompt"
                                val finalRes = if (!isInputCheck && enableGuardrail) db.checkLongitudinalEscalation(patientId, req, baseRes) else baseRes
                                if (!isInputCheck) {
                                    db.saveVisit(patientId, patientName, villageName, req, finalRes)
                                    val gLog = db.recordGovAshaLog(
                                        ashaWorkerId, abhaId, patientId, patientName, villageName,
                                        finalRes.triageLevel.name, "SLM_TRIAGE_ENCOUNTER", patientLat, patientLon
                                    )
                                    ClinicSyncClient.syncGovAshaLog(serverUrl, db, gLog)
                                    if (finalRes.triageLevel == TriageLevel.SELF_CARE || finalRes.triageLevel == TriageLevel.ROUTINE) {
                                        val hrs = if (finalRes.triageLevel == TriageLevel.SELF_CARE) 48 else 72
                                        val fup = db.scheduleFollowUp(patientId, patientName, villageName, finalRes.triageLevel.name, hrs, req.symptoms)
                                        FollowUpScheduler.scheduleReminder(
                                            context, fup.followupId, fup.patientId, fup.patientName,
                                            fup.village, fup.triageLevel, hrs, hrs * 3_600_000L
                                        )
                                        scheduledFup = fup
                                    }
                                }
                                finalRes
                            }
                            lastRequest = req
                            result = res
                            latestFollowUp = scheduledFup
                            followUps = db.listFollowUps()
                            govLogs = db.listGovAshaLogs()
                            isRunning = false
                        }
                    },
                    enabled = !isRunning && symptoms.isNotBlank(),
                    modifier = Modifier.fillMaxWidth().height(50.dp)
                ) {
                    if (isRunning) { CircularProgressIndicator(Modifier.size(20.dp), color = Color.White, strokeWidth = 2.dp); Spacer(Modifier.width(8.dp)) }
                    Text(if (isHindi) "ऑफलाइन ट्रायज जांच करें" else "Run Offline Triage", fontWeight = FontWeight.Bold)
                }

                result?.let { res ->
                    TriageResultCard(
                        res = res,
                        isHindi = isHindi,
                        onSpeak = {
                            if (ttsReady) {
                                tts.language = if (isHindi) Locale("hi", "IN") else Locale("en", "IN")
                                val speech = if (isHindi) {
                                    "${res.triageLevel.titleHi}. ${res.actionsHi.joinToString(". ")}"
                                } else {
                                    "Triage level ${res.triageLevel.titleEn}. ${res.actionsEn.joinToString(". ")}"
                                }
                                tts.speak(speech, TextToSpeech.QUEUE_FLUSH, null, "triage_tts")
                            }
                        },
                        onShowQr = { showQrDialog = true },
                        onBookCheckup = { selectedTab = 1 },
                        onOpen108 = { selectedTab = 2 }
                    )
                    latestFollowUp?.let { fup ->
                        val dueFmt = remember(fup.dueAtMs) { SimpleDateFormat("dd MMM, hh:mm a", Locale.getDefault()).format(Date(fup.dueAtMs)) }
                        Card(colors = CardDefaults.cardColors(containerColor = Color(0xFFEFF6FF)), border = BorderStroke(1.dp, Color(0xFF3B82F6))) {
                            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                Text(
                                    if (isHindi) "🔔 आशा होम-केयर विज़िट रिमाइंडर (${fup.dueHours} घंटे)" else "🔔 ASHA Follow-Up Scheduled (${fup.dueHours}h Offline Alarm)",
                                    fontWeight = FontWeight.Bold,
                                    color = Color(0xFF1D4ED8)
                                )
                                Text(
                                    if (isHindi) "${fup.patientName} के लिए $dueFmt को ऑफलाइन नोटिफिकेशन सेट है।" else "Offline phone notification set for ${fup.patientName} ($dueFmt). Check Temp, SpO2 & recovery.",
                                    style = MaterialTheme.typography.bodySmall
                                )
                                OutlinedButton(onClick = {
                                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                                        ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
                                    ) {
                                        notifPermLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
                                    }
                                    FollowUpScheduler.scheduleReminder(
                                        context, "${fup.followupId}-DEMO", fup.patientId, fup.patientName,
                                        fup.village, fup.triageLevel, fup.dueHours, 5_000L
                                    )
                                }) {
                                    Text(if (isHindi) "🔔 अभी टेस्ट अलर्ट (5 सेकंड)" else "🔔 Test Reminder Alert (5 sec)")
                                }
                            }
                        }
                    }
                    val isInputCheck = res.engineMode == "Clinical Input Check" || res.engineMode == "Clinical Input Prompt"
                    val activeReq = lastRequest ?: TriageRequest(30.0, "Female", false, 1.0, PatientVitals(), symptoms)
                    if (!isInputCheck) {
                        FirstAidGuides.buildAutoPlan(activeReq, res).let { plan ->
                            (if (isHindi) plan.vitalAlertsHi else plan.vitalAlertsEn).forEach { alert ->
                                Card(colors = CardDefaults.cardColors(containerColor = Color(0xFFFEF3C7)), border = BorderStroke(1.dp, Color(0xFFF59E0B))) {
                                    Text("⚡ $alert", modifier = Modifier.padding(10.dp), style = MaterialTheme.typography.bodySmall, fontWeight = FontWeight.SemiBold)
                                }
                            }
                            plan.cards.forEach { card ->
                                Card(colors = CardDefaults.cardColors(containerColor = Color(0xFFFFF7ED)), border = BorderStroke(1.dp, Color(0xFFFB923C))) {
                                    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                        Text(if (isHindi) card.titleHi else card.titleEn, fontWeight = FontWeight.Bold, color = Color(0xFF9A3412))
                                        (if (isHindi) card.stepsHi else card.stepsEn).forEach { Text("✓ $it", style = MaterialTheme.typography.bodySmall) }
                                        (if (isHindi) card.doNotHi else card.doNotEn).forEach { Text("⛔ $it", style = MaterialTheme.typography.bodySmall, color = Color(0xFFB91C1C)) }
                                    }
                                }
                            }
                        }
                        val kbEntries = remember(lastRequest, res) {
                            FirstAidKbHelper.search(context, "${activeReq.symptoms} ${res.redFlagsDetected.joinToString(" ")}", limit = 2)
                        }
                        if (kbEntries.isNotEmpty()) {
                            Card(colors = CardDefaults.cardColors(containerColor = Color(0xFFF0FDF4)), border = BorderStroke(1.dp, Color(0xFF22C55E))) {
                                Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                    Text("📖 Offline First-Aid KB (Matched Automatically)", fontWeight = FontWeight.Bold, color = Color(0xFF166534))
                                    kbEntries.forEach { e ->
                                        Text("• ${e.question}", style = MaterialTheme.typography.labelMedium, fontWeight = FontWeight.SemiBold)
                                        Text(e.answer, style = MaterialTheme.typography.bodySmall)
                                    }
                                }
                            }
                        }
                    }
                }

                HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))
                Card(colors = CardDefaults.cardColors(containerColor = Color(0xFFF0FDFA)), border = BorderStroke(1.dp, Color(0xFF5EEAD4))) {
                    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text(
                            if (isHindi) "🩹 फर्स्ट-एड SLM से पूछें (अभी क्या हो रहा है बताएं)" else "🩹 Ask First-Aid SLM (Tell What Is Happening)",
                            fontWeight = FontWeight.Bold,
                            color = Color(0xFF0F766E)
                        )
                        OutlinedTextField(
                            value = firstAidQuestion,
                            onValueChange = { firstAidQuestion = it },
                            label = { Text(if (isHindi) "सवाल या स्थिति लिखें/बोलें..." else "Ask any first-aid question or describe situation...") },
                            trailingIcon = {
                                IconButton(onClick = {
                                    val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                                        putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                                        putExtra(RecognizerIntent.EXTRA_LANGUAGE, if (isHindi) "hi-IN" else "en-IN")
                                    }
                                    runCatching { faVoiceLauncher.launch(intent) }
                                }) { Icon(Icons.Default.Mic, contentDescription = "Voice First-Aid Question") }
                            },
                            modifier = Modifier.fillMaxWidth(),
                            maxLines = 3
                        )
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.SpaceBetween, modifier = Modifier.fillMaxWidth()) {
                            Text(if (isHindi) "RAG SLM विस्तार (धीमा) / त्वरित KB" else "Use On-Device SLM (RAG)", style = MaterialTheme.typography.bodySmall)
                            Switch(checked = useFirstAidRagSlm, onCheckedChange = { useFirstAidRagSlm = it })
                        }
                        Button(
                            onClick = {
                                if (firstAidQuestion.isBlank()) return@Button
                                focusManager.clearFocus()
                                isFirstAidRunning = true
                                scope.launch {
                                    val qa = withContext(Dispatchers.Default) {
                                        LlamaBridge.answerFirstAid(context, firstAidQuestion, lastRequest, result, isHindi, useFirstAidRagSlm)
                                    }
                                    firstAidAnswer = qa
                                    isFirstAidRunning = false
                                }
                            },
                            enabled = !isFirstAidRunning && firstAidQuestion.isNotBlank(),
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            if (isFirstAidRunning) {
                                CircularProgressIndicator(Modifier.size(18.dp), color = Color.White, strokeWidth = 2.dp)
                                Spacer(Modifier.width(8.dp))
                                Text(if (isHindi) "SLM सोच रहा है (~20-35s)..." else "Generating First-Aid (~20-35s)...")
                            } else {
                                Text(if (isHindi) "फर्स्ट-एड मदद पाएं" else "Get First-Aid Help")
                            }
                        }
                        firstAidAnswer?.let { qa ->
                            Card(colors = CardDefaults.cardColors(containerColor = Color(0xFFECFDF5))) {
                                Column(Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.SpaceBetween, modifier = Modifier.fillMaxWidth()) {
                                        Text("${qa.backend} • ${qa.latencyMs} ms", style = MaterialTheme.typography.labelSmall, color = Color(0xFF065F46))
                                        IconButton(onClick = {
                                            if (ttsReady) {
                                                tts.language = if (isHindi) Locale("hi", "IN") else Locale("en", "IN")
                                                tts.speak(qa.answer, TextToSpeech.QUEUE_FLUSH, null, "fa_tts")
                                            }
                                        }) { Icon(Icons.Default.VolumeUp, contentDescription = "Speak First-Aid Answer", tint = Color(0xFF065F46)) }
                                    }
                                    Text(qa.answer, style = MaterialTheme.typography.bodySmall)
                                    qa.references.forEach { r ->
                                        Text("• Ref: ${r.question}", style = MaterialTheme.typography.labelSmall, color = Color.Gray)
                                    }
                                }
                            }
                        }
                    }
                }
            }

            1 -> {
                val lvl = result?.triageLevel ?: TriageLevel.ROUTINE
                val rules = result?.guardrailRules ?: emptyList()
                val offlineRecs = remember(lvl, rules, patientLat, patientLon) { FacilityDirectory.recommend(patientLat, patientLon, lvl, rules) }
                val facilities = if (liveFacilities.isNotEmpty()) liveFacilities else offlineRecs
                val todayStr = remember { SimpleDateFormat("yyyy-MM-dd", Locale.US).format(Date()) }
                var selectedFacIdx by remember { mutableIntStateOf(0) }

                Column(
                    modifier = Modifier.padding(padding).verticalScroll(rememberScrollState()).padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    Text(if (isHindi) "नजदीकी अस्पताल व अपॉइंटमेंट" else "Nearby Hospitals & OPD Booking", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                    Card(colors = CardDefaults.cardColors(containerColor = Color(0xFFE0F2FE)), border = BorderStroke(1.dp, Color(0xFF0284C7))) {
                        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            Text(
                                "📍 $villageName (${String.format("%.4f", patientLat)}, ${String.format("%.4f", patientLon)})",
                                style = MaterialTheme.typography.labelMedium,
                                fontWeight = FontWeight.SemiBold,
                                color = Color(0xFF0369A1)
                            )
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                                OutlinedButton(onClick = { requestLiveGps() }, modifier = Modifier.weight(1f)) {
                                    Text(if (isHindi) "📍 लाइव GPS" else "📍 Live GPS", style = MaterialTheme.typography.labelMedium)
                                }
                                Button(
                                    onClick = { loadNearbyHospitals(patientLat, patientLon, lvl) },
                                    enabled = !isLoadingHospitals,
                                    modifier = Modifier.weight(1.2f)
                                ) {
                                    Text(
                                        if (isLoadingHospitals) "Loading..." else if (isHindi) "🔍 असली अस्पताल" else "🔍 Fetch Real Hospitals",
                                        style = MaterialTheme.typography.labelMedium
                                    )
                                }
                            }
                            OutlinedButton(
                                onClick = {
                                    val mapUri = Uri.parse("geo:$patientLat,$patientLon?q=hospital+near+$patientLat,$patientLon")
                                    val mapIntent = Intent(Intent.ACTION_VIEW, mapUri)
                                    runCatching { context.startActivity(mapIntent) }.onFailure {
                                        runCatching {
                                            context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse("https://www.google.com/maps/search/hospitals/@$patientLat,$patientLon,14z")))
                                        }
                                    }
                                },
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Text(if (isHindi) "🗺️ Google Maps पर देखें" else "🗺️ View All on Google Maps", style = MaterialTheme.typography.labelMedium)
                            }
                        }
                    }

                    Text(
                        if (liveFacilities.isNotEmpty()) {
                            if (isHindi) "✅ आपके GPS के पास असली अस्पताल (चुनकर बुक करें):" else "✅ Real Hospitals Near Your GPS (Tap to Select & Book):"
                        } else {
                            if (isHindi) "ऑफलाइन नमूना डायरेक्टरी (असली अस्पताल लाने के लिए 'Live GPS' दबाएं):" else "Offline Sample Clinic Directory (Tap 'Live GPS' + 'Fetch Real Hospitals' for local clinics):"
                        },
                        style = MaterialTheme.typography.labelSmall,
                        color = if (liveFacilities.isNotEmpty()) Color(0xFF0F766E) else Color(0xFF475569),
                        fontWeight = if (liveFacilities.isNotEmpty()) FontWeight.SemiBold else FontWeight.Normal
                    )
                    facilities.forEachIndexed { idx, fac ->
                        Card(
                            onClick = { selectedFacIdx = idx },
                            border = BorderStroke(if (selectedFacIdx == idx) 2.dp else 1.dp, if (selectedFacIdx == idx) Color(0xFF0F766E) else Color.LightGray)
                        ) {
                            Column(Modifier.padding(12.dp)) {
                                Text(if (isHindi) fac.nameHi else fac.name, fontWeight = FontWeight.Bold)
                                Text("${fac.distanceKm} km • ~${fac.etaMinutes} min • ${fac.dutyDoctor}", style = MaterialTheme.typography.bodySmall)
                                Text("OPD: ${fac.opdHours} • Ph: ${fac.phone} • ${if (fac.capabilityMatch) "✅ Capability Match" else "⚠️ Partial"}", style = MaterialTheme.typography.labelSmall)
                            }
                        }
                    }

                    OutlinedTextField(
                        value = smsPhoneOverride,
                        onValueChange = { smsPhoneOverride = it },
                        label = { Text(if (isHindi) "कस्टम SMS/अस्पताल नंबर (वैकल्पिक)" else "Custom SMS / Real Clinic Number (Optional)") },
                        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Phone),
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth()
                    )

                    val chosen = facilities[selectedFacIdx.coerceIn(facilities.indices)]
                    val targetSmsNumber = smsPhoneOverride.trim().ifBlank { chosen.phone }
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                        Button(
                            onClick = {
                                scope.launch {
                                    val created = withContext(Dispatchers.IO) {
                                        val apt = db.createOfflineAppointment(
                                            patientId, patientName, "", chosen, lvl.name, todayStr,
                                            symptoms.ifBlank { "Moderate checkup / OPD review" }
                                        )
                                        ClinicSyncClient.syncAppointment(serverUrl, db, apt)
                                    }
                                    appointments = db.listAppointments()
                                    if (created.status == "PENDING_SYNC") {
                                        val smsIntent = Intent(Intent.ACTION_SENDTO, Uri.parse("smsto:$targetSmsNumber")).apply {
                                            putExtra("sms_body", created.smsPayload)
                                        }
                                        runCatching { context.startActivity(smsIntent) }
                                    }
                                }
                            },
                            modifier = Modifier.weight(1f)
                        ) { Text(if (isHindi) "अपॉइंटमेंट बुक करें" else "Book & Confirm") }

                        OutlinedButton(
                            onClick = {
                                scope.launch {
                                    withContext(Dispatchers.IO) {
                                        appointments.filter { it.status == "PENDING_SYNC" }.forEach {
                                            ClinicSyncClient.syncAppointment(serverUrl, db, it)
                                        }
                                    }
                                    appointments = db.listAppointments()
                                }
                            },
                            modifier = Modifier.weight(0.8f)
                        ) { Text(if (isHindi) "सिंक करें" else "Sync Pending") }
                    }

                    HorizontalDivider()
                    Text(if (isHindi) "पंजीकृत अपॉइंटमेंट्स:" else "Registered Appointments:", fontWeight = FontWeight.Bold)
                    appointments.forEach { apt ->
                        Card {
                            Column(Modifier.padding(12.dp)) {
                                Text("${apt.bookingId} • ${apt.facilityName}", fontWeight = FontWeight.SemiBold)
                                if (apt.status == "CONFIRMED") {
                                    Text("✅ CONFIRMED • Token: ${apt.tokenNumber} • ${apt.slotTime} • ${apt.doctorName}", color = Color(0xFF15803D), style = MaterialTheme.typography.bodySmall)
                                } else {
                                    Text("⏳ PENDING_SYNC (Saved Offline) • SMS Ready", color = Color(0xFFB45309), style = MaterialTheme.typography.bodySmall)
                                }
                            }
                        }
                    }

                    HorizontalDivider()
                    Text(if (isHindi) "🔔 आशा होम-केयर फॉलो-अप सूची (48-72h):" else "🔔 ASHA Home-Care Visit Reminders (48-72h):", fontWeight = FontWeight.Bold)
                    if (followUps.isEmpty()) {
                        Text(if (isHindi) "अभी कोई लंबित विज़िट नहीं है।" else "Home-care (SELF_CARE 48h / ROUTINE 72h) assessments auto-add offline reminders here.", style = MaterialTheme.typography.bodySmall, color = Color.Gray)
                    } else {
                        followUps.forEach { fup ->
                            val dueFmt = SimpleDateFormat("dd MMM, hh:mm a", Locale.getDefault()).format(Date(fup.dueAtMs))
                            Card(colors = CardDefaults.cardColors(containerColor = if (fup.status == "SCHEDULED") Color(0xFFEFF6FF) else Color(0xFFF1F5F9))) {
                                Row(Modifier.padding(12.dp).fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.SpaceBetween) {
                                    Column(Modifier.weight(1f)) {
                                        Text("${fup.patientName} (${fup.patientId}) • ${fup.dueHours}h", fontWeight = FontWeight.SemiBold)
                                        Text("Due: $dueFmt • ${fup.triageLevel} • ${fup.status}", style = MaterialTheme.typography.bodySmall)
                                    }
                                    if (fup.status == "SCHEDULED") {
                                        TextButton(onClick = {
                                            scope.launch {
                                                withContext(Dispatchers.IO) {
                                                    db.markFollowUpVisited(fup.followupId)
                                                    val g = db.recordGovAshaLog(
                                                        ashaWorkerId, abhaId, fup.patientId, fup.patientName, fup.village,
                                                        fup.triageLevel, "HOME_CARE_FOLLOWUP_VISIT", patientLat, patientLon
                                                    )
                                                    ClinicSyncClient.syncGovAshaLog(serverUrl, db, g)
                                                }
                                                followUps = db.listFollowUps()
                                                govLogs = db.listGovAshaLogs()
                                            }
                                        }) { Text(if (isHindi) "पूर्ण" else "Visited") }
                                    }
                                }
                            }
                        }
                    }

                    HorizontalDivider()
                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.SpaceBetween, modifier = Modifier.fillMaxWidth()) {
                        Text(if (isHindi) "🏛️ सरकारी NHM / ABDM कार्य रिकॉर्ड:" else "🏛️ Gov NHM / ABDM ASHA Log:", fontWeight = FontWeight.Bold)
                        OutlinedButton(onClick = {
                            scope.launch {
                                withContext(Dispatchers.IO) {
                                    govLogs.filter { it.status == "PENDING_GOV_SYNC" }.forEach {
                                        ClinicSyncClient.syncGovAshaLog(serverUrl, db, it)
                                    }
                                }
                                govLogs = db.listGovAshaLogs()
                            }
                        }) { Text(if (isHindi) "सरकारी सिंक" else "Sync Gov") }
                    }
                    if (govLogs.isEmpty()) {
                        Text(if (isHindi) "ट्रायज जांच के बाद आशा कार्य लॉग यहाँ सेव होगा।" else "Completed triage & home-care visits auto-record for NHM / ABDM portal sync.", style = MaterialTheme.typography.bodySmall, color = Color.Gray)
                    } else {
                        govLogs.take(5).forEach { gl ->
                            Card(colors = CardDefaults.cardColors(containerColor = if (gl.status == "SYNCED_NHM") Color(0xFFF0FDF4) else Color(0xFFFFFBEB))) {
                                Column(Modifier.padding(10.dp)) {
                                    Text("${gl.ashaWorkerId} • ${gl.patientName} (${gl.triageLevel})", fontWeight = FontWeight.SemiBold, style = MaterialTheme.typography.bodySmall)
                                    if (gl.status == "SYNCED_NHM") {
                                        Text("✅ SYNCED_NHM • Receipt: ${gl.govReceiptId}", color = Color(0xFF15803D), style = MaterialTheme.typography.labelSmall)
                                    } else {
                                        Text("⏳ ${gl.status} (${gl.logId}) • Offline Queued", color = Color(0xFFB45309), style = MaterialTheme.typography.labelSmall)
                                    }
                                }
                            }
                        }
                    }
                }
            }

            2 -> Column(
                modifier = Modifier.padding(padding).verticalScroll(rememberScrollState()).padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Text(if (isHindi) "108 आपातकालीन एम्बुलेंस ट्रैकर" else "108 Emergency Dispatch & Live Tracker", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)

                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                    Button(
                        onClick = {
                            scope.launch {
                                val d = withContext(Dispatchers.IO) {
                                    ClinicSyncClient.dispatch108(
                                        serverUrl, patientId, patientName, villageName, patientLat, patientLon,
                                        symptoms.ifBlank { "Emergency triage referral" }, result?.guardrailRules ?: emptyList()
                                    )
                                }
                                activeDispatch = d
                            }
                        },
                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFDC2626)),
                        modifier = Modifier.weight(1f)
                    ) { Text(if (isHindi) "🚨 108 डिस्पैच करें" else "🚨 Dispatch 108") }

                    OutlinedButton(
                        onClick = {
                            context.startActivity(Intent(Intent.ACTION_DIAL, Uri.parse("tel:108")))
                        },
                        modifier = Modifier.weight(0.8f)
                    ) { Text("📞 Call 108") }
                }

                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                    OutlinedButton(onClick = { requestLiveGps() }, modifier = Modifier.weight(1f)) {
                        Text(if (isHindi) "📍 लाइव GPS" else "📍 Refresh GPS", style = MaterialTheme.typography.labelMedium)
                    }
                    OutlinedButton(
                        onClick = {
                            val uri = Uri.parse("geo:$patientLat,$patientLon?q=emergency+hospital")
                            runCatching { context.startActivity(Intent(Intent.ACTION_VIEW, uri)) }
                        },
                        modifier = Modifier.weight(1.2f)
                    ) {
                        Text(if (isHindi) "🗺️ इमरजेंसी अस्पताल" else "🗺️ Emergency on Maps", style = MaterialTheme.typography.labelMedium)
                    }
                }

                activeDispatch?.let { d ->
                    Card(border = BorderStroke(1.5.dp, Color(0xFFDC2626))) {
                        Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                            Text("Status: ${d.status} • Unit: ${d.ambulanceUnit}", fontWeight = FontWeight.Bold, color = Color(0xFFDC2626))
                            Text("From: ${d.facilityName} → $villageName")
                            Text("Distance Remaining: ${d.distanceKm} km • ETA: ${d.etaMinutes} min")
                            LinearProgressIndicator(progress = { (d.progressPct / 100.0).toFloat().coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth())

                            // Visual Route Tracker Canvas (Base -> Moving Ambulance -> Village)
                            Canvas(modifier = Modifier.fillMaxWidth().height(90.dp)) {
                                val start = Offset(40f, size.height / 2f)
                                val end = Offset(size.width - 40f, size.height / 2f)
                                drawLine(
                                    color = Color.Gray,
                                    start = start,
                                    end = end,
                                    strokeWidth = 6f,
                                    pathEffect = PathEffect.dashPathEffect(floatArrayOf(12f, 8f))
                                )
                                drawCircle(Color(0xFF2563EB), radius = 14f, center = start)
                                drawCircle(Color(0xFF16A34A), radius = 14f, center = end)
                                val frac = (d.progressPct / 100.0).toFloat().coerceIn(0f, 1f)
                                val ambX = start.x + (end.x - start.x) * frac
                                drawCircle(Color(0xFFDC2626), radius = 18f, center = Offset(ambX, size.height / 2f))
                            }

                            OutlinedButton(
                                onClick = {
                                    val smsIntent = Intent(Intent.ACTION_SENDTO, Uri.parse("smsto:108")).apply {
                                        putExtra("sms_body", d.smsSosPayload)
                                    }
                                    runCatching { context.startActivity(smsIntent) }
                                },
                                modifier = Modifier.fillMaxWidth()
                            ) { Text("Send 2G GPS SOS via SMS") }
                        }
                    }
                } ?: Text("Tap 'Dispatch 108' for live GPS tracking (or offline 2G SMS SOS if no data).", style = MaterialTheme.typography.bodySmall)
            }
        }
    }

    if (showQrDialog && result != null && lastRequest != null) {
        val handoverJson = remember(result, lastRequest) {
            ClinicSyncClient.buildHandoverJson(patientId, patientName, villageName, lastRequest!!, result!!, appointments.firstOrNull()?.bookingId)
        }
        val qrBmp = remember(handoverJson) { ClinicSyncClient.generateQrBitmap(handoverJson) }
        AlertDialog(
            onDismissRequest = { showQrDialog = false },
            title = { Text("PHC Doctor Handover QR") },
            text = {
                Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    qrBmp?.let { Image(bitmap = it.asImageBitmap(), contentDescription = "Doctor Handover QR", modifier = Modifier.size(220.dp)) }
                    Text("Scan at PHC/CHC for instant vitals & triage history", style = MaterialTheme.typography.bodySmall)
                }
            },
            confirmButton = { TextButton(onClick = { showQrDialog = false }) { Text("Close") } }
        )
    }

    if (showModelSheet) {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        am.getMemoryInfo(memInfo)
        AlertDialog(
            onDismissRequest = { showModelSheet = false },
            title = { Text("Offline Model & Clinic Server") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("RAM Free: ${memInfo.availMem / (1024 * 1024)} MB / ${memInfo.totalMem / (1024 * 1024)} MB")
                    Text("llama.cpp JNI: ${if (LlamaBridge.isLlamaCppReady()) "Enabled" else "Stub Mode"}")
                    OutlinedTextField(value = serverUrl, onValueChange = { serverUrl = it }, label = { Text("FastAPI Sync URL") }, singleLine = true)
                    Text("Status: $modelStatus", style = MaterialTheme.typography.bodySmall)
                }
            },
            confirmButton = { Button(onClick = { filePicker.launch(arrayOf("*/*")) }) { Text("Select .gguf") } },
            dismissButton = { TextButton(onClick = { showModelSheet = false }) { Text("Close") } }
        )
    }
}

@Composable
fun TriageResultCard(
    res: TriageResult,
    isHindi: Boolean,
    onSpeak: () -> Unit,
    onShowQr: () -> Unit,
    onBookCheckup: () -> Unit,
    onOpen108: () -> Unit
) {
    val isWellnessCheck = res.engineMode == "Clinical Input Check"
    val isGreetingPrompt = res.engineMode == "Clinical Input Prompt"
    val isInputCheck = isWellnessCheck || isGreetingPrompt
    val accent = if (isInputCheck) Color(0xFF0F766E) else res.triageLevel.accentColor
    Card(border = BorderStroke(2.dp, accent), colors = CardDefaults.cardColors(containerColor = accent.copy(alpha = 0.08f)), modifier = Modifier.fillMaxWidth()) {
        Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.SpaceBetween, modifier = Modifier.fillMaxWidth()) {
                val heading = when {
                    isWellnessCheck -> if (isHindi) "सामान्य स्थिति • कोई लक्षण नहीं" else "HEALTHY / NO SYMPTOMS • सामान्य स्थिति"
                    isGreetingPrompt -> if (isHindi) "लक्षण दर्ज करें" else "ENTER PATIENT SYMPTOMS • लक्षण दर्ज करें"
                    isHindi -> res.triageLevel.titleHi
                    else -> "${res.triageLevel.titleEn} • ${res.triageLevel.titleHi}"
                }
                Text(heading, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold, color = accent, modifier = Modifier.weight(1f))
                IconButton(onClick = onSpeak) { Icon(Icons.Default.VolumeUp, contentDescription = "Speak Guidance", tint = accent) }
                if (!isInputCheck) {
                    IconButton(onClick = onShowQr) { Icon(Icons.Default.QrCode, contentDescription = "Doctor QR", tint = accent) }
                }
            }
            val subWindow = when {
                isWellnessCheck -> if (isHindi) "सामान्य वाइटल्स • अस्पताल विज़िट आवश्यक नहीं" else "Normal vitals & healthy status • No doctor visit required"
                isGreetingPrompt -> if (isHindi) "कोई लक्षण नहीं मिला" else "No clinical symptoms entered yet"
                isHindi -> res.triageLevel.windowHi
                else -> res.triageLevel.windowEn
            }
            Text(subWindow, style = MaterialTheme.typography.bodySmall, fontWeight = FontWeight.SemiBold)
            if (res.guardrailTriggered) {
                AssistChip(onClick = {}, label = { Text("Guardrail Escalated (${res.guardrailRules.joinToString()})") })
            }
            if (res.redFlagsDetected.isNotEmpty()) {
                Text((if (isHindi) "खतरे: " else "Red Flags: ") + res.redFlagsDetected.joinToString(" • "), color = Color(0xFF991B1B), style = MaterialTheme.typography.bodySmall)
            }
            (if (isHindi) res.actionsHi else res.actionsEn).forEach { Text("• $it", style = MaterialTheme.typography.bodySmall) }

            if (!isInputCheck) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                    if (res.triageLevel == TriageLevel.EMERGENCY) {
                        Button(onClick = onOpen108, colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFDC2626)), modifier = Modifier.weight(1f)) {
                            Text(if (isHindi) "🚑 108 ट्रैक करें" else "🚑 108 Dispatch")
                        }
                    } else {
                        Button(onClick = onBookCheckup, modifier = Modifier.weight(1f)) {
                            Text(if (isHindi) "🏥 अपॉइंटमेंट बुक करें" else "🏥 Book Hospital")
                        }
                    }
                }
            }
            Text("Engine: ${res.engineMode} • ${res.latencyMs} ms", style = MaterialTheme.typography.labelSmall, color = Color.Gray)
        }
    }
}
