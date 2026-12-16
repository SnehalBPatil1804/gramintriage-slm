"""Streamlit Bilingual CHW Console, Hospital Booking, 108 Tracker & Benchmark Lab."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.local_runner import LocalTriageEngine, answer_first_aid_question, discover_gguf_models
from src.safety.first_aid import generate_auto_first_aid_plan
from src.safety.guardrails import apply_safety_guardrail
from src.schema import PatientVitals, TriageLevel, TriageRequest, TriageResponse
from src.services.clinic_sync import ClinicSyncClient
from src.services.facilities import fetch_live_nearby_facilities, recommend_facilities
from src.storage.patient_store import LocalClinicStore, build_doctor_handover_payload

st.set_page_config(
    page_title="GraminTriage-SLM | Offline Rural Healthcare Triage",
    page_icon="🏥",
    layout="wide",
)

st.markdown(
    """
    <style>
    .gramin-hero {
        background: linear-gradient(135deg, rgba(15, 118, 110, 0.22) 0%, rgba(2, 132, 199, 0.14) 100%);
        border: 1px solid rgba(20, 184, 166, 0.35);
        border-radius: 14px;
        padding: 16px 22px;
        margin-bottom: 14px;
    }
    .gramin-hero h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.01em;
    }
    .gramin-hero p {
        margin: 4px 0 10px 0;
        opacity: 0.88;
        font-size: 0.92rem;
    }
    .gramin-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .gramin-pill {
        background: rgba(13, 148, 136, 0.18);
        border: 1px solid rgba(20, 184, 166, 0.45);
        border-radius: 999px;
        padding: 3px 11px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    div[data-testid="stMetric"] {
        background: rgba(13, 148, 136, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 12px;
        padding: 12px 14px;
    }
    div[data-testid="stExpander"] {
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.25);
    }
    button[kind="primary"] {
        border-radius: 10px !important;
        font-weight: 600 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

VILLAGE_COORDS = {
    "Kelzar Village (20.8220, 78.7350)": (20.8220, 78.7350),
    "Anji Rural Cluster (20.8090, 78.7040)": (20.8090, 78.7040),
    "Seloo Block (20.8390, 78.7120)": (20.8390, 78.7120),
    "Hinganghat Outskirts (20.7720, 78.7450)": (20.7720, 78.7450),
}

PRESETS = {
    "Custom Intake": None,
    "Cardiac Emergency (EN - Chest Pain)": {
        "age_years": 58.0, "sex": "Male", "pregnant": False, "duration": 0.2,
        "temp": 36.8, "spo2": 93, "hr": 116, "rr": 24, "sbp": 94,
        "symptoms": "Crushing central chest pain radiating to left arm with cold sweating and dizziness",
    },
    "Silent Hypoxia (EN - Boundary Case)": {
        "age_years": 62.0, "sex": "Male", "pregnant": False, "duration": 3.0,
        "temp": 37.4, "spo2": 86, "hr": 108, "rr": 26, "sbp": 118,
        "symptoms": "Mild cough and tiredness for 3 days, says feeling okay",
    },
    "Snakebite Emergency (EN - Farm)": {
        "age_years": 31.0, "sex": "Male", "pregnant": False, "duration": 0.1,
        "temp": 36.6, "spo2": 94, "hr": 118, "rr": 24, "sbp": 88,
        "symptoms": "Bitten by snake on ankle in farm 40 minutes ago, drooping eyelids and swelling",
    },
    "Maternal Hemorrhage (HI - प्रसव के बाद रक्तस्राव)": {
        "age_years": 24.0, "sex": "Female", "pregnant": False, "duration": 0.2,
        "temp": 36.6, "spo2": 92, "hr": 128, "rr": 26, "sbp": 84,
        "symptoms": "प्रसव के 2 घंटे बाद बहुत अधिक खून बह रहा है, मरीज को चक्कर और कमजोरी आ रही है",
    },
    "Moderate Checkup (EN - 3-Day Fever)": {
        "age_years": 34.0, "sex": "Female", "pregnant": False, "duration": 3.0,
        "temp": 38.2, "spo2": 98, "hr": 88, "rr": 18, "sbp": 116,
        "symptoms": "Mild to moderate fever for 3 days with headache and low appetite, drinking well, no danger signs",
    },
    "Routine OPD (HI - कान में दर्द)": {
        "age_years": 5.0, "sex": "Male", "pregnant": False, "duration": 2.0,
        "temp": 37.8, "spo2": 99, "hr": 104, "rr": 24, "sbp": 0,
        "symptoms": "5 साल के बच्चे को जुकाम के बाद 2 दिन से कान में दर्द और हल्का बुखार है, बच्चा खेल और खा रहा है",
    },
    "Self-Care (EN - Common Cold)": {
        "age_years": 28.0, "sex": "Male", "pregnant": False, "duration": 1.5,
        "temp": 37.1, "spo2": 99, "hr": 76, "rr": 16, "sbp": 118,
        "symptoms": "Runny nose, sneezing, mild sore throat for 2 days, no fever or breathing difficulty",
    },
}

store = LocalClinicStore()

with st.sidebar:
    st.title("🏥 GraminTriage-SLM")
    st.caption("Sub-2B On-Device Offline Rural Triage")
    ui_lang = st.radio("UI Language / भाषा", ["English", "हिंदी (Hindi)"], horizontal=True)
    is_hi = ui_lang.startswith("हिंदी")

    st.divider()
    st.subheader("Offline AI Engine")
    gguf_files = discover_gguf_models()
    gguf_choices = ["Protocol Fallback (No GGUF loaded)"] + [str(p) for p in gguf_files]
    selected_model = st.selectbox("GGUF Model Package", gguf_choices)
    custom_gguf = st.text_input("Or paste local .gguf path", "")
    model_path = custom_gguf.strip() or (None if selected_model.startswith("Protocol") else selected_model)
    enable_guardrail = st.toggle("Deterministic Safety Guardrail", value=True)
    use_grammar = st.toggle("GBNF JSON Grammar Constraint", value=True)

    st.divider()
    st.subheader("Clinic, Gov NHM & 108 Sync")
    asha_worker_id = st.text_input("ASHA Worker ID (NHM / ABDM)", "ASHA-MH-WRD-104")
    server_url = st.text_input("FastAPI Sync URL", "http://127.0.0.1:8000")
    sync_client = ClinicSyncClient(store=store, server_url=server_url)
    online_ok = sync_client.is_server_online()
    if online_ok:
        st.success("Clinic Server: ONLINE (Real-time confirmation & 108 GPS)")
    else:
        st.warning("Clinic Server: OFFLINE (Store-and-Forward SQLite + 2G SMS mode)")
        st.caption("Start server: `uvicorn backend.clinic_server:app --port 8000`")

hero_title = (
    "ग्रामीण स्वास्थ्य ट्रायज, अस्पताल बुकिंग एवं 108 ट्रैकर"
    if is_hi
    else "GraminTriage-SLM: Offline Rural Triage & Emergency Console"
)
hero_sub = (
    "सब-2B ऑफलाइन स्मॉल लैंग्वेज मॉडल (SLM) • सुरक्षा गार्डरेल • 5,803-प्रविष्टि प्राथमिक उपचार KB • लाइव 108 डिस्पैच"
    if is_hi
    else "On-Device Sub-2B Qwen2.5-1.5B SLM • WHO/NHM Safety Guardrails • Offline First-Aid RAG • Store-and-Forward 108 & OPD"
)
st.markdown(
    f"""
    <div class="gramin-hero">
        <h1>🏥 {hero_title}</h1>
        <p>{hero_sub}</p>
        <div class="gramin-pills">
            <span class="gramin-pill">🧠 1.5B Q4_K_M SLM (Offline)</span>
            <span class="gramin-pill">🛡️ Deterministic Guardrail + GBNF</span>
            <span class="gramin-pill">🩹 5,803-Entry First-Aid KB</span>
            <span class="gramin-pill">🚑 108 GPS + 2G SMS</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🩺 CHW Triage & First Aid" if not is_hi else "🩺 आशा ट्रायज और प्राथमिक उपचार",
        "🏥 Hospital Appointment & Sync" if not is_hi else "🏥 अस्पताल अपॉइंटमेंट व पुष्टि",
        "🚑 108 Ambulance Tracker" if not is_hi else "🚑 108 एम्बुलेंस लाइव ट्रैकर",
        "📋 Patient Visit History" if not is_hi else "📋 मरीज का पिछला रिकॉर्ड",
        "📊 Quantization Benchmark Lab" if not is_hi else "📊 क्वांटाइजेशन बेंचमार्क",
    ]
)

with tab1:
    preset_name = st.selectbox("Load Rural Clinical Scenario" if not is_hi else "उदाहरण मरीज चुनें", list(PRESETS.keys()))
    p = PRESETS[preset_name]

    col_left, col_right = st.columns([1.05, 1.0], gap="large")
    with col_left:
        st.subheader("Patient Identity & Location" if not is_hi else "मरीज का विवरण और स्थान")
        id_c1, id_c2, id_c3 = st.columns(3)
        patient_id = id_c1.text_input("Patient ID", value="VILL-1042")
        patient_name = id_c2.text_input("Patient Name", value="Rameshwar Patil")
        village_label = id_c3.selectbox("Village GPS", list(VILLAGE_COORDS.keys()))
        v_lat, v_lon = VILLAGE_COORDS[village_label]

        c1, c2, c3 = st.columns(3)
        age_years = c1.number_input("Age (yrs, 0.03=12d)", min_value=0.0, max_value=110.0, value=float(p["age_years"]) if p else 32.0, step=0.5)
        sex = c2.selectbox("Sex", ["Female", "Male"], index=0 if (not p or p["sex"] == "Female") else 1)
        duration = c3.number_input("Duration (days)", min_value=0.1, max_value=180.0, value=float(p["duration"]) if p else 1.0, step=0.5)
        pregnant = st.checkbox("Pregnant / गर्भवती", value=bool(p["pregnant"]) if p else False, disabled=(sex != "Female"))

        v1, v2, v3, v4, v5 = st.columns(5)
        temp_c = v1.number_input("Temp (°C)", min_value=33.0, max_value=43.0, value=float(p["temp"]) if p else 37.0, step=0.1)
        spo2 = v2.number_input("SpO2 (%)", min_value=50, max_value=100, value=int(p["spo2"]) if p else 98, step=1)
        hr = v3.number_input("HR (bpm)", min_value=25, max_value=220, value=int(p["hr"]) if p else 82, step=1)
        rr = v4.number_input("RR (/min)", min_value=8, max_value=90, value=int(p["rr"]) if p else 18, step=1)
        sbp_val = v5.number_input("SBP (0=N/A)", min_value=0, max_value=250, value=int(p["sbp"]) if p else 118, step=2)

        symptoms = st.text_area(
            "Symptoms (English or Hindi / हिंदी)" if not is_hi else "लक्षण (हिंदी या अंग्रेजी में लिखें)",
            value=p["symptoms"] if p else "",
            height=95,
            placeholder="Describe chief complaints, danger signs, or feeding/consciousness status...",
        )
        run_btn = st.button("Run Offline Triage & Save Visit" if not is_hi else "ऑफलाइन ट्रायज जांच करें", type="primary", width="stretch")

    with col_right:
        st.subheader("Triage Decision, First Aid & Handover" if not is_hi else "ट्रायज निर्णय व प्राथमिक उपचार")
        if run_btn:
            if not symptoms.strip():
                st.warning("Please enter patient symptoms.")
            else:
                req = TriageRequest(
                    age_years=age_years,
                    sex=sex,
                    symptoms=symptoms,
                    duration_days=duration,
                    pregnant=pregnant,
                    vitals=PatientVitals(
                        temp_c=temp_c,
                        spo2=spo2,
                        heart_rate=hr,
                        resp_rate=rr,
                        systolic_bp=sbp_val if sbp_val > 0 else None,
                    ),
                    language="hi" if is_hi else "en",
                )
                engine = LocalTriageEngine(gguf_path=model_path, use_grammar=use_grammar)
                resp, meta = engine.predict(req, enable_guardrail=enable_guardrail)
                if enable_guardrail and meta.get("backend") != "clinical_input_check":
                    resp = store.check_longitudinal_escalation(patient_id, req, resp)
                visit_id = None
                gov_rec = None
                followup_rec = None
                if meta.get("backend") != "clinical_input_check":
                    visit_id = store.record_visit(patient_id, patient_name, village_label.split(" (")[0], req, resp)
                    gov_rec = sync_client.record_and_sync_gov_log(
                        asha_worker_id=asha_worker_id,
                        patient_id=patient_id,
                        patient_name=patient_name,
                        village=village_label.split(" (")[0],
                        triage_level=resp.triage_level.value,
                        activity_type="SLM_TRIAGE_ENCOUNTER",
                        visit_id=visit_id,
                        patient_lat=v_lat,
                        patient_lon=v_lon,
                        try_sync=True,
                    )
                    if resp.triage_level in (TriageLevel.SELF_CARE, TriageLevel.ROUTINE):
                        hrs = 48 if resp.triage_level == TriageLevel.SELF_CARE else 72
                        followup_rec = store.schedule_followup(
                            patient_id=patient_id,
                            patient_name=patient_name,
                            village=village_label.split(" (")[0],
                            triage_level=resp.triage_level.value,
                            due_in_hours=hrs,
                            visit_id=visit_id,
                            notes=symptoms[:120],
                        )

                st.session_state["last_triage"] = {
                    "visit_id": visit_id,
                    "gov_log": gov_rec,
                    "followup": followup_rec,
                    "patient_id": patient_id,
                    "patient_name": patient_name,
                    "village": village_label.split(" (")[0],
                    "lat": v_lat,
                    "lon": v_lon,
                    "req": req,
                    "resp": resp,
                    "meta": meta,
                }

        last = st.session_state.get("last_triage")
        if last:
            req: TriageRequest = last["req"]
            resp: TriageResponse = last["resp"]
            meta = last["meta"]
            color = resp.triage_level.color_hex
            is_input_check = meta.get("backend") == "clinical_input_check"
            banner_title = (
                "NO SYMPTOMS / HEALTHY CHECK-IN — सामान्य स्थिति"
                if meta.get("non_clinical_kind") == "wellness"
                else ("ENTER PATIENT SYMPTOMS — कृपया लक्षण दर्ज करें" if is_input_check else f"{resp.triage_level.value} — {resp.triage_level.label_hi}")
            )
            banner_sub = (
                "Normal vitals & healthy status • No clinic visit required"
                if meta.get("non_clinical_kind") == "wellness"
                else ("No patient symptoms detected" if is_input_check else resp.triage_level.urgency_window)
            )
            st.markdown(
                f"""
                <div style="border-left: 8px solid {color}; background-color: {color}15; padding: 14px; border-radius: 8px;">
                    <h2 style="margin:0; color:{color};">{banner_title}</h2>
                    <p style="margin:4px 0 0 0;"><strong>Urgency:</strong> {banner_sub}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Backend", meta["backend"])
            m2.metric("Latency", f"{resp.latency_ms:.1f} ms")
            m3.metric("Guardrail", "ESCALATED" if resp.guardrail_triggered else "Clear")

            if resp.red_flags_detected:
                st.error("**Red Flags:** " + " • ".join(resp.red_flags_detected))
            st.write("**Reasoning:**", resp.clinical_reasoning)

            for act in (resp.recommended_actions_hi if is_hi else resp.recommended_actions_en):
                st.markdown(f"- {act}")

            if not is_input_check:
                # Automatic Case-Driven First-Aid Plan (no manual question needed)
                fa_plan = generate_auto_first_aid_plan(req, resp)
                st.markdown("---")
                st.markdown("**🩹 Automatic Case-Specific First-Aid Plan (Based on Entered Vitals & Symptoms):**")
                for alert in (fa_plan["vital_alerts_hi"] if is_hi else fa_plan["vital_alerts_en"]):
                    st.warning(f"⚡ {alert}")
                for card in fa_plan["cards"]:
                    with st.expander(card.title_hi if is_hi else card.title_en, expanded=(resp.triage_level == TriageLevel.EMERGENCY)):
                        for step in (card.steps_hi if is_hi else card.steps_en):
                            st.markdown(f"✅ {step}")
                        for warn in (card.do_not_hi if is_hi else card.do_not_en):
                            st.markdown(f"⛔ {warn}")
                if fa_plan["kb_guidance"]:
                    with st.expander("📖 Additional Pre-Hospital First-Aid Steps (Matched Automatically from 5,803-Entry KB)", expanded=False):
                        for kb in fa_plan["kb_guidance"]:
                            st.markdown(f"**{kb['question']}** ({kb['source']})")
                            st.write(kb["answer"])

            # Nearest Recommended Facilities Preview
            recs = recommend_facilities(last["lat"], last["lon"], resp.triage_level, resp.guardrail_rules, limit=3)
            st.markdown("**🏥 Best-Matched Nearby Facilities (Offline Directory):**")
            for fac in recs:
                match_badge = "✅ Capability Match" if fac["capability_match"] else "⚠️ Partial Capability"
                st.caption(f"• **{fac['name']}** ({fac['distance_km']} km, ~{fac['eta_minutes']} min, 📞 `{fac['phone']}`) — {match_badge} • `{', '.join(fac['capabilities'])}`")

            if resp.triage_level == TriageLevel.EMERGENCY:
                top_fac = recs[0]
                sos_sms = f"SOS_108|{last['patient_name']}|{last['village']}|GPS={last['lat']:.4f},{last['lon']:.4f}|{resp.triage_level.value}|{req.symptoms[:60]}"
                st.info(
                    f"**Zero-Internet Emergency Backup (2G Voice / SMS):** Call **108** or `{top_fac['phone']}` ({top_fac['name']}), "
                    f"or send 2G SMS: `{sos_sms}` — and show the Doctor QR below upon arrival."
                )

            if last.get("gov_log"):
                gl = last["gov_log"]
                if gl["status"] == "SYNCED_NHM":
                    st.success(f"🏛️ **Gov NHM / ABDM Work Log Synced:** `{gl['gov_receipt_id']}` (ASHA: `{gl['asha_worker_id']}`)")
                else:
                    st.caption(f"🏛️ **Gov ASHA Work Log Queued Offline (`{gl['log_id']}`):** Auto-syncs to NHM / ABDM portal in Tab 4 when online.")

            if last.get("followup"):
                fup = last["followup"]
                st.info(
                    f"🔔 **ASHA Follow-Up Visit Scheduled ({fup['followup_id']}):** Re-visit **{last['patient_name']}** in **{fup['due_in_hours']} hours** (`{fup['due_at'][:10]}`) — view under **Patient Visit History**."
                )

            with st.expander("Doctor Handover Payload (QR / SMS Slip)"):
                handover = build_doctor_handover_payload(
                    last["patient_id"], last["patient_name"], last["village"], req, resp
                )
                st.code(handover, language="json")
        else:
            st.info("Run triage on the left to generate clinical assessment, stabilization checklist, facility routing, and handover card.")

    st.markdown("---")
    with st.expander("🩹 Ask First-Aid AI (Any Stage of Injury / Emergency)", expanded=False):
        active_ctx = st.session_state.get("last_triage")
        if active_ctx:
            st.caption(f"Active patient context: **{active_ctx['patient_name']}** ({active_ctx['resp'].triage_level.value}) — you can ask follow-up help questions like *'Main inko help kaise karu?'* or any specific injury.")
        fa_q = st.text_input(
            "Ask any first-aid question (English, Hindi, or Hinglish)",
            placeholder="e.g., Main inko help kaise karu? / Saanp ne kata hai / First aid for burn?",
        )
        fa_mode = st.radio(
            "First-Aid Mode",
            ["🧠 On-Device SLM + RAG KB (Handles any Hinglish/English)", "⚡ Instant Verified KB Only (~20 ms)"],
            horizontal=True,
        )
        if st.button("Get First-Aid Guidance") and fa_q.strip():
            use_rag = fa_mode.startswith("🧠")
            fa_res = answer_first_aid_question(
                fa_q, gguf_path=model_path, patient_context=active_ctx, use_rag_slm=use_rag, is_hindi=is_hi
            )
            st.success(fa_res["answer"])
            st.caption(f"Backend: `{fa_res['backend']}` • {fa_res['latency_ms']} ms")
            for ref in fa_res.get("references", []):
                st.caption(f"• Reference ({ref['source']}): **{ref['question']}** — {ref['answer']}")

with tab2:
    st.subheader("Nearby Hospital Directory & Offline-First Appointment Booking")
    last = st.session_state.get("last_triage")
    lat_val = last["lat"] if last else 20.8220
    lon_val = last["lon"] if last else 78.7350
    triage_val = last["resp"].triage_level if last else TriageLevel.ROUTINE
    rules_val = last["resp"].guardrail_rules if last else []

    g_c1, g_c2, g_c3 = st.columns([0.3, 0.3, 0.4])
    lat_val = g_c1.number_input("Patient GPS Lat", value=float(lat_val), format="%.4f")
    lon_val = g_c2.number_input("Patient GPS Lon", value=float(lon_val), format="%.4f")
    if g_c3.button("🔍 Fetch Real Hospitals Near GPS (OpenStreetMap)", width="stretch"):
        st.session_state["live_osm_hospitals"] = fetch_live_nearby_facilities(lat_val, lon_val, triage_val, limit=6)

    live_osm = st.session_state.get("live_osm_hospitals") or []
    facilities = live_osm if live_osm else recommend_facilities(lat_val, lon_val, triage_val, rules_val, limit=5)
    if live_osm:
        st.success(f"Showing {len(live_osm)} real hospitals near ({lat_val:.4f}, {lon_val:.4f}) via OpenStreetMap.")
    fac_df = pd.DataFrame(
        [
            {
                "facility_id": f["facility_id"],
                "Name": f["name"],
                "Tier": f["tier"],
                "Distance (km)": f["distance_km"],
                "Travel ETA (min)": f["eta_minutes"],
                "Doctor": f["duty_doctor"],
                "OPD Hours": f["opd_hours"],
                "Match": "Yes" if f["capability_match"] else "Partial",
            }
            for f in facilities
        ]
    )
    st.dataframe(fac_df, width="stretch")

    st.markdown("### Register Appointment (Offline Queue + Auto Confirmation)")
    b1, b2, b3 = st.columns(3)
    b_pid = b1.text_input("Patient ID", value=last["patient_id"] if last else "VILL-1042", key="bk_pid")
    b_name = b2.text_input("Patient Name", value=last["patient_name"] if last else "Rameshwar Patil", key="bk_name")
    b_phone = b3.text_input("Patient/ASHA Phone", value="+91-9876543210")

    b4, b5, b6 = st.columns(3)
    fac_options = {f"{f['name']} ({f['distance_km']} km)": f for f in facilities}
    chosen_label = b4.selectbox("Select Nearby Hospital / PHC", list(fac_options.keys()))
    chosen_fac = fac_options[chosen_label]
    b_date = b5.date_input("Preferred OPD Date", value=dt.date.today() + dt.timedelta(days=1))
    b_level = b6.selectbox("Triage Priority", ["ROUTINE", "URGENT", "SELF_CARE", "EMERGENCY"], index=0 if not last else ["ROUTINE", "URGENT", "SELF_CARE", "EMERGENCY"].index(last["resp"].triage_level.value))

    b_sym = st.text_input(
        "Chief Complaint Summary",
        value=last["req"].symptoms[:120] if last else "Mild fever for 3 days, RDT check and OPD review",
    )

    c_book, c_sync = st.columns(2)
    if c_book.button("Register Appointment", type="primary", width="stretch"):
        apt = sync_client.book_appointment(
            patient_id=b_pid,
            patient_name=b_name,
            phone=b_phone,
            facility_id=chosen_fac["facility_id"],
            facility_name=chosen_fac["name"],
            triage_level=b_level,
            preferred_date=b_date.isoformat(),
            symptoms_summary=b_sym,
            try_sync=True,
        )
        if apt["status"] == "CONFIRMED":
            st.success(f"CONFIRMED! Booking `{apt['booking_id']}` • Token: **{apt['token_number']}** • Doctor: **{apt['doctor_name']}** • Slot: **{apt['slot_time']}**")
        else:
            st.warning(f"Saved OFFLINE (`{apt['booking_id']}` - PENDING_SYNC). 2G SMS Booking String:\n`{apt['sms_payload']}`")

    if c_sync.button("Sync Pending Offline Bookings with Hospital Server", width="stretch"):
        n_synced = sync_client.sync_all_pending()
        if n_synced > 0:
            st.success(f"Synced & confirmed {n_synced} pending offline booking(s)!")
        elif sync_client.is_server_online():
            st.info("No pending offline bookings left to sync.")
        else:
            st.error("Clinic server is offline (`http://127.0.0.1:8000`). Start `uvicorn backend.clinic_server:app --port 8000` to confirm queued bookings.")

    apts = store.list_appointments()
    if apts:
        st.markdown("### Registered Appointments & Confirmations")
        st.dataframe(pd.DataFrame(apts)[["booking_id", "patient_name", "facility_name", "triage_level", "preferred_date", "status", "token_number", "doctor_name", "slot_time"]], width="stretch")

with tab3:
    st.subheader("Emergency 108 Ambulance Dispatch & Live GPS Tracking")
    last = st.session_state.get("last_triage")
    e1, e2, e3 = st.columns(3)
    e_pid = e1.text_input("Patient ID", value=last["patient_id"] if last else "VILL-1042", key="em_pid")
    e_name = e2.text_input("Patient Name", value=last["patient_name"] if last else "Rameshwar Patil", key="em_name")
    e_village_lbl = e3.selectbox("Emergency Pickup Location", list(VILLAGE_COORDS.keys()), key="em_vil")
    e_lat, e_lon = VILLAGE_COORDS[e_village_lbl]
    e_summary = st.text_input(
        "Emergency Summary",
        value=last["req"].symptoms[:100] if last else "Acute chest pain with diaphoresis",
    )

    d_col1, d_col2 = st.columns(2)
    if d_col1.button("🚨 Dispatch 108 Ambulance Now", type="primary", width="stretch"):
        rules = last["resp"].guardrail_rules if last else ["RF_CHEST_PAIN"]
        dispatch, was_online = sync_client.dispatch_108(
            patient_id=e_pid,
            patient_name=e_name,
            village=e_village_lbl.split(" (")[0],
            patient_lat=e_lat,
            patient_lon=e_lon,
            triage_summary=e_summary,
            rule_ids=rules,
        )
        st.session_state["active_dispatch_id"] = dispatch["dispatch_id"]
        if was_online:
            st.success(f"108 Dispatched! Unit **{dispatch['ambulance_unit']}** from **{dispatch['facility_name']}**")
        else:
            st.warning(f"Offline Fallback: 2G SMS SOS Ready (`{dispatch['dispatch_id']}`):\n`{dispatch['sms_sos_payload']}`")

    active_id = st.session_state.get("active_dispatch_id")
    if d_col2.button("🔄 Refresh Live Ambulance Location", disabled=(active_id is None), width="stretch"):
        pass

    if active_id:
        live = sync_client.poll_ambulance(active_id)
        if live:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Dispatch Status", live["status"])
            k2.metric("Ambulance Unit", live["ambulance_unit"])
            k3.metric("Distance Remaining", f"{live['distance_km']} km")
            k4.metric("Live ETA", f"{live['eta_minutes']} min")

            st.progress(min(1.0, float(live.get("progress_pct", 0.0)) / 100.0), text=f"Route Progress: {live.get('progress_pct', 0.0)}%")

            # Interactive GPS Route Plot (Base -> Moving Ambulance -> Village)
            base_lat = live.get("base_lat", live["ambulance_lat"])
            base_lon = live.get("base_lon", live["ambulance_lon"])
            fig_map = go.Figure()
            fig_map.add_trace(go.Scatter(
                x=[base_lon, live["patient_lon"]],
                y=[base_lat, live["patient_lat"]],
                mode="lines",
                line=dict(color="#94A3B8", width=3, dash="dash"),
                name="Route Corridor",
            ))
            fig_map.add_trace(go.Scatter(
                x=[base_lon], y=[base_lat],
                mode="markers+text", text=[f"Base: {live['facility_name'][:20]}"],
                textposition="bottom center", marker=dict(size=12, color="#2563EB"),
                name="108 Hospital Base",
            ))
            fig_map.add_trace(go.Scatter(
                x=[live["patient_lon"]], y=[live["patient_lat"]],
                mode="markers+text", text=[f"Patient: {live['village']}"],
                textposition="top center", marker=dict(size=14, color="#16A34A", symbol="star"),
                name="Pickup Village",
            ))
            fig_map.add_trace(go.Scatter(
                x=[live["ambulance_lon"]], y=[live["ambulance_lat"]],
                mode="markers+text", text=[f"🚑 {live['ambulance_unit']} ({live['eta_minutes']}m)"],
                textposition="top right", marker=dict(size=16, color="#DC2626"),
                name="Live 108 Ambulance",
            ))
            fig_map.update_layout(
                title="Live 108 GPS Route Telemetry",
                xaxis_title="Longitude",
                yaxis_title="Latitude",
                height=380,
            )
            st.plotly_chart(fig_map, width="stretch")
            st.caption(f"Driver Contact: `{live['driver_phone']}` • 2G SMS SOS Backup: `{live['sms_sos_payload']}`")

with tab4:
    st.subheader("Longitudinal Patient Visit History (Local SQLite)")
    lookup_pid = st.text_input("Lookup Patient ID", value="VILL-1042")
    visits = store.get_patient_history(lookup_pid)
    if visits:
        st.dataframe(pd.DataFrame(visits)[["visit_id", "patient_name", "village", "triage_level", "temp_c", "spo2", "guardrail_triggered", "symptoms", "created_at"]], width="stretch")
    else:
        st.info("No saved visits for this Patient ID yet. Run a triage assessment in Tab 1.")

    st.markdown("---")
    st.subheader("🔔 ASHA Home-Care Follow-Up Reminders (48–72 Hour Visit Queue)")
    followups = store.list_followups()
    if followups:
        st.dataframe(
            pd.DataFrame(followups)[["followup_id", "patient_id", "patient_name", "village", "triage_level", "due_in_hours", "due_at", "status", "notes"]],
            width="stretch",
        )
        pending_fups = [f for f in followups if f["status"] == "SCHEDULED"]
        if pending_fups:
            done_pick = st.selectbox("Mark completed follow-up visit:", [f"{f['followup_id']} — {f['patient_name']} ({f['due_in_hours']}h)" for f in pending_fups])
            if st.button("✅ Mark ASHA Follow-Up Visited"):
                store.complete_followup(done_pick.split(" — ")[0])
                st.success("Follow-up visit marked COMPLETED!")
    else:
        st.caption("Home-Care (`SELF_CARE`, 48h) and `ROUTINE` (72h) assessments automatically schedule ASHA follow-up reminders here.")

    st.markdown("---")
    st.subheader("🏛️ Government NHM / ABDM ASHA Work Register (Store-and-Forward Sync)")
    gov_logs = store.list_gov_asha_logs()
    g_c1, g_c2 = st.columns([0.5, 0.5])
    if g_c1.button("🔄 Sync Pending ASHA Logs to Gov NHM Portal", width="stretch"):
        n_gov = sync_client.sync_all_pending_gov_logs()
        if n_gov > 0:
            st.success(f"Synced {n_gov} ASHA encounter record(s) to NHM / ABDM portal!")
            gov_logs = store.list_gov_asha_logs()
        elif sync_client.is_server_online():
            st.info("All ASHA records are already synced with NHM / ABDM.")
        else:
            st.warning("Gov Sync Server offline — records remain queued safely in local SQLite.")

    if gov_logs:
        gov_df = pd.DataFrame(gov_logs)
        if g_c2.download_button(
            "⬇️ Export Monthly ASHA NHM Register (CSV)",
            data=gov_df.to_csv(index=False).encode("utf-8"),
            file_name="asha_nhm_work_register.csv",
            mime="text/csv",
            width="stretch",
        ):
            pass
        st.dataframe(
            gov_df[["log_id", "asha_worker_id", "patient_name", "village", "triage_level", "activity_type", "status", "gov_receipt_id", "created_at"]],
            width="stretch",
        )
    else:
        st.caption("Completed assessments automatically generate verifiable NHM / ABDM ASHA encounter entries here.")

with tab5:
    st.subheader("Quantization Safety-Accuracy Benchmark (FP16 → Q8_0 → Q5_K_M → Q4_K_M → Q4_0 → Q3_K_M)")
    summary_csv = PROJECT_ROOT / "results" / "benchmark_summary.csv"
    c_btn, c_note = st.columns([0.28, 0.72])
    if c_btn.button("Recompute Benchmark Metrics"):
        from src.benchmark.evaluate_triage import run_benchmark

        df_new = run_benchmark(
            PROJECT_ROOT / "data" / "processed" / "eval_benchmark.jsonl",
            PROJECT_ROOT / "results" / "runs",
            PROJECT_ROOT / "results",
        )
        st.success(f"Recomputed benchmark across {len(df_new)} evaluation rows.")

    if summary_csv.exists():
        df = pd.read_csv(summary_csv)
        sources = df["source"].unique().tolist()
        if "simulated_reference" in sources:
            c_note.warning("Displaying **simulated_reference** ablation profiles until Colab `.gguf` predictions are uploaded to `results/runs/`.")
        else:
            c_note.success(f"Displaying verified benchmark runs ({', '.join(sources)}).")

        g1, g2 = st.columns(2)
        with g1:
            fig_rec = px.line(df, x="quantization", y="emergency_recall", color="mode", markers=True, title="Emergency Recall vs Quantization")
            fig_rec.update_yaxes(range=[50, 102])
            st.plotly_chart(fig_rec, width="stretch")
        with g2:
            fig_utr = px.line(df, x="quantization", y="under_triage_rate", color="mode", markers=True, title="Under-Triage Rate (Lower = Safer)")
            st.plotly_chart(fig_utr, width="stretch")
        st.dataframe(df, width="stretch")
