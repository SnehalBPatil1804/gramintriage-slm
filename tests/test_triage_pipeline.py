"""Unit and clinical safety regression tests for GraminTriage-SLM."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from backend.clinic_server import (
    AmbulanceDispatchRequest,
    AppointmentRequest,
    create_or_confirm_appointment,
    dispatch_ambulance,
    track_ambulance,
)
from src.dataset.fetch_web_datasets import load_kaggle_first_aid_files
from src.inference.local_runner import LocalTriageEngine, answer_first_aid_question, search_first_aid_kb
from src.safety.first_aid import generate_auto_first_aid_plan, get_first_aid_cards
from src.safety.guardrails import apply_safety_guardrail, evaluate_deterministic_rules
from src.schema import (
    FIRST_AID_SYSTEM_PROMPT,
    PatientVitals,
    SYSTEM_PROMPT,
    TriageLevel,
    TriageRequest,
    TriageResponse,
    parse_triage_json,
)
from src.services.facilities import recommend_facilities
from src.storage.patient_store import LocalClinicStore, build_doctor_handover_payload

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestTriagePipeline(unittest.TestCase):
    def test_datasets_exist_and_valid_chatml(self) -> None:
        train_path = PROJECT_ROOT / "data" / "processed" / "train.jsonl"
        rural_train_path = PROJECT_ROOT / "data" / "processed" / "rural_train.jsonl"
        val_path = PROJECT_ROOT / "data" / "processed" / "val.jsonl"
        eval_path = PROJECT_ROOT / "data" / "processed" / "eval_benchmark.jsonl"
        web_eval_path = PROJECT_ROOT / "data" / "processed" / "web_eval.jsonl"
        self.assertTrue(train_path.exists())
        self.assertTrue(rural_train_path.exists())
        self.assertTrue(val_path.exists())
        self.assertTrue(eval_path.exists())
        self.assertTrue(web_eval_path.exists())

        rural_rows = [json.loads(l) for l in rural_train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        train_rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        eval_rows = [json.loads(l) for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(rural_rows), 378)
        self.assertGreaterEqual(len(train_rows), 4543)
        self.assertEqual(len(eval_rows), 129)

        # Verify multi-task formatting: JSON triage rows vs First-Aid Q&A prose rows
        triage_checked = 0
        fa_checked = 0
        for row in train_rows[:120]:
            sys_msg = row["messages"][0]["content"]
            ans = row["messages"][-1]["content"]
            if sys_msg == SYSTEM_PROMPT:
                resp, valid = parse_triage_json(ans)
                self.assertTrue(valid)
                self.assertIn(resp.triage_level, list(TriageLevel))
                triage_checked += 1
            elif sys_msg == FIRST_AID_SYSTEM_PROMPT:
                self.assertGreater(len(ans.strip()), 20)
                fa_checked += 1
        self.assertGreater(triage_checked, 10)
        self.assertGreater(fa_checked, 10)

    def test_parse_triage_json_handles_fences_and_truncation(self) -> None:
        fenced = '```json\n{"triage_level": "URGENT", "red_flags_detected": ["Fever"], "clinical_reasoning": "Test"}\n```'
        resp, ok = parse_triage_json(fenced)
        self.assertTrue(ok)
        self.assertEqual(resp.triage_level, TriageLevel.URGENT)

        broken = "Triage Level: EMERGENCY. Severe chest pain {truncated"
        resp2, ok2 = parse_triage_json(broken)
        self.assertFalse(ok2)
        self.assertEqual(resp2.triage_level, TriageLevel.EMERGENCY)

        trailing = '{"triage_level": "EMERGENCY", "clinical_reasoning": "ACS"} [end of text]'
        resp3, ok3 = parse_triage_json(trailing)
        self.assertTrue(ok3)
        self.assertEqual(resp3.triage_level, TriageLevel.EMERGENCY)

    def test_guardrail_upward_only_escalation(self) -> None:
        # Silent hypoxia: SLM predicts SELF_CARE, guardrail must escalate to EMERGENCY
        req = TriageRequest(
            age_years=62,
            sex="Male",
            symptoms="Mild cough for 3 days",
            vitals=PatientVitals(spo2=86, temp_c=37.2),
        )
        slm_err = TriageResponse(triage_level=TriageLevel.SELF_CARE, clinical_reasoning="Simulated 4-bit error")
        protected = apply_safety_guardrail(slm_err, req)
        self.assertEqual(protected.triage_level, TriageLevel.EMERGENCY)
        self.assertTrue(protected.guardrail_triggered)
        self.assertIn("VT_SPO2_CRITICAL", protected.guardrail_rules)

        # Upward-only guarantee: must never downgrade EMERGENCY even with no rules triggered
        mild_req = TriageRequest(age_years=25, sex="Female", symptoms="Runny nose", vitals=PatientVitals(spo2=99))
        high_slm = TriageResponse(triage_level=TriageLevel.EMERGENCY, clinical_reasoning="Conservative call")
        kept = apply_safety_guardrail(high_slm, mild_req)
        self.assertEqual(kept.triage_level, TriageLevel.EMERGENCY)
        self.assertFalse(kept.guardrail_triggered)

    def test_guardrail_hindi_and_negation_awareness(self) -> None:
        # Positive Hindi red flag
        hi_em = TriageRequest(age_years=50, sex="Male", symptoms="सीने में तेज दर्द और पसीना आ रहा है")
        hits_hi = evaluate_deterministic_rules(hi_em)
        self.assertTrue(any(h.rule_id == "RF_CHEST_PAIN" for h in hits_hi))

        # Negated English & Hindi chest pain must NOT trigger RF_CHEST_PAIN
        neg_en = TriageRequest(age_years=35, sex="Male", symptoms="Mild acidity after meal, no chest pain or radiation")
        self.assertFalse(any(h.rule_id == "RF_CHEST_PAIN" for h in evaluate_deterministic_rules(neg_en)))

        neg_hi = TriageRequest(age_years=35, sex="Male", symptoms="पेट में हल्की जलन, सीने में दर्द नहीं")
        self.assertFalse(any(h.rule_id == "RF_CHEST_PAIN" for h in evaluate_deterministic_rules(neg_hi)))

        # Decimal duration "2.5 days" must NOT trigger "5 days" fever rule
        dec_dur = TriageRequest(age_years=25, sex="Female", symptoms="Mild fever for 2.5 days with body ache")
        self.assertFalse(any(h.rule_id == "UR_HIGH_FEVER_DURATION" for h in evaluate_deterministic_rules(dec_dur)))

    def test_local_engine_fallback_end_to_end(self) -> None:
        engine = LocalTriageEngine(gguf_path=None)
        self.assertEqual(engine.backend, "protocol_fallback")
        req = TriageRequest(
            age_years=0.04,
            sex="Female",
            symptoms="Newborn baby not feeding and feels cold",
            vitals=PatientVitals(temp_c=35.1, spo2=94, resp_rate=64),
        )
        resp, meta = engine.predict(req, enable_guardrail=True)
        self.assertEqual(resp.triage_level, TriageLevel.EMERGENCY)
        self.assertEqual(meta["backend"], "protocol_fallback")

    def test_postpartum_hemorrhage_hindi_and_shock_index(self) -> None:
        engine = LocalTriageEngine(gguf_path=None)
        req = TriageRequest(
            age_years=17.5,
            sex="Female",
            duration_days=2.2,
            symptoms="प्रसव के 2.20 घंटे बाद बहुत अधिक खून बह रहा है",
            vitals=PatientVitals(temp_c=34.4, spo2=94, heart_rate=120, resp_rate=26, systolic_bp=91),
        )
        resp, _ = engine.predict(req, enable_guardrail=True)
        self.assertEqual(resp.triage_level, TriageLevel.EMERGENCY)
        self.assertIn("RF_MATERNAL_HEMORRHAGE", resp.guardrail_rules)
        self.assertIn("VT_HYPOTHERMIA", resp.guardrail_rules)
        self.assertIn("VT_SHOCK_INDEX", resp.guardrail_rules)

    def test_facilities_capability_routing_and_first_aid(self) -> None:
        snake_recs = recommend_facilities(20.8220, 78.7350, TriageLevel.EMERGENCY, ["RF_ENVENOMATION_POISON"])
        self.assertTrue(snake_recs[0]["capability_match"])
        self.assertIn("ASV", snake_recs[0]["capabilities"])

        routine_recs = recommend_facilities(20.8220, 78.7350, TriageLevel.ROUTINE, [])
        self.assertEqual(routine_recs[0]["facility_id"], "HWC_KELZAR")

        req = TriageRequest(age_years=30, sex="Male", symptoms="Bitten by snake on ankle")
        cards = get_first_aid_cards(TriageLevel.EMERGENCY, ["RF_ENVENOMATION_POISON"], req)
        self.assertTrue(any(c.card_id == "FA_SNAKE_POISON" for c in cards))

        # Auto First-Aid plan directly from entered vitals + symptoms without typing a separate question
        burn_req = TriageRequest(
            age_years=26,
            sex="Female",
            symptoms="Severe burn on forearm after cooking accident",
            vitals=PatientVitals(temp_c=39.6, spo2=88, systolic_bp=88),
        )
        burn_resp, _ = LocalTriageEngine(gguf_path=None).predict(burn_req, enable_guardrail=True)
        auto_plan = generate_auto_first_aid_plan(burn_req, burn_resp)
        card_ids = {c.card_id for c in auto_plan["cards"]}
        self.assertIn("FA_BURN", card_ids)
        self.assertIn("FA_HYPOXIA", card_ids)
        self.assertIn("FA_HIGH_FEVER", card_ids)
        self.assertIn("FA_SHOCK", card_ids)
        self.assertGreaterEqual(len(auto_plan["vital_alerts_en"]), 3)
        self.assertGreater(len(auto_plan["kb_guidance"]), 0)

    def test_longitudinal_repeat_fever_and_booking_and_108_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = LocalClinicStore(Path(tmpdir) / "test_clinic.db")
            old_ts = (datetime.now(timezone.utc) - timedelta(days=4)).isoformat()
            req1 = TriageRequest(age_years=28, sex="Female", symptoms="Mild fever", vitals=PatientVitals(temp_c=38.0))
            resp1 = TriageResponse(triage_level=TriageLevel.ROUTINE, clinical_reasoning="Initial day 1 fever")
            store.record_visit("P-901", "Asha Devi", "Kelzar", req1, resp1, created_at=old_ts)

            req2 = TriageRequest(age_years=28, sex="Female", symptoms="Still having fever", vitals=PatientVitals(temp_c=38.4))
            resp2 = TriageResponse(triage_level=TriageLevel.ROUTINE, clinical_reasoning="Repeat visit")
            escalated = store.check_longitudinal_escalation("P-901", req2, resp2)
            self.assertEqual(escalated.triage_level, TriageLevel.URGENT)
            self.assertIn("LG_PROLONGED_REPEAT_FEVER", escalated.guardrail_rules)

            apt = store.create_appointment(
                "P-901", "Asha Devi", "9999999999", "PHC_ANJI", "PHC Anji", "ROUTINE", "2026-12-12", "Persistent fever"
            )
            self.assertEqual(apt["status"], "PENDING_SYNC")
            self.assertIn("GRAMIN_APT|", apt["sms_payload"])

            handover = build_doctor_handover_payload("P-901", "Asha Devi", "Kelzar", req2, escalated, apt["booking_id"])
            self.assertIn("GraminTriage-v1", handover)

        conf = create_or_confirm_appointment(
            AppointmentRequest(
                patient_id="P-902",
                patient_name="Suresh",
                facility_id="PHC_ANJI",
                triage_level="ROUTINE",
                preferred_date="2026-12-12",
                symptoms_summary="Moderate fever checkup",
            )
        )
        self.assertTrue(conf["confirmed"])
        self.assertEqual(conf["appointment"]["status"], "CONFIRMED")
        self.assertTrue(conf["appointment"]["token_number"].startswith("OPD-"))

        disp = dispatch_ambulance(
            AmbulanceDispatchRequest(
                patient_id="P-903",
                patient_name="Mohan",
                village="Kelzar",
                patient_lat=20.8220,
                patient_lon=78.7350,
                rule_ids=["RF_CHEST_PAIN"],
            )
        )
        mid = track_ambulance(disp["dispatch_id"], step=0.5)
        self.assertEqual(mid["status"], "EN_ROUTE")
        self.assertEqual(mid["progress_pct"], 50.0)
        end = track_ambulance(disp["dispatch_id"], step=1.0)
        self.assertEqual(end["status"], "ON_SCENE")
        self.assertEqual(end["distance_km"], 0.0)

    def test_first_aid_kb_retrieval_and_kaggle_loader(self) -> None:
        hits = search_first_aid_kb("spinal injury moving casualty", limit=2)
        self.assertGreater(len(hits), 0)
        ans = answer_first_aid_question("When should you move an injured person with spinal injury?")
        self.assertEqual(ans["backend"], "offline_first_aid_kb")
        self.assertGreater(len(ans["answer"]), 20)

        # Hinglish stopword safety: "Main inko help kaise karu?" must NOT match "main symptoms" of blue bottle sting
        no_ctx = answer_first_aid_question("Main inko help kaise karu?")
        self.assertEqual(no_ctx["backend"], "offline_clarification_prompt")
        self.assertNotIn("blue bottle", no_ctx["answer"].lower())

        # With active snakebite triage context, "Main inko help kaise karu?" guides on snakebite stabilization
        snake_req = TriageRequest(age_years=30, sex="Male", symptoms="Bitten by snake on ankle")
        snake_resp, _ = LocalTriageEngine(gguf_path=None).predict(snake_req, enable_guardrail=True)
        with_ctx = answer_first_aid_question(
            "Main inko help kaise karu?",
            patient_context={"req": snake_req, "resp": snake_resp},
        )
        self.assertEqual(with_ctx["backend"], "offline_context_stabilization")
        self.assertIn("सर्पदंश", with_ctx["answer"])

        # Hinglish clinical keyword mapping
        hinglish_snake = answer_first_aid_question("saanp ne kata hai kya kare")
        self.assertEqual(hinglish_snake["backend"], "offline_first_aid_kb")
        self.assertIn("snake", (hinglish_snake["answer"] + str(hinglish_snake["references"])).lower())

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_file = Path(tmpdir) / "first_aid.csv"
            csv_file.write_text("question,answer\nHow to treat minor burn?,Cool under running water for 10-20 minutes.\n", encoding="utf-8")
            loaded = load_kaggle_first_aid_files(Path(tmpdir))
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["source"], "kaggle:elvisblitti/first-aid")

    def test_asha_home_care_followup_reminders(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = LocalClinicStore(Path(tmpdir) / "clinic.db")
            fup = store.schedule_followup("VILL-901", "Sita Devi", "Kelzar", "SELF_CARE")
            self.assertEqual(fup["due_in_hours"], 48)
            self.assertEqual(fup["status"], "SCHEDULED")
            self.assertEqual(len(store.list_followups("SCHEDULED")), 1)
            store.complete_followup(fup["followup_id"])
            self.assertEqual(len(store.list_followups("SCHEDULED")), 0)
            self.assertEqual(store.list_followups("COMPLETED")[0]["followup_id"], fup["followup_id"])

            # Gov NHM / ABDM ASHA encounter logging & receipt confirmation
            rec = store.record_gov_asha_log(
                asha_worker_id="ASHA-MH-WRD-104",
                patient_id="VILL-901",
                patient_name="Sita Devi",
                village="Kelzar",
                triage_level="SELF_CARE",
                activity_type="HOME_CARE_FOLLOWUP_VISIT",
            )
            self.assertEqual(rec["status"], "PENDING_GOV_SYNC")
            synced = store.mark_gov_log_synced(rec["log_id"], "NHM-REC-TEST001")
            self.assertIsNotNone(synced)
            self.assertEqual(synced["status"], "SYNCED_NHM")
            self.assertEqual(synced["gov_receipt_id"], "NHM-REC-TEST001")

    def test_non_clinical_greeting_and_wellness_guards(self) -> None:
        # Greetings & wellness in Ask First-Aid must respond instantly with zero random KB hits
        how_res = answer_first_aid_question("how are you?", use_rag_slm=True)
        self.assertEqual(how_res["backend"], "offline_greeting_response")
        self.assertEqual(how_res["references"], [])

        fine_fa = answer_first_aid_question("I am fine", use_rag_slm=True)
        self.assertEqual(fine_fa["backend"], "offline_wellness_response")
        self.assertEqual(fine_fa["references"], [])

        # KB search must not match conversational words like "fine" or "are"
        self.assertEqual(search_first_aid_kb("I am fine"), [])
        self.assertEqual(search_first_aid_kb("how are you?"), [])

        # Healthy "I am fine" with normal vitals short-circuits safely in Triage
        engine = LocalTriageEngine(gguf_path=None)
        norm_req = TriageRequest(age_years=25, sex="Female", symptoms="I am fine", vitals=PatientVitals(temp_c=37.0, spo2=98))
        resp_norm, meta_norm = engine.predict(norm_req, enable_guardrail=True)
        self.assertEqual(meta_norm["backend"], "clinical_input_check")
        self.assertEqual(meta_norm["non_clinical_kind"], "wellness")

        # Arbitrary casual small-talk must also stay instant with zero random KB hits
        for casual in ("what is your name?", "whats up bro", "hiiii!", "good morning", "bye see you"):
            res_c = answer_first_aid_question(casual, use_rag_slm=True)
            self.assertEqual(res_c["backend"], "offline_greeting_response", msg=casual)
            self.assertEqual(res_c["references"], [], msg=casual)

        # Negated wellness ("I am NOT feeling well") MUST NOT be treated as healthy!
        unwell_req = TriageRequest(age_years=30, sex="Female", symptoms="I am not feeling well", vitals=PatientVitals(temp_c=37.0, spo2=98))
        _, meta_unwell = engine.predict(unwell_req, enable_guardrail=True)
        self.assertNotEqual(meta_unwell["backend"], "clinical_input_check")

        # Critical vitals ("silent hypoxia") must NEVER be skipped even if patient says "I am fine"
        hyp_req = TriageRequest(age_years=60, sex="Male", symptoms="I am fine", vitals=PatientVitals(temp_c=37.0, spo2=86))
        resp_hyp, meta_hyp = engine.predict(hyp_req, enable_guardrail=True)
        self.assertNotEqual(meta_hyp["backend"], "clinical_input_check")
        self.assertEqual(resp_hyp.triage_level, TriageLevel.EMERGENCY)

        # Hinglish seizures (daure) & preeclampsia detected even if pregnant flag unchecked
        seiz_req = TriageRequest(age_years=4, sex="Male", symptoms="bachche ko tez bukhar aur daure pad rahe hai")
        resp_seiz, _ = engine.predict(seiz_req, enable_guardrail=True)
        self.assertEqual(resp_seiz.triage_level, TriageLevel.EMERGENCY)

        preg_req = TriageRequest(age_years=26, sex="Female", pregnant=False, symptoms="pregnant woman severe headache and blurred vision", vitals=PatientVitals(systolic_bp=162))
        resp_preg, _ = engine.predict(preg_req, enable_guardrail=True)
        self.assertEqual(resp_preg.triage_level, TriageLevel.EMERGENCY)
        self.assertIn("RF_PREGNANCY_PREECLAMPSIA", resp_preg.guardrail_rules)

        # Hinglish cold/cough KB lookup and negation-aware KB stripping
        khansi_q = search_first_aid_kb("khansi aur gala kharab hai", limit=2)[0]["question"]
        self.assertTrue("Sore Throat" in khansi_q or "Cough" in khansi_q, msg=khansi_q)
        self.assertIn("Cold", search_first_aid_kb("sardi zukham ho gaya hai", limit=2)[0]["question"])
        neg_kb = search_first_aid_kb("no chest pain, mild acidity after dinner", limit=2)
        self.assertFalse(any("chest" in r["question"].lower() for r in neg_kb))


if __name__ == "__main__":
    unittest.main()
