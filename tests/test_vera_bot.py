from __future__ import annotations

import concurrent.futures
import json
import os
import re
import sys
import unittest
from pathlib import Path
from typing import Any, Dict

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Force deterministic mode for fast, repeatable unit tests
os.environ["LLM_PROVIDER"] = "deterministic"

import bot  # noqa: E402
from app.services.conversation_manager import conversation_manager  # noqa: E402
from app.services.decision_engine import DecisionEngine  # noqa: E402
from app.services.message_validator import MessageValidator  # noqa: E402
from app.services.prompt_composer import PromptComposer  # noqa: E402
from app.services.reply_engine import ReplyEngine  # noqa: E402
from app.storage.context_store import store  # noqa: E402
from app.utils.suppression_manager import suppression_manager  # noqa: E402
from dataset import generate_dataset  # noqa: E402
from main import app  # noqa: E402


def _load_seeds_utf8(seed_dir: Path):
    """Read seed JSON files explicitly as UTF-8 (avoids Windows cp1252 mojibake on '₹')."""
    categories = {}
    for f in (seed_dir / "categories").glob("*.json"):
        with open(f, encoding="utf-8") as fp:
            data = json.load(fp)
            categories[data["slug"]] = data
    with open(seed_dir / "merchants_seed.json", encoding="utf-8") as fp:
        merchants = json.load(fp)["merchants"]
    with open(seed_dir / "customers_seed.json", encoding="utf-8") as fp:
        customers = json.load(fp)["customers"]
    with open(seed_dir / "triggers_seed.json", encoding="utf-8") as fp:
        triggers = json.load(fp)["triggers"]
    return categories, merchants, customers, triggers


def _load_expanded() -> Dict[str, Any]:
    import random

    rnd = random.Random(generate_dataset.SEED)
    categories, m_seeds, c_seeds, t_seeds = _load_seeds_utf8(ROOT / "dataset")
    merchants = generate_dataset.expand_merchants(m_seeds, rnd)
    customers = generate_dataset.expand_customers(c_seeds, merchants, rnd)
    triggers = generate_dataset.expand_triggers(t_seeds, merchants, customers, rnd)
    by_kind: Dict[str, list] = {}
    for t in triggers:
        by_kind.setdefault(t["kind"], []).append(t)
    pairs = []
    tid = 1
    for kind, ts in sorted(by_kind.items()):
        for t in ts[:2]:
            pairs.append({
                "test_id": f"T{tid:02d}",
                "trigger_id": t["id"],
                "merchant_id": t["merchant_id"],
                "customer_id": t.get("customer_id"),
            })
            tid += 1
            if len(pairs) >= 30:
                break
        if len(pairs) >= 30:
            break
    return {
        "categories": categories,
        "merchants": {m["merchant_id"]: m for m in merchants},
        "customers": {c["customer_id"]: c for c in customers},
        "triggers": {t["id"]: t for t in triggers},
        "pairs": pairs,
    }


DATA = _load_expanded()


class VeraBotTestSuite(unittest.TestCase):
    def setUp(self) -> None:
        store.clear()
        suppression_manager.clear()
        conversation_manager.clear()
        self.client = TestClient(app)

    def _seed_base(self) -> None:
        for slug, cat in DATA["categories"].items():
            store.push("category", slug, 1, cat)
        for mid, m in DATA["merchants"].items():
            store.push("merchant", mid, 1, m)
        for cid, c in DATA["customers"].items():
            store.push("customer", cid, 1, c)
        for tid, t in DATA["triggers"].items():
            store.push("trigger", tid, 1, t)

    # 1. All 30 canonical cases + schema + zero URLs + taboo safety
    def test_all_30_canonical_cases(self) -> None:
        self.assertEqual(len(DATA["pairs"]), 30)
        required_keys = {"body", "cta", "send_as", "suppression_key", "rationale"}
        for pair in DATA["pairs"]:
            t = DATA["triggers"][pair["trigger_id"]]
            m = DATA["merchants"][pair["merchant_id"]]
            c = DATA["customers"].get(pair["customer_id"]) if pair["customer_id"] else None
            cat = DATA["categories"][m["category_slug"]]
            out = bot.compose(cat, m, t, c)
            self.assertEqual(set(out.keys()), required_keys)
            self.assertTrue(out["body"].strip(), f"Empty body for {pair['test_id']}")
            self.assertNotRegex(out["body"], r"https?://|www\.", f"URL found in {pair['test_id']}")
            self.assertNotRegex(out["body"], r"\bDr\.\s+Dr\.", f"Double Dr. in {pair['test_id']}")
            if c is not None:
                self.assertEqual(out["send_as"], "merchant_on_behalf")
            else:
                self.assertEqual(out["send_as"], "vera")
            ok, issues, _ = MessageValidator.validate(
                out, cat, m, t, c, strict_grounding=False
            )
            self.assertTrue(ok, f"Validation failed on {pair['test_id']}: {issues} | {out['body']}")

    # 2. All 5 categories + unknown category
    def test_all_five_categories_and_unknown_category(self) -> None:
        for slug in ("dentists", "salons", "restaurants", "gyms", "pharmacies"):
            m = next(m for m in DATA["merchants"].values() if m["category_slug"] == slug)
            t = next(t for t in DATA["triggers"].values() if t["merchant_id"] == m["merchant_id"] and t["scope"] == "merchant")
            out = bot.compose(DATA["categories"][slug], m, t, None)
            self.assertTrue(len(out["body"]) > 20)

        # Unknown category via /v1/tick does not crash
        store.push("merchant", "m_unknown", 1, {
            "merchant_id": "m_unknown",
            "category_slug": "pet_grooming",
            "identity": {"name": "Paws Studio", "city": "Pune", "locality": "Baner", "languages": ["en"], "owner_first_name": "Neha", "verified": True},
            "performance": {"views": 500, "calls": 9, "ctr": 0.03},
            "offers": [{"id": "o1", "title": "Bath & Trim @ ₹499", "status": "active"}],
            "signals": [],
        })
        store.push("trigger", "t_unknown", 1, {
            "id": "t_unknown",
            "scope": "merchant",
            "kind": "curious_ask_due",
            "source": "internal",
            "merchant_id": "m_unknown",
            "payload": {"ask_template": "top_service"},
            "urgency": 2,
            "suppression_key": "unk:1",
            "expires_at": "2026-06-30T00:00:00Z",
        })
        resp = self.client.post("/v1/tick", json={"now": "2026-04-26T10:00:00Z", "available_triggers": ["t_unknown"]})
        self.assertEqual(resp.status_code, 200)
        actions = resp.json()["actions"]
        self.assertEqual(len(actions), 1)
        self.assertIn("Paws Studio", actions[0]["body"])

    # 3. Competing triggers: non-urgency-only ranking & decision record
    def test_competing_triggers_ranking_and_decision_record(self) -> None:
        self._seed_base()
        engine = DecisionEngine()
        # Dr. Meera has research_digest (urg 2), regulation_change (urg 4), recall_due (urg 3),
        # cde_opportunity (urg 1), competitor_opened (urg 2)
        resolved, records = engine.evaluate_triggers_with_records(
            [
                "trg_001_research_digest_dentists",
                "trg_002_compliance_dci_radiograph",
                "trg_022_cde_webinar_dentists",
                "trg_023_competitor_opened_dentist",
            ],
            "2026-04-26T10:00:00Z",
        )
        self.assertEqual(len(resolved), 1)
        self.assertEqual(len(records), 1)
        self.assertEqual(len(records[0].rejected_alternatives), 3)
        self.assertTrue(records[0].reason_for_selection)
        self.assertTrue(records[0].reason_for_now)

        # Distant Diwali festival (188d away) vs active bridal/curious_ask for Studio11
        store.push("trigger", "trg_high_urg_placeholder", 1, {
            "id": "trg_high_urg_placeholder",
            "scope": "merchant",
            "kind": "festival_upcoming",
            "source": "external",
            "merchant_id": "m_006_southindiancafe_restaurant_bangalore",
            "payload": {"placeholder": True, "festival": "Diwali", "days_until": 188},
            "urgency": 5,  # Higher raw urgency!
            "suppression_key": "fake_urg_fest",
            "expires_at": "2026-11-02T00:00:00Z",
        })
        resolved2, _ = engine.evaluate_triggers_with_records(
            ["trg_high_urg_placeholder", "trg_013_corporate_thali_planning"],
            "2026-04-26T10:00:00Z",
        )
        # Active planning intent (urg 4, merchant literally asked!) MUST beat placeholder Diwali (urg 5)!
        self.assertEqual(resolved2[0][2]["id"], "trg_013_corporate_thali_planning")

    # 4. Expired triggers rejected
    def test_expired_triggers_rejected(self) -> None:
        self._seed_base()
        resp = self.client.post("/v1/tick", json={
            "now": "2026-05-05T00:00:00Z",  # After trg_001 expires (2026-05-03)
            "available_triggers": ["trg_001_research_digest_dentists"],
        })
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["actions"], [])

    # 5. Suppression & consent gates
    def test_suppression_and_customer_consent_gates(self) -> None:
        self._seed_base()
        # Anonymous customer with no phone, opt_in=false, empty consent
        store.push("trigger", "trg_bad_consent", 1, {
            "id": "trg_bad_consent",
            "scope": "customer",
            "kind": "recall_due",
            "source": "internal",
            "merchant_id": "m_010_sunrisepharm_pharmacy_lucknow",
            "customer_id": "c_015_anonymous_for_m010",
            "payload": {"service_due": "checkup"},
            "urgency": 4,
            "suppression_key": "bad_consent_1",
            "expires_at": "2026-06-30T00:00:00Z",
        })
        r = self.client.post("/v1/tick", json={
            "now": "2026-04-26T10:00:00Z",
            "available_triggers": ["trg_bad_consent"],
        })
        self.assertEqual(r.json()["actions"], [])

        # Repeat dispatch of same suppression_key is blocked
        r1 = self.client.post("/v1/tick", json={
            "now": "2026-04-26T10:00:00Z",
            "available_triggers": ["trg_001_research_digest_dentists"],
        })
        self.assertEqual(len(r1.json()["actions"]), 1)
        r2 = self.client.post("/v1/tick", json={
            "now": "2026-04-26T10:10:00Z",
            "available_triggers": ["trg_001_research_digest_dentists"],
        })
        self.assertEqual(r2.json()["actions"], [])

    # 6, 7, 8. Context versioning: atomic update, same-version idempotent no-op, older-version 409
    def test_context_versioning_contract(self) -> None:
        payload_v1 = {"merchant_id": "m_ver", "category_slug": "dentists", "performance": {"views": 100}}
        payload_v1_mut = {"merchant_id": "m_ver", "category_slug": "dentists", "performance": {"views": 999}}
        payload_v2 = {"merchant_id": "m_ver", "category_slug": "dentists", "performance": {"views": 250}}

        r1 = self.client.post("/v1/context", json={"scope": "merchant", "context_id": "m_ver", "version": 1, "payload": payload_v1, "delivered_at": "2026-04-26T10:00:00Z"})
        self.assertEqual(r1.status_code, 200)
        self.assertTrue(r1.json()["accepted"])

        # Same version re-push: HTTP 200 no-op, MUST NOT overwrite prior payload!
        r_dup = self.client.post("/v1/context", json={"scope": "merchant", "context_id": "m_ver", "version": 1, "payload": payload_v1_mut, "delivered_at": "2026-04-26T10:01:00Z"})
        self.assertEqual(r_dup.status_code, 200)
        self.assertTrue(r_dup.json()["accepted"])
        self.assertEqual(store.get("merchant", "m_ver")["performance"]["views"], 100)

        # Higher version atomically replaces
        r2 = self.client.post("/v1/context", json={"scope": "merchant", "context_id": "m_ver", "version": 2, "payload": payload_v2, "delivered_at": "2026-04-26T10:02:00Z"})
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(store.get("merchant", "m_ver")["performance"]["views"], 250)

        # Older version rejected with 409, newer context untouched
        r_old = self.client.post("/v1/context", json={"scope": "merchant", "context_id": "m_ver", "version": 1, "payload": payload_v1, "delivered_at": "2026-04-26T10:03:00Z"})
        self.assertEqual(r_old.status_code, 409)
        self.assertFalse(r_old.json()["accepted"])
        self.assertEqual(r_old.json()["current_version"], 2)
        self.assertEqual(store.get("merchant", "m_ver")["performance"]["views"], 250)

    # 9. Auto-reply hell (3-step escalation)
    def test_auto_reply_hell(self) -> None:
        self._seed_base()
        mid = "m_001_drmeera_dentist_delhi"
        msg = "Thank you for contacting Dr. Meera's Dental Clinic! Our team will respond shortly."
        r1 = self.client.post("/v1/reply", json={"conversation_id": "c_auto_1", "merchant_id": mid, "from_role": "merchant", "message": msg, "received_at": "2026-04-26T10:00:00Z", "turn_number": 2}).json()
        self.assertEqual(r1["action"], "send")
        r2 = self.client.post("/v1/reply", json={"conversation_id": "c_auto_2", "merchant_id": mid, "from_role": "merchant", "message": msg, "received_at": "2026-04-26T10:05:00Z", "turn_number": 3}).json()
        self.assertEqual(r2["action"], "wait")
        self.assertEqual(r2["wait_seconds"], 14400)
        r3 = self.client.post("/v1/reply", json={"conversation_id": "c_auto_3", "merchant_id": mid, "from_role": "merchant", "message": msg, "received_at": "2026-04-26T14:10:00Z", "turn_number": 4}).json()
        self.assertEqual(r3["action"], "end")

    # 10. Intent transition (must NOT ask qualifying questions)
    def test_intent_transition(self) -> None:
        self._seed_base()
        mid = "m_001_drmeera_dentist_delhi"
        res = self.client.post("/v1/reply", json={
            "conversation_id": "conv_intent",
            "merchant_id": mid,
            "from_role": "merchant",
            "message": "Ok lets do it. Whats next?",
            "received_at": "2026-04-26T10:00:00Z",
            "turn_number": 2,
        }).json()
        self.assertEqual(res["action"], "send")
        body_low = res["body"].lower()
        self.assertTrue(any(w in body_low for w in ("done", "draft", "confirm", "sending")))
        for qual in ("would you", "do you", "can you tell", "what if", "how about"):
            self.assertNotIn(qual, body_low)

        # Follow up with CONFIRM -> executes once, does NOT ask CONFIRM again on repeat
        c1 = self.client.post("/v1/reply", json={"conversation_id": "conv_intent", "merchant_id": mid, "from_role": "merchant", "message": "CONFIRM", "received_at": "2026-04-26T10:01:00Z", "turn_number": 3}).json()
        self.assertEqual(c1["action"], "send")
        self.assertIn("confirmed", c1["body"].lower())
        c2 = self.client.post("/v1/reply", json={"conversation_id": "conv_intent", "merchant_id": mid, "from_role": "merchant", "message": "CONFIRM", "received_at": "2026-04-26T10:02:00Z", "turn_number": 4}).json()
        self.assertIn("already", c2["body"].lower())

    # 11. Hostile reply ends AND suppresses merchant on next tick
    def test_hostile_reply_suppresses_future_ticks(self) -> None:
        self._seed_base()
        mid = "m_001_drmeera_dentist_delhi"
        res = self.client.post("/v1/reply", json={
            "conversation_id": "conv_host",
            "merchant_id": mid,
            "from_role": "merchant",
            "message": "Stop messaging me. This is useless spam.",
            "received_at": "2026-04-26T10:00:00Z",
            "turn_number": 2,
        }).json()
        self.assertEqual(res["action"], "end")

        tick_res = self.client.post("/v1/tick", json={
            "now": "2026-04-26T10:30:00Z",
            "available_triggers": ["trg_001_research_digest_dentists"],
        }).json()
        self.assertEqual(tick_res["actions"], [])

    # 12. Curveball, irrelevant, not now, price objection, human handoff
    def test_conversation_edge_cases(self) -> None:
        self._seed_base()
        mid = "m_001_drmeera_dentist_delhi"
        r_gst = ReplyEngine.process_reply("c1", mid, None, "merchant", "Can you help me file my GST?", 2)
        self.assertEqual(r_gst["action"], "send")
        self.assertIn("outside", r_gst["body"].lower())

        r_irr = ReplyEngine.process_reply("c2", mid, None, "merchant", "???", 2)
        self.assertEqual(r_irr["action"], "send")

        r_wait = ReplyEngine.process_reply("c3", mid, None, "merchant", "Not now, busy with patients", 2)
        self.assertEqual(r_wait["action"], "wait")

        r_price = ReplyEngine.process_reply("c4", mid, None, "merchant", "Too expensive for me", 2)
        self.assertEqual(r_price["action"], "send")
        self.assertIn("2410", r_price["body"])

        r_human = ReplyEngine.process_reply("c5", mid, None, "merchant", "Can I talk to a human agent?", 2)
        self.assertEqual(r_human["action"], "send")
        self.assertIn("specialist", r_human["body"].lower())

    # 13. Validator blocks taboos, medical claims, URLs, ungrounded numbers
    def test_validator_hard_constraints(self) -> None:
        cat = DATA["categories"]["dentists"]
        m = DATA["merchants"]["m_001_drmeera_dentist_delhi"]
        t = DATA["triggers"]["trg_001_research_digest_dentists"]
        bad = {
            "body": "Dr. Dr. Meera, this is 100% safe and guaranteed to increase your sales by 97% https://evil.example/x",
            "cta": "open_ended",
            "send_as": "vera",
            "suppression_key": "k",
            "rationale": "r",
        }
        ok, issues, sanitized = MessageValidator.validate(bad, cat, m, t, None, strict_grounding=True)
        self.assertFalse(ok)
        self.assertNotIn("https://", sanitized["body"])
        self.assertNotIn("Dr. Dr.", sanitized["body"])
        self.assertTrue(any("taboo_phrase" in i for i in issues))
        self.assertTrue(any("ungrounded_number" in i for i in issues))

    # 14. Malformed input handling
    def test_malformed_context_inputs(self) -> None:
        r_scope = self.client.post("/v1/context", json={"scope": "invalid", "context_id": "x", "version": 1, "payload": {}})
        self.assertEqual(r_scope.status_code, 400)
        self.assertEqual(r_scope.json()["reason"], "invalid_scope")

        r_ver = self.client.post("/v1/context", json={"scope": "merchant", "context_id": "x", "version": 0, "payload": {}})
        self.assertEqual(r_ver.status_code, 400)

        huge = {"data": "a" * (510 * 1024)}
        r_big = self.client.post("/v1/context", json={"scope": "merchant", "context_id": "big", "version": 1, "payload": huge})
        self.assertEqual(r_big.status_code, 400)
        self.assertEqual(r_big.json()["reason"], "payload_too_large")

    # 15. Thread safety under concurrent context pushes
    def test_concurrent_context_pushes(self) -> None:
        def push_v(ver: int) -> None:
            store.push("merchant", "m_race", ver, {"merchant_id": "m_race", "v": ver})

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(push_v, list(range(1, 51)) + list(range(50, 0, -1))))

        self.assertEqual(store.get_version("merchant", "m_race"), 50)
        self.assertEqual(store.get("merchant", "m_race")["v"], 50)

    # 16. Max 20 actions per tick
    def test_tick_caps_at_20_actions(self) -> None:
        self._seed_base()
        tids = []
        for i in range(1, 30):
            mid = f"m_cap_{i:02d}"
            tid = f"t_cap_{i:02d}"
            store.push("merchant", mid, 1, {
                "merchant_id": mid,
                "category_slug": "restaurants",
                "identity": {"name": f"Cafe {i}", "city": "Delhi", "locality": "Saket", "languages": ["en"], "owner_first_name": f"Owner{i}", "verified": True},
                "performance": {"views": 1000 + i, "calls": 15, "ctr": 0.03},
                "offers": [],
                "signals": [],
            })
            store.push("trigger", tid, 1, {
                "id": tid,
                "scope": "merchant",
                "kind": "curious_ask_due",
                "source": "internal",
                "merchant_id": mid,
                "payload": {"ask_template": "top_dish"},
                "urgency": 2,
                "suppression_key": f"cap:{i}",
                "expires_at": "2026-06-30T00:00:00Z",
            })
            tids.append(tid)
        resp = self.client.post("/v1/tick", json={"now": "2026-04-26T10:00:00Z", "available_triggers": tids})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(resp.json()["actions"]), 20)

    # 17 & 18. Healthz, metadata, and teardown
    def test_healthz_metadata_teardown(self) -> None:
        self._seed_base()
        h = self.client.get("/v1/healthz")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["status"], "ok")
        self.assertEqual(h.json()["contexts_loaded"]["category"], 5)
        self.assertEqual(h.json()["contexts_loaded"]["merchant"], 50)

        m = self.client.get("/v1/metadata")
        self.assertEqual(m.status_code, 200)
        for k in ("team_name", "team_members", "model", "approach", "contact_email", "version", "submitted_at"):
            self.assertIn(k, m.json())

        td = self.client.post("/v1/teardown")
        self.assertEqual(td.status_code, 200)
        h2 = self.client.get("/v1/healthz").json()
        self.assertEqual(h2["contexts_loaded"], {"category": 0, "merchant": 0, "customer": 0, "trigger": 0})

    # 19. Adaptive injection: v2 category digest & v2 merchant perf reflected immediately
    def test_adaptive_injection_uses_latest_versions(self) -> None:
        self._seed_base()
        # Push v2 category with a brand-new unseen digest item
        cat_v2 = dict(DATA["categories"]["dentists"])
        cat_v2["digest"] = list(cat_v2["digest"]) + [{
            "id": "d_2026W18_new_laser_guideline",
            "kind": "compliance",
            "title": "New laser safety checklist effective 2026-07-01",
            "source": "IDA Safety Bulletin May 2026",
            "summary": "Protective eyewear documentation required for diode lasers.",
            "actionable": "Log protective eyewear specs in your clinic SOP before Jul 1",
        }]
        r_cat = self.client.post("/v1/context", json={
            "scope": "category", "context_id": "dentists", "version": 2,
            "payload": cat_v2, "delivered_at": "2026-04-26T10:50:00Z",
        })
        self.assertEqual(r_cat.status_code, 200)

        # Push v2 merchant with updated performance
        m_v2 = dict(DATA["merchants"]["m_001_drmeera_dentist_delhi"])
        m_v2["performance"] = {"window_days": 30, "views": 3990, "calls": 31, "ctr": 0.036, "delta_7d": {"views_pct": 0.42, "calls_pct": 0.35}}
        r_m = self.client.post("/v1/context", json={
            "scope": "merchant", "context_id": "m_001_drmeera_dentist_delhi", "version": 2,
            "payload": m_v2, "delivered_at": "2026-04-26T10:51:00Z",
        })
        self.assertEqual(r_m.status_code, 200)

        # Push brand-new unseen trigger referencing the injected digest item
        new_trg = {
            "id": "trg_injected_laser_2026",
            "scope": "merchant", "kind": "regulation_change", "source": "external",
            "merchant_id": "m_001_drmeera_dentist_delhi", "customer_id": None,
            "payload": {"category": "dentists", "top_item_id": "d_2026W18_new_laser_guideline", "deadline_iso": "2026-07-01"},
            "urgency": 4, "suppression_key": "injected:laser:2026", "expires_at": "2026-07-01T00:00:00Z",
        }
        self.client.post("/v1/context", json={"scope": "trigger", "context_id": new_trg["id"], "version": 1, "payload": new_trg, "delivered_at": "2026-04-26T10:52:00Z"})

        tick = self.client.post("/v1/tick", json={"now": "2026-04-26T10:55:00Z", "available_triggers": [new_trg["id"]]}).json()
        self.assertEqual(len(tick["actions"]), 1)
        body = tick["actions"][0]["body"]
        self.assertIn("laser", body.lower())
        self.assertIn("IDA Safety Bulletin May 2026", body)
        self.assertIn("2026-07-01", body)

        # Verify v2 merchant numbers appear on a follow-up trigger without stale v1 values
        perf_trg = {
            "id": "trg_injected_spike_v2",
            "scope": "merchant", "kind": "perf_spike", "source": "internal",
            "merchant_id": "m_001_drmeera_dentist_delhi", "customer_id": None,
            "payload": {"metric": "calls", "window": "7d"},
            "urgency": 2, "suppression_key": "injected:spike:v2", "expires_at": "2026-05-15T00:00:00Z",
        }
        self.client.post("/v1/context", json={"scope": "trigger", "context_id": perf_trg["id"], "version": 1, "payload": perf_trg, "delivered_at": "2026-04-26T11:00:00Z"})
        tick2 = self.client.post("/v1/tick", json={"now": "2026-04-26T11:05:00Z", "available_triggers": [perf_trg["id"]]}).json()
        self.assertEqual(len(tick2["actions"]), 1)
        self.assertIn("31", tick2["actions"][0]["body"])
        self.assertIn("35%", tick2["actions"][0]["body"])

    # 20. DecisionRecord directive + honest screening wording + no "0%" missing delta
    def test_decision_directive_and_honest_recall_wording(self) -> None:
        self._seed_base()
        engine = DecisionEngine()
        store.push("trigger", "trg_missing_delta", 1, {
            "id": "trg_missing_delta",
            "scope": "merchant", "kind": "perf_dip", "source": "internal",
            "merchant_id": "m_002_bharat_dentist_mumbai",
            "payload": {"metric": "calls", "window": "7d"},
            "urgency": 3, "suppression_key": "miss_delta:1", "expires_at": "2026-05-20T00:00:00Z",
        })
        _, recs = engine.evaluate_triggers_with_records(["trg_missing_delta"], "2026-04-26T10:00:00Z")
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].decision_mode, "recovery_action")
        self.assertIn("verify your Google profile", recs[0].recommended_action)
        self.assertIn("50%", recs[0].reason_for_now)  # derived from merchant delta_7d, NOT 0%!
        self.assertIn("unverified_gbp", recs[0].related_signals)

        # Supply alert must NOT claim all 240 chronic-Rx patients are affected
        out = bot.compose(
            DATA["categories"]["pharmacies"],
            DATA["merchants"]["m_009_apollo_pharmacy_jaipur"],
            DATA["triggers"]["trg_018_supply_atorvastatin_recall"],
            None,
        )
        self.assertIn("screen", out["body"].lower())
        self.assertIn("affected", out["body"].lower())

    # 21. Validator bare-domain URLs, competing CTAs, contradictory CTAs, fake urgency
    def test_validator_extended_rules(self) -> None:
        cat = DATA["categories"]["dentists"]
        m = DATA["merchants"]["m_001_drmeera_dentist_delhi"]
        t = DATA["triggers"]["trg_001_research_digest_dentists"]

        # Valid citation & decimal must NOT be stripped
        good = {
            "body": "Dr. Meera, Smile Studio opened 1.3 km away. IPS e.max update — JIDA Oct 2026, p.14. Reply YES for the draft.",
            "cta": "binary_yes_no", "send_as": "vera", "suppression_key": "k", "rationale": "r",
        }
        _, _, san_good = MessageValidator.validate(good, cat, m, t, None, strict_grounding=False)
        self.assertIn("1.3 km", san_good["body"])
        self.assertIn("p.14", san_good["body"])
        self.assertIn("IPS e.max", san_good["body"])

        # Bare-domain URL, competing CTAs, contradictory CTA, fake urgency caught
        bad = {
            "body": "Visit bit.ly/abc now! Last 10 minutes only. Reply YES or Reply CONFIRM.",
            "cta": "none", "send_as": "vera", "suppression_key": "k", "rationale": "r",
        }
        ok, issues, san_bad = MessageValidator.validate(bad, cat, m, t, None, strict_grounding=False)
        self.assertFalse(ok)
        self.assertNotIn("bit.ly/abc", san_bad["body"])
        self.assertIn("competing_ctas", issues)
        self.assertIn("contradictory_cta", issues)
        self.assertTrue(any("unsupported_offer_or_urgency" in i for i in issues))

    # 22. Conversation replay: customer auto-reply isolation & changing mind after CONFIRM
    def test_customer_autoreply_isolation_and_cancel_after_confirm(self) -> None:
        self._seed_base()
        mid = "m_001_drmeera_dentist_delhi"
        cid = "c_001_priya_for_m001"
        auto_msg = "Thank you for contacting me, I am away right now."

        # Customer auto-reply must NOT increment merchant's counter or opt out merchant
        rc = ReplyEngine.process_reply("conv_cust_auto", mid, cid, "customer", auto_msg, 2)
        self.assertEqual(rc["action"], "send")
        rm = ReplyEngine.process_reply("conv_merch_auto", mid, None, "merchant", auto_msg, 2)
        self.assertEqual(rm["action"], "send")  # Still merchant's FIRST auto-reply!

        # Changing mind after CONFIRM explicitly cancels queued draft
        ReplyEngine.process_reply("conv_flip", mid, None, "merchant", "Ok lets do it", 2)
        c1 = ReplyEngine.process_reply("conv_flip", mid, None, "merchant", "CONFIRM", 3)
        self.assertIn("confirmed", c1["body"].lower())
        c2 = ReplyEngine.process_reply("conv_flip", mid, None, "merchant", "Actually cancel that", 4)
        self.assertEqual(c2["action"], "end")
        self.assertIn("changed their mind", c2["rationale"].lower())
        # Re-hitting completed conversation stays ended
        c3 = ReplyEngine.process_reply("conv_flip", mid, None, "merchant", "hello?", 5)
        self.assertEqual(c3["action"], "end")

    # 23. Unseen merchant/empty optional fields & duplicate tick idempotency
    def test_unseen_sparse_merchant_and_duplicate_tick(self) -> None:
        store.push("merchant", "m_unseen_999", 1, {
            "merchant_id": "m_unseen_999",
            "category_slug": "bakery_custom",
            "identity": {"name": "Oven Fresh", "city": "Jaipur", "locality": "Vaishali Nagar"},
        })
        store.push("trigger", "t_unseen_999", 1, {
            "id": "t_unseen_999", "scope": "merchant", "kind": "custom_nudge",
            "merchant_id": "m_unseen_999", "payload": {}, "suppression_key": "unseen:999",
        })
        t1 = self.client.post("/v1/tick", json={"now": "2026-04-26T10:00:00Z", "available_triggers": ["t_unseen_999"]}).json()
        self.assertEqual(len(t1["actions"]), 1)
        self.assertIn("Oven Fresh", t1["actions"][0]["body"])
        # Duplicate tick must emit zero actions
        t2 = self.client.post("/v1/tick", json={"now": "2026-04-26T10:05:00Z", "available_triggers": ["t_unseen_999"]}).json()
        self.assertEqual(t2["actions"], [])

    # 24. Expired offer guard, CTA alignment, and category-aware compliance noun
    def test_expired_offer_guard_and_cta_alignment(self) -> None:
        cat_d = DATA["categories"]["dentists"]
        m_meera = DATA["merchants"]["m_001_drmeera_dentist_delhi"]
        t_res = DATA["triggers"]["trg_001_research_digest_dentists"]

        # Expired offer ("Deep Cleaning @ ₹499") pitched without expired framing MUST fail validation
        bad_exp = {
            "body": "Dr. Meera, push Deep Cleaning @ ₹499 today. Reply YES.",
            "cta": "binary_yes_no", "send_as": "vera", "suppression_key": "k", "rationale": "r",
        }
        ok, issues, _ = MessageValidator.validate(bad_exp, cat_d, m_meera, t_res, None, strict_grounding=False)
        self.assertFalse(ok)
        self.assertTrue(any("expired_offer_pitched" in i for i in issues))

        # research_digest CTA matches Reply YES
        rd = bot.compose(cat_d, m_meera, t_res, None)
        self.assertEqual(rd["cta"], "binary_yes_no")
        self.assertIn("Reply YES", rd["body"])

        # Non-dentist compliance update must NOT say "clinic"
        cat_p = dict(DATA["categories"]["pharmacies"])
        cat_p["digest"] = list(cat_p["digest"]) + [{
            "id": "d_pharm_comp_new", "kind": "compliance",
            "title": "New Schedule H1 log check", "source": "State FDA May 2026",
            "summary": "Maintain Rx copies.", "actionable": "Audit last 90d logs",
        }]
        m_p = DATA["merchants"]["m_009_apollo_pharmacy_jaipur"]
        t_p = {
            "id": "t_p_comp", "scope": "merchant", "kind": "regulation_change",
            "merchant_id": m_p["merchant_id"],
            "payload": {"top_item_id": "d_pharm_comp_new", "deadline_iso": "2026-06-30"},
            "suppression_key": "pcomp:1", "expires_at": "2026-06-30T00:00:00Z",
        }
        cp = bot.compose(cat_p, m_p, t_p, None)
        self.assertIn("pharmacy", cp["body"].lower())
        self.assertNotIn("clinic", cp["body"].lower())

    # 25. Grounding sanity on enriched 14 seed messages + unseen merchant with peer/review fields
    def test_enriched_grounding_and_unseen_merchant_dynamic_facts(self) -> None:
        # Ensure all 14 active seed compositions pass strict_grounding (zero fabricated numbers!)
        self._seed_base()
        engine = DecisionEngine()
        resolved, _ = engine.evaluate_triggers_with_records(list(DATA["triggers"].keys()), "2026-04-26T10:35:00Z")
        for cat, m, t, c, send_as in resolved:
            out = bot.compose(cat, m, t, c)
            self.assertNotIn("None", out["body"])
            self.assertNotRegex(out["body"], r"\bDr\.\s+Dr\.")
            ok, issues, _ = MessageValidator.validate(out, cat, m, t, c, strict_grounding=True)
            self.assertTrue(ok, f"Grounding/validation failed for {t['id']}: {issues} | {out['body']}")

        # Unseen salon merchant with brand-new reviews + peer benchmark gets dynamic facts (no hardcoding)
        unseen_cat = dict(DATA["categories"]["salons"])
        unseen_m = {
            "merchant_id": "m_unseen_glow_900",
            "category_slug": "salons",
            "identity": {"name": "Velvet Mirror Salon", "city": "Pune", "locality": "Baner", "verified": True, "languages": ["en"], "owner_first_name": "Meghna"},
            "subscription": {"status": "active", "plan": "Pro", "days_remaining": 45},
            "performance": {"window_days": 30, "views": 3100, "calls": 44, "directions": 90, "ctr": 0.051, "delta_7d": {"calls_pct": 0.25}},
            "offers": [{"id": "o_vm", "title": "Keratin Gloss @ ₹1,999", "status": "active"}],
            "customer_aggregate": {"total_unique_ytd": 610, "retention_3mo_pct": 0.61},
            "review_themes": [{"theme": "bridal_finish", "sentiment": "pos", "occurrences_30d": 14, "common_quote": "Meghna nailed my reception look"}],
            "signals": ["growing_views_7d"],
        }
        unseen_t = {
            "id": "t_unseen_comp_900", "scope": "merchant", "kind": "competitor_opened",
            "merchant_id": "m_unseen_glow_900",
            "payload": {"competitor_name": "Luxe Cutz", "distance_km": 0.9, "their_offer": "Haircut @ ₹149", "opened_date": "2026-04-20"},
            "urgency": 2, "suppression_key": "unseen:comp:900", "expires_at": "2026-06-01T00:00:00Z",
        }
        out_u = bot.compose(unseen_cat, unseen_m, unseen_t, None)
        self.assertIn("Luxe Cutz", out_u["body"])
        self.assertIn("0.9 km", out_u["body"])
        self.assertIn("Meghna nailed my reception look", out_u["body"])
        self.assertIn("Keratin Gloss @ ₹1,999", out_u["body"])
        ok_u, issues_u, _ = MessageValidator.validate(out_u, unseen_cat, unseen_m, unseen_t, None, strict_grounding=True)
        self.assertTrue(ok_u, f"Unseen merchant failed grounding: {issues_u} | {out_u['body']}")


if __name__ == "__main__":
    unittest.main()
