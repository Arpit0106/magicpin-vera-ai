from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.services.category_intelligence import CategoryIntelligence
from app.services.context_intelligence import ContextIntelligence
from app.services.conversation_manager import conversation_manager
from app.services.message_validator import MessageValidator
from app.storage.context_store import store
from app.utils.llm_client import llm_client
from app.utils.suppression_manager import parse_iso_utc, suppression_manager

AUTO_REPLY_PATTERNS = [
    r"thank you for contacting",
    r"thanks for reaching out",
    r"will respond shortly",
    r"will get back to you",
    r"automated assistant",
    r"automated message",
    r"auto[\s-]?reply",
    r"canned reply",
    r"currently closed",
    r"office is closed",
    r"out of office",
    r"away right now",
    r"jaankari ke liye.*shukriya",
    r"madad ke liye.*shukriya",
    r"team tak pahuncha",
]

HOSTILE_PATTERNS = [
    r"\bstop messaging\b",
    r"\buseless spam\b",
    r"\bfuck off\b",
    r"\bdon'?t message\b",
    r"\bstop text(?:ing)?\b",
    r"\bstop send(?:ing)?\b",
    r"\bremove my number\b",
    r"\bunsubscribe\b",
    r"\bbothering me\b",
    r"\bband karo\b",
    r"\bmat bhejo\b",
    r"\bstop calling\b",
    r"\bharass(?:ing|ment)?\b",
]

NEGATIVE_PATTERNS = [
    r"^\s*no\s*[.!]?\s*$",
    r"^\s*stop\s*[.!]?\s*$",
    r"\bnot interested\b",
    r"\bno thanks\b",
    r"\bno thank you\b",
    r"\bnahi chahiye\b",
    r"\bnahi karna\b",
    r"\bcancel\b",
]

WAIT_TOMORROW_PATTERNS = [
    r"\btomorrow\b",
    r"\bnext week\b",
    r"\bkal\b",
    r"\bagle hafte\b",
]

WAIT_SHORT_PATTERNS = [
    r"\bnot now\b",
    r"\bbusy\b",
    r"\blater\b",
    r"\bcall later\b",
    r"\bbaad mein\b",
    r"\babhi nahi\b",
    r"\bgive me (?:some|a bit of) time\b",
]

CONFIRM_PATTERNS = [
    r"^\s*confirm(?:ed)?\s*[.!]?\s*$",
    r"\bplease confirm\b",
    r"\bconfirm to (?:send|publish|dispatch)\b",
    r"\bgo ahead and send\b",
    r"\bpublish it\b",
    r"\bdispatch it\b",
]

POSITIVE_INTENT_PATTERNS = [
    r"\blet'?s do it\b",
    r"\blets do it\b",
    r"\bgo ahead\b",
    r"\bwhat'?s next\b",
    r"\bwhats next\b",
    r"\bsend (?:me )?(?:the )?abstract\b",
    r"\bdraft (?:the )?(?:patient|post|whatsapp)\b",
    r"\bi want to join\b",
    r"\bjudrna hai\b",
    r"\bkar do\b",
    r"\bbhej(?:o| do)\b",
    r"\byes\b",
    r"\bhaan\b",
    r"\bok(?:ay)?\s+(?:let'?s|please|sure|go)\b",
    r"\bsure\b",
    r"^\s*ok(?:ay)?\s*[.!]?\s*$",
    r"\bsounds good\b",
]

HUMAN_HANDOFF_PATTERNS = [
    r"\btalk to (?:a )?(?:human|person|agent|manager|support|someone)\b",
    r"\bcall me\b",
    r"\bcustomer care\b",
    r"\bsupport team\b",
    r"\bmanager se baat\b",
]

OUT_OF_SCOPE_PATTERNS = [
    r"\bgst\b",
    r"\bincome tax\b",
    r"\btax filing\b",
    r"\bpayroll\b",
    r"\bloan\b",
    r"\bhire staff\b",
    r"\baccounting\b",
    r"\bweather forecast\b",
    r"\bcricket score\b",
]

PRICE_OBJECTION_PATTERNS = [
    r"\btoo expensive\b",
    r"\bcostly\b",
    r"\bmahanga\b",
    r"\btoo high\b",
    r"\bprice is high\b",
    r"\bbudget\b",
    r"\bdiscount\b",
]

MAYBE_PATTERNS = [
    r"\bmaybe\b",
    r"\bnot sure\b",
    r"\blet me think\b",
    r"\bsoch ke\b",
    r"\bdekhna padega\b",
]

ACK_CLOSE_PATTERNS = [
    r"^\s*(?:thanks|thank you|thx|shukriya|great thanks|got it|cool thanks|done)\s*[.!]?\s*$",
]

VALID_REPLY_ACTIONS = frozenset({"send", "wait", "end"})


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower().strip())


def _is_irrelevant(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return True
    # Only punctuation / emojis / single random character
    alnum = re.sub(r"[^a-zA-Z0-9\u0900-\u097F]", "", stripped)
    return len(alnum) <= 1 and stripped.lower() not in {"1", "2", "3"}


class ReplyEngine:
    """Hybrid deterministic + LLM multi-turn conversation engine."""

    REPLY_SYSTEM_PROMPT = """You are the reply engine for "Vera", magicpin's merchant AI assistant.
Respond to the user's latest WhatsApp turn using ONLY verified facts from the provided context.

Return ONLY valid JSON:
{
  "action": "send" | "wait" | "end",
  "body": "Reply text (required when action is send). ZERO URLs/links. Concise and direct.",
  "cta": "open_ended" | "binary_yes_no" | "binary_confirm_cancel" | "multi_choice_slot" | "none",
  "wait_seconds": null or integer (only when action is wait),
  "rationale": "One concise sentence explaining this turn decision."
}

CRITICAL RULES:
1. If user commits ("yes", "let's do it", "go ahead", "send abstract", "what's next"), immediately switch to ACTION mode with a concrete draft + CONFIRM step. NEVER ask qualifying questions ("would you", "do you", "can you tell").
2. If user is hostile or opts out, return action="end".
3. If user asks an out-of-scope question (e.g., GST filing, loans), politely decline and redirect back to the active topic.
4. NEVER fabricate numbers, prices, offers, or URLs. ZERO URLs allowed.
5. Never repeat a previous Vera message verbatim.
6. Match category tone and language preference."""

    @staticmethod
    def _ensure_non_duplicate(body: str, sent_bodies: List[str], alt_suffix: str) -> str:
        norm_new = _normalize(body)
        if any(_normalize(prev) == norm_new for prev in sent_bodies):
            return f"{body} {alt_suffix}".strip()
        return body

    @staticmethod
    def _build_action_draft(
        category: Optional[Dict[str, Any]],
        merchant: Optional[Dict[str, Any]],
        trigger: Optional[Dict[str, Any]],
        customer: Optional[Dict[str, Any]],
        message_lower: str,
    ) -> str:
        m_name = ((merchant or {}).get("identity") or {}).get("name", "your business")
        cat_slug = (category or {}).get("slug") or (merchant or {}).get("category_slug") or "general"
        offers = [o.get("title") for o in ((merchant or {}).get("offers") or []) if o.get("status") == "active" and o.get("title")]
        offer_bit = f" highlighting {offers[0]}" if offers else ""
        t_kind = (trigger or {}).get("kind", "")
        digest = ContextIntelligence.resolve_digest_item(category or {}, trigger or {}) if (category and trigger) else None

        if "abstract" in message_lower or t_kind == "research_digest":
            src = (digest or {}).get("source", "the latest digest")
            title = (digest or {}).get("title", "the clinical summary")
            return (
                f"Done — pulling the 2-min abstract for \"{title}\" ({src}) now. "
                f"Here's the ready patient-ed WhatsApp draft for {m_name}:\n"
                f"\"Quick update from {m_name}: new evidence shows timely preventive checkups make a measurable difference for high-risk adults. Reply here to book a quick check.\"\n"
                f"Reply CONFIRM to send or schedule it as a Google post."
            )
        if cat_slug == "dentists":
            return (
                f"Done — I'm drafting your patient WhatsApp and Google post for {m_name}{offer_bit} right now. "
                f"Reply CONFIRM to send it."
            )
        if cat_slug == "pharmacies":
            return (
                f"Done — preparing the customer notification and pickup checklist for {m_name}{offer_bit}. "
                f"Reply CONFIRM to dispatch."
            )
        if cat_slug == "restaurants":
            return (
                f"Done — drafting your promo copy and GBP post for {m_name}{offer_bit}. "
                f"Reply CONFIRM to publish."
            )
        if cat_slug == "gyms":
            return (
                f"Done — drafting your member WhatsApp and GBP update for {m_name}{offer_bit}. "
                f"Reply CONFIRM to send."
            )
        if cat_slug == "salons":
            return (
                f"Done — drafting your client WhatsApp and GBP post for {m_name}{offer_bit}. "
                f"Reply CONFIRM to publish."
            )
        return (
            f"Done — drafting your ready-to-send message and GBP update for {m_name}{offer_bit}. "
            f"Reply CONFIRM to send."
        )

    @staticmethod
    def _topic_label(trigger: Optional[Dict[str, Any]], conv: Dict[str, Any]) -> str:
        if trigger and trigger.get("kind"):
            return str(trigger["kind"]).replace("_", " ")
        if conv.get("active_topic"):
            return str(conv["active_topic"]).replace("_", " ")
        return "your business update"

    @staticmethod
    def process_reply(
        conversation_id: str,
        merchant_id: str,
        customer_id: Optional[str],
        from_role: str,
        message: str,
        turn_number: int = 1,
        received_at: Optional[str] = None,
        timeout: float = 8.0,
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        now_dt = parse_iso_utc(received_at) or datetime.now(timezone.utc)
        conv = conversation_manager.get_or_create_conversation(
            conversation_id=conversation_id,
            merchant_id=merchant_id,
            customer_id=customer_id,
        )
        effective_mid = merchant_id or conv.get("merchant_id") or ""
        effective_cid = customer_id or conv.get("customer_id")
        msg_raw = (message or "").strip()
        msg_lower = _normalize(msg_raw)
        sent_bodies = conv.get("sent_bodies", [])

        # Look up contexts (including trigger!)
        merchant = store.get("merchant", effective_mid) if effective_mid else None
        category_slug = (merchant or {}).get("category_slug") or (merchant or {}).get("category") or ""
        category = store.get("category", category_slug) if category_slug else None
        customer = store.get("customer", effective_cid) if effective_cid else None
        trigger = store.get("trigger", conv["trigger_id"]) if conv.get("trigger_id") else None
        topic = ReplyEngine._topic_label(trigger, conv)

        # 0. Already ended conversation -> stay closed
        if conv.get("state") == "ended" or suppression_manager.is_conversation_ended(conversation_id):
            return {
                "action": "end",
                "rationale": "Conversation is already closed; honoring prior opt-out/exit.",
            }

        # 1. Hostile / Opt-out check (highest priority hard constraint!)
        if any(re.search(pat, msg_lower) for pat in HOSTILE_PATTERNS):
            conversation_manager.add_message(conversation_id, from_role, msg_raw)
            conversation_manager.update_state(conversation_id, "ended")
            suppression_manager.end_conversation(conversation_id)
            if effective_mid and from_role == "merchant":
                suppression_manager.opt_out_merchant(effective_mid, now=parse_iso_utc(received_at), days=30)
            return {
                "action": "end",
                "rationale": "Merchant expressed hostility or opted out; closing conversation and suppressing future outreach for 30 days.",
            }

        # 2. Auto-reply detection (pattern OR repeated identical normalized message)
        prev_user_msgs = [
            _normalize(t["message"])
            for t in conv.get("history", [])
            if t["role"] == from_role
        ]
        is_pattern_auto = any(re.search(pat, msg_lower) for pat in AUTO_REPLY_PATTERNS)
        is_short_command = len(msg_lower) < 15 or any(
            re.search(pat, msg_lower) for pat in CONFIRM_PATTERNS + NEGATIVE_PATTERNS + POSITIVE_INTENT_PATTERNS
        )
        is_repeat_auto = (
            bool(msg_lower)
            and not is_short_command
            and len(prev_user_msgs) >= 1
            and prev_user_msgs[-1] == msg_lower
        )
        if is_pattern_auto or is_repeat_auto:
            conversation_manager.add_message(conversation_id, from_role, msg_raw)
            auto_scope_key = f"customer:{effective_cid}" if (from_role == "customer" and effective_cid) else effective_mid
            auto_count = conversation_manager.increment_auto_reply(auto_scope_key)
            if auto_count == 1:
                body = "Looks like an auto-reply. When the owner sees this, just reply to let us know."
                body = ReplyEngine._ensure_non_duplicate(body, sent_bodies, "Thanks!")
                conversation_manager.add_message(conversation_id, "vera", body, cta="binary_yes_no")
                return {
                    "action": "send",
                    "body": body,
                    "cta": "binary_yes_no",
                    "rationale": "Detected first auto-reply; prompting owner once to take over.",
                }
            if auto_count == 2:
                conversation_manager.update_state(conversation_id, "waiting")
                if from_role == "merchant" and effective_mid:
                    suppression_manager.set_merchant_wait(effective_mid, 14400, now=now_dt)
                return {
                    "action": "wait",
                    "wait_seconds": 14400,
                    "rationale": "Second consecutive auto-reply detected; backing off 4 hours before retrying.",
                }
            conversation_manager.update_state(conversation_id, "ended")
            suppression_manager.end_conversation(conversation_id)
            conversation_manager.reset_auto_reply(auto_scope_key)
            return {
                "action": "end",
                "rationale": "Three or more consecutive auto-replies received; gracefully closing conversation.",
            }

        # Real human reply resets auto-reply counter and clears wait
        auto_scope_key = f"customer:{effective_cid}" if (from_role == "customer" and effective_cid) else effective_mid
        conversation_manager.reset_auto_reply(auto_scope_key)
        if from_role == "merchant" and effective_mid:
            suppression_manager.clear_merchant_wait(effective_mid)

        # Record incoming message
        conversation_manager.add_message(conversation_id, from_role, msg_raw)

        # 3. Simple thank-you/ack after confirmation -> close gracefully (no circular loop)
        if conv.get("confirmation_sent") and any(re.search(pat, msg_lower) for pat in ACK_CLOSE_PATTERNS):
            conversation_manager.update_state(conversation_id, "ended")
            return {
                "action": "end",
                "rationale": "Action already confirmed and merchant thanked; closing cleanly to avoid repetition.",
            }

        # 4. Negative / Not interested / changing mind after confirmation
        if any(re.search(pat, msg_lower) for pat in NEGATIVE_PATTERNS):
            conversation_manager.update_state(conversation_id, "ended")
            suppression_manager.end_conversation(conversation_id)
            if conv.get("confirmation_sent"):
                return {
                    "action": "end",
                    "rationale": "User changed their mind after confirmation; cancelled queued draft and closed cleanly.",
                }
            return {
                "action": "end",
                "rationale": "User declined / not interested; respecting negative intent and closing cleanly.",
            }

        # 5. Not now / busy / postpone
        if any(re.search(pat, msg_lower) for pat in WAIT_TOMORROW_PATTERNS):
            conversation_manager.update_state(conversation_id, "waiting")
            if effective_mid:
                suppression_manager.set_merchant_wait(effective_mid, 86400, now=parse_iso_utc(received_at))
            return {
                "action": "wait",
                "wait_seconds": 86400,
                "rationale": "User asked to revisit tomorrow/next week; backing off 24 hours.",
            }
        if any(re.search(pat, msg_lower) for pat in WAIT_SHORT_PATTERNS):
            conversation_manager.update_state(conversation_id, "waiting")
            if effective_mid:
                suppression_manager.set_merchant_wait(effective_mid, 7200, now=parse_iso_utc(received_at))
            return {
                "action": "wait",
                "wait_seconds": 7200,
                "rationale": "User is busy right now; backing off 2 hours.",
            }

        # 6. Human assistance request
        if any(re.search(pat, msg_lower) for pat in HUMAN_HANDOFF_PATTERNS):
            m_name = ((merchant or {}).get("identity") or {}).get("name", "your account")
            body = (
                f"Got it — flagging a specialist callback for {m_name} right away. "
                f"They will follow up directly on this chat regarding {topic}."
            )
            body = ReplyEngine._ensure_non_duplicate(body, sent_bodies, "Thank you for flagging.")
            conversation_manager.add_message(conversation_id, "vera", body, cta="none")
            conversation_manager.update_state(conversation_id, "waiting")
            return {
                "action": "send",
                "body": body,
                "cta": "none",
                "rationale": "User requested human assistance; acknowledged and routed for callback.",
            }

        # 7. Out-of-scope curveball
        if any(re.search(pat, msg_lower) for pat in OUT_OF_SCOPE_PATTERNS):
            body = (
                f"That's outside what I can handle directly — best left to your CA or specialist. "
                f"Coming back to {topic}: reply YES when you're ready for the drafted next step."
            )
            body = ReplyEngine._ensure_non_duplicate(body, sent_bodies, "Happy to keep that ready.")
            conversation_manager.add_message(conversation_id, "vera", body, cta="binary_yes_no")
            return {
                "action": "send",
                "body": body,
                "cta": "binary_yes_no",
                "rationale": "Politely declined out-of-scope request and redirected back to the active topic.",
            }

        # 8. CONFIRM execution (do not ask for confirmation again!)
        if any(re.search(pat, msg_lower) for pat in CONFIRM_PATTERNS):
            m_name = ((merchant or {}).get("identity") or {}).get("name", "your business")
            if conv.get("confirmation_sent"):
                body = f"Already locked in for {m_name} — no further confirmation needed. I'll share the performance update once it's live."
                cta = "none"
                conversation_manager.update_state(conversation_id, "ended")
                rationale = "Avoided duplicate confirmation request; confirmed action is already queued."
            else:
                body = f"Confirmed and queued for {m_name} — your draft is set for execution. I'll update you right here once it goes live."
                cta = "none"
                conversation_manager.mark_confirmation_sent(conversation_id)
                rationale = "Merchant confirmed; executing queued action without re-asking."
            body = ReplyEngine._ensure_non_duplicate(body, sent_bodies, "All set.")
            conversation_manager.add_message(conversation_id, "vera", body, cta=cta)
            return {"action": "send", "body": body, "cta": cta, "rationale": rationale}

        # 9. Positive commitment / intent transition -> immediate ACTION mode!
        if any(re.search(pat, msg_lower) for pat in POSITIVE_INTENT_PATTERNS):
            body = ReplyEngine._build_action_draft(category, merchant, trigger, customer, msg_lower)
            body = ReplyEngine._ensure_non_duplicate(body, sent_bodies, "Ready whenever you reply CONFIRM.")
            conversation_manager.add_message(conversation_id, "vera", body, cta="binary_confirm_cancel")
            conversation_manager.update_state(conversation_id, "action")
            return {
                "action": "send",
                "body": body,
                "cta": "binary_confirm_cancel",
                "rationale": "Merchant showed clear commitment; immediately transitioned to action mode with a concrete draft and CONFIRM step.",
            }

        # 10. Price / "too expensive" objection
        if any(re.search(pat, msg_lower) for pat in PRICE_OBJECTION_PATTERNS):
            perf = (merchant or {}).get("performance") or {}
            offers = [o.get("title") for o in ((merchant or {}).get("offers") or []) if o.get("status") == "active" and o.get("title")]
            if perf.get("views") is not None and perf.get("calls") is not None:
                val_line = f"Over the last 30 days your profile logged {perf['views']} views and {perf['calls']} calls."
            else:
                val_line = "We can focus strictly on zero-extra-cost profile and WhatsApp actions first."
            offer_line = f" You can also start with your existing offer ({offers[0]}) with no new discount." if offers else ""
            body = f"Fair point. {val_line}{offer_line} Reply YES if you'd like the zero-cost option drafted first."
            body = ReplyEngine._ensure_non_duplicate(body, sent_bodies, "No pressure either way.")
            conversation_manager.add_message(conversation_id, "vera", body, cta="binary_yes_no")
            return {
                "action": "send",
                "body": body,
                "cta": "binary_yes_no",
                "rationale": "Addressed price objection with real merchant metrics and a zero-extra-cost path.",
            }

        # 11. Maybe / hesitation
        if any(re.search(pat, msg_lower) for pat in MAYBE_PATTERNS):
            body = f"No rush at all. I'll keep the {topic} draft ready — reply YES whenever you want to preview it, or LATER and I'll check back next week."
            body = ReplyEngine._ensure_non_duplicate(body, sent_bodies, "Happy to hold it.")
            conversation_manager.add_message(conversation_id, "vera", body, cta="binary_yes_no")
            return {
                "action": "send",
                "body": body,
                "cta": "binary_yes_no",
                "rationale": "Low-pressure response honoring hesitation while keeping the next step effortless.",
            }

        # 12. Irrelevant / gibberish message
        if _is_irrelevant(msg_raw):
            body = f"Didn't quite catch that — reply YES if you'd like me to proceed with {topic}, or STOP to pause messages."
            body = ReplyEngine._ensure_non_duplicate(body, sent_bodies, "Let me know either way.")
            conversation_manager.add_message(conversation_id, "vera", body, cta="binary_yes_no")
            return {
                "action": "send",
                "body": body,
                "cta": "binary_yes_no",
                "rationale": "Clarified ambiguous/empty reply with a single low-friction choice.",
            }

        # 13. Ambiguous / detailed question -> LLM with full grounded context + validation
        if use_llm and llm_client.is_llm_enabled() and merchant and category and timeout >= 2.0:
            facts = ContextIntelligence.build_fact_sheet(category, merchant, trigger or {"kind": topic}, customer)
            profile = CategoryIntelligence.get_profile(facts["category_slug"])
            history_text = conversation_manager.get_history_text(conversation_id)
            user_prompt = json.dumps(
                {
                    "category_slug": facts["category_slug"],
                    "category_tone": profile.tone,
                    "taboos": facts["taboos"],
                    "language_mode": facts["language_mode"],
                    "merchant_name": facts["merchant_name"],
                    "performance_30d": facts["performance"],
                    "active_offers": [o.get("title") for o in facts["active_offers"] if o.get("title")],
                    "active_trigger": trigger,
                    "resolved_digest_item": facts["digest_item"],
                    "conversation_history": history_text,
                    "latest_message": msg_raw,
                },
                ensure_ascii=False,
                indent=2,
            )
            messages = [
                {"role": "system", "content": ReplyEngine.REPLY_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            raw = llm_client.complete(messages, temperature=0.0, max_tokens=350, timeout=timeout, json_mode=True)
            if raw:
                try:
                    match = re.search(r"\{[\s\S]*\}", raw)
                    parsed = json.loads(match.group()) if match else json.loads(raw)
                    action = str(parsed.get("action", "send")).lower()
                    if action not in VALID_REPLY_ACTIONS:
                        action = "send"
                    rationale = str(parsed.get("rationale") or "Context-grounded reply.")
                    if action == "end":
                        conversation_manager.update_state(conversation_id, "ended")
                        suppression_manager.end_conversation(conversation_id)
                        return {"action": "end", "rationale": rationale}
                    if action == "wait":
                        wait_s = int(parsed.get("wait_seconds") or 7200)
                        conversation_manager.update_state(conversation_id, "waiting")
                        if effective_mid:
                            suppression_manager.set_merchant_wait(effective_mid, wait_s, now=parse_iso_utc(received_at))
                        return {"action": "wait", "wait_seconds": wait_s, "rationale": rationale}
                    body = MessageValidator.sanitize_body(str(parsed.get("body") or ""))
                    cta = MessageValidator.normalize_cta(parsed.get("cta"), "binary_yes_no")
                    if body:
                        # Validate against taboos/anti-repetition
                        is_ok, _, sanitized = MessageValidator.validate(
                            {"body": body, "cta": cta, "send_as": "vera", "suppression_key": "reply", "rationale": rationale},
                            category=category,
                            merchant=merchant,
                            trigger=trigger or {"kind": topic},
                            customer=customer,
                            previous_bodies=sent_bodies,
                            strict_grounding=False,
                        )
                        if is_ok:
                            conversation_manager.add_message(conversation_id, "vera", sanitized["body"], cta=sanitized["cta"])
                            if "confirm" in sanitized["body"].lower():
                                conversation_manager.update_state(conversation_id, "action")
                            return {
                                "action": "send",
                                "body": sanitized["body"],
                                "cta": sanitized["cta"],
                                "rationale": rationale,
                            }
                except Exception:
                    pass

        # 14. Grounded deterministic fallback for questions/details
        m_name = ((merchant or {}).get("identity") or {}).get("name", "your business")
        perf = (merchant or {}).get("performance") or {}
        offers = [o.get("title") for o in ((merchant or {}).get("offers") or []) if o.get("status") == "active" and o.get("title")]
        detail_bits = []
        if perf.get("views") is not None and perf.get("calls") is not None:
            detail_bits.append(f"current 30d baseline is {perf['views']} views and {perf['calls']} calls")
        if offers:
            detail_bits.append(f"active offer is {offers[0]}")
        details = f" For {m_name}, " + "; ".join(detail_bits) + "." if detail_bits else ""
        body = f"Good question.{details} Reply YES and I'll prepare the exact draft for {topic} so you can review it before anything goes live."
        body = ReplyEngine._ensure_non_duplicate(body, sent_bodies, "Ready when you are.")
        conversation_manager.add_message(conversation_id, "vera", body, cta="binary_yes_no")
        return {
            "action": "send",
            "body": body,
            "cta": "binary_yes_no",
            "rationale": "Grounded context reply answering detail question with a low-friction next step.",
        }
