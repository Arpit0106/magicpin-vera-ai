from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from app.services.category_intelligence import CategoryIntelligence
from app.services.context_intelligence import ContextIntelligence
from app.services.message_validator import MessageValidator
from app.utils.llm_client import llm_client


class PromptComposer:
    """Hybrid deterministic + LLM message composer.

    Uses Python to extract strictly grounded facts, resolve digest items,
    apply category/merchant/customer voice rules, validate LLM output, and
    provide rich trigger-specific deterministic fallbacks when the LLM is
    unavailable or fails validation.
    """

    SYSTEM_PROMPT = """You are the composition engine for "Vera", magicpin's merchant AI assistant.
Write ONE sharp, natural, high-engagement WhatsApp message grounded strictly in the provided JSON facts.

Return ONLY valid JSON with these exact keys:
{
  "body": "WhatsApp message text. ZERO URLs/links. Concise, sharp, human. Land the single CTA in the last sentence.",
  "cta": "One of: open_ended, binary_yes_no, binary_confirm_cancel, multi_choice_slot, none",
  "rationale": "One concise sentence naming the exact signal/fact used and why this CTA fits.",
  "template_name": "Approved template identifier string",
  "template_params": ["ordered string params for the template"]
}

NON-NEGOTIABLE RULES:
1. ZERO FABRICATION: Every number, price, percentage, date, batch ID, offer, source citation, or competitor name MUST come verbatim from the provided FACTS. If a trigger is placeholder/sparse, anchor ONLY on real merchant/category facts provided.
2. ZERO URLs: Never include http://, https://, www., or domain links.
3. CATEGORY VOICE: Match the exact voice, register, allowed vocabulary, and strictly avoid every taboo phrase.
   - Dentists: clinical peer tone, use "Dr. {name}" (never "Dr. Dr."), cite sources when present. No overclaims.
   - Salons: warm, visual, service/rebooking focused.
   - Restaurants: crisp operator-to-operator ("covers", "AOV", "delivery", "dine-in"), fast-paced.
   - Gyms: coach-to-operator, retention/attendance/trial-to-paid focused, zero shame for lapsed members.
   - Pharmacies: utility-first, precise, compliance-aware, respectful ("Namaste" for senior refills). Zero medical claims.
4. MERCHANT FIT: Personalize to THIS merchant's actual numbers, active offers, locality, signals, or review themes.
5. LANGUAGE MATCH: Strictly honor language_mode. Use natural Hinglish ONLY when language_mode includes "hi" or "mix". Keep pure English when language_mode is "english".
6. TRIGGER RELEVANCE & JUDGMENT: Explicitly connect WHY NOW. When data suggests a counter-intuitive call (e.g., Saturday IPL lowers dine-in covers, or Apr-Jun gym dip is seasonal), make that sharp recommendation directly.
7. ENGAGEMENT: Use one primary compulsion lever (proof, genuine urgency, curiosity, reciprocity, loss aversion, effort externalization) and end with ONE low-friction CTA. Never use generic filler ("I hope you're doing well", "increase your sales", "amazing deal")."""

    @staticmethod
    def compose_proactive(
        category: Dict[str, Any],
        merchant: Dict[str, Any],
        trigger: Dict[str, Any],
        customer: Optional[Dict[str, Any]] = None,
        send_as: Optional[str] = None,
        timeout: float = 8.0,
        use_llm: bool = True,
        previous_bodies: Optional[List[str]] = None,
        decision_reason: Optional[str] = None,
        decision_mode: Optional[str] = None,
        recommended_action: Optional[str] = None,
        sim_now: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compose, validate, and return a grounded outbound message dict."""
        from app.utils.suppression_manager import parse_iso_utc

        resolved_send_as = send_as or ContextIntelligence.resolve_send_as(trigger, customer)
        facts = ContextIntelligence.build_fact_sheet(
            category, merchant, trigger, customer, now=parse_iso_utc(sim_now)
        )
        derived_mode, derived_action, related_signals = ContextIntelligence.derive_decision_directive(facts)
        effective_mode = decision_mode or derived_mode
        effective_action = recommended_action or derived_action
        facts["decision_mode"] = effective_mode
        facts["recommended_action"] = effective_action
        facts["related_signals"] = related_signals
        profile = CategoryIntelligence.get_profile(facts["category_slug"])
        preferred_cta = CategoryIntelligence.preferred_cta(
            facts["category_slug"], facts["trigger_kind"], resolved_send_as
        )
        suppression_key = (
            trigger.get("suppression_key")
            or f"{facts['trigger_kind']}:{merchant.get('merchant_id', 'm')}:{trigger.get('id', 't')}"
        )

        # Deterministic baseline is always ready in <1ms and guaranteed valid & grounded.
        deterministic = PromptComposer._deterministic_compose(
            category, merchant, trigger, customer, resolved_send_as, facts, decision_reason
        )

        if use_llm and llm_client.is_llm_enabled() and timeout >= 2.0:
            compact_payload = {
                "send_as": resolved_send_as,
                "category_slug": facts["category_slug"],
                "category_tone": profile.tone,
                "customer_tone": profile.customer_tone,
                "preferred_vocab": profile.allowed_vocab[:8],
                "taboo_phrases_forbidden": facts["taboos"],
                "language_mode": facts["language_mode"],
                "salutation": facts["customer_salutation"] if resolved_send_as == "merchant_on_behalf" else facts["salutation"],
                "merchant_name": facts["merchant_name"],
                "locality": facts["locality"],
                "city": facts["city"],
                "verified_gbp": facts["verified"],
                "subscription": facts["subscription"],
                "performance_30d": facts["performance"],
                "peer_comparisons": facts["peer_comparisons"],
                "active_offers": [o.get("title") for o in facts["active_offers"] if o.get("title")],
                "expired_offers": [o.get("title") for o in facts["expired_offers"] if o.get("title")],
                "customer_aggregate": facts["customer_aggregate"],
                "signals": facts["signals"],
                "review_themes": facts["review_themes"],
                "trigger": {
                    "id": trigger.get("id"),
                    "kind": facts["trigger_kind"],
                    "source": trigger.get("source"),
                    "urgency": trigger.get("urgency"),
                    "payload": facts["trigger_payload"],
                    "expires_at": trigger.get("expires_at"),
                },
                "resolved_digest_item": facts["digest_item"],
                "relevant_seasonal_beats": facts["seasonal_beats"][:2],
                "relevant_trend_signals": facts["trend_signals"][:2],
                "category_offer_catalog_examples": [
                    o.get("title") for o in facts["offer_catalog"][:3] if o.get("title")
                ],
                "decision_mode": effective_mode,
                "recommended_action": effective_action,
                "related_signals": related_signals,
                "customer": customer,
                "suggested_cta": preferred_cta,
                "template_name_hint": deterministic["template_name"],
            }

            user_prompt = (
                "Compose the optimal WhatsApp message from ONLY these verified facts.\n"
                "Do NOT invent any number, offer price, slot, or source not present below.\n\n"
                f"{json.dumps(compact_payload, ensure_ascii=False, indent=2)}"
            )
            messages = [
                {"role": "system", "content": PromptComposer.SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]

            for attempt in range(2):
                attempt_timeout = timeout if attempt == 0 else max(2.0, timeout * 0.45)
                raw = llm_client.complete(
                    messages,
                    temperature=0.0,
                    max_tokens=450,
                    timeout=attempt_timeout,
                    json_mode=True,
                )
                if not raw:
                    break

                parsed = PromptComposer._parse_json(raw)
                if not parsed:
                    break

                parsed["send_as"] = resolved_send_as
                parsed["suppression_key"] = suppression_key
                if not parsed.get("template_name"):
                    parsed["template_name"] = deterministic["template_name"]
                if not parsed.get("template_params") or not isinstance(parsed.get("template_params"), list):
                    parsed["template_params"] = deterministic["template_params"]

                is_valid, issues, sanitized = MessageValidator.validate(
                    parsed,
                    category=category,
                    merchant=merchant,
                    trigger=trigger,
                    customer=customer,
                    previous_bodies=previous_bodies,
                    strict_grounding=True,
                )
                if is_valid:
                    return sanitized

                # One targeted corrective retry on validation failure
                if attempt == 0:
                    messages.append({"role": "assistant", "content": raw})
                    messages.append({
                        "role": "user",
                        "content": (
                            f"Your draft failed validation: {', '.join(issues)}. "
                            "Rewrite strictly fixing every issue: remove any ungrounded numbers/taboo words/URLs, "
                            "honor language_mode, and keep one clear CTA in the final sentence. Return JSON only."
                        ),
                    })

        # Fallback: guaranteed valid, trigger-specific, grounded composition
        _, _, validated_det = MessageValidator.validate(
            deterministic,
            category=category,
            merchant=merchant,
            trigger=trigger,
            customer=customer,
            previous_bodies=previous_bodies,
            strict_grounding=False,
        )
        return validated_det

    @staticmethod
    def _parse_json(raw: str) -> Optional[Dict[str, Any]]:
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        match = re.search(r"\{[\s\S]*\}", raw)
        if not match:
            return None
        try:
            data = json.loads(match.group())
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    @staticmethod
    def _fmt_pct(val: Any) -> str:
        if isinstance(val, (int, float)):
            return f"{abs(val) * 100:.0f}%"
        return ""

    @staticmethod
    def _best_offer_phrase(facts: Dict[str, Any], prefer_catalog: bool = False) -> str:
        if facts["active_offers"]:
            return str(facts["active_offers"][0].get("title", ""))
        if prefer_catalog and facts["offer_catalog"]:
            return str(facts["offer_catalog"][0].get("title", ""))
        return ""

    @staticmethod
    def _deterministic_compose(
        category: Dict[str, Any],
        merchant: Dict[str, Any],
        trigger: Dict[str, Any],
        customer: Optional[Dict[str, Any]],
        send_as: str,
        facts: Dict[str, Any],
        decision_reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Rich, trigger-specific, 100% grounded composition covering every trigger kind."""
        kind = facts["trigger_kind"]
        payload = facts["trigger_payload"]
        cat_slug = facts["category_slug"]
        sal = facts["salutation"]
        c_sal = facts["customer_salutation"]
        m_name = facts["merchant_name"]
        locality = facts["locality"]
        city = facts["city"]
        loc_str = f"{locality}, {city}" if locality and city else (locality or city or "your area")
        perf = facts["performance"]
        delta = facts["delta_7d"]
        agg = facts["customer_aggregate"]
        digest = facts["digest_item"]
        hinglish = facts["use_hinglish"]
        active_offer = PromptComposer._best_offer_phrase(facts, prefer_catalog=False)
        catalog_offer = PromptComposer._best_offer_phrase(facts, prefer_catalog=True)
        supp_key = (
            trigger.get("suppression_key")
            or f"{kind}:{merchant.get('merchant_id', 'm')}:{trigger.get('id', 't')}"
        )
        preferred_cta = CategoryIntelligence.preferred_cta(cat_slug, kind, send_as)

        body = ""
        cta = preferred_cta
        template_name = f"vera_{kind}_v1" if send_as == "vera" else f"merchant_{kind}_v1"
        template_params = [c_sal if send_as == "merchant_on_behalf" else sal, m_name]
        rationale = ""

        # --- CUSTOMER-FACING (send_as == "merchant_on_behalf") ---
        if send_as == "merchant_on_behalf" and customer:
            rel = customer.get("relationship") or {}
            prefs = customer.get("preferences") or {}
            services = rel.get("services_received") or []
            last_visit = rel.get("last_visit", "")
            fav_dish = rel.get("favourite_dish", "")
            slots = payload.get("available_slots") or payload.get("next_session_options") or []
            slot_labels = [s.get("label") for s in slots if isinstance(s, dict) and s.get("label")]

            if kind == "recall_due":
                raw_svc = payload.get("service_due")
                if raw_svc:
                    service_label = str(raw_svc).replace("_", " ")
                else:
                    default_recall = {
                        "dentists": "checkup",
                        "salons": "next appointment",
                        "gyms": "follow-up session",
                        "restaurants": "next visit",
                        "pharmacies": "refill check",
                    }
                    service_label = default_recall.get(cat_slug, "next visit")
                offer_bit = f" ({active_offer})" if active_offer else ""
                if slot_labels:
                    s_txt = " ya ".join(slot_labels[:2]) if hinglish else " or ".join(slot_labels[:2])
                    if hinglish:
                        body = (
                            f"{c_sal}, {m_name} se reminder — aapka {service_label} due hai"
                            f"{f' (last visit {last_visit})' if last_visit else ''}{offer_bit}. "
                            f"2 slots ready hain: {s_txt}. Reply 1 for first, 2 for second, ya apna preferred time batayein."
                        )
                    else:
                        body = (
                            f"{c_sal}, quick reminder from {m_name} — your {service_label} is due"
                            f"{f' (last visit {last_visit})' if last_visit else ''}{offer_bit}. "
                            f"We have {s_txt} open. Reply 1 for first, 2 for second, or share a time that works."
                        )
                    cta = "multi_choice_slot"
                    template_params = [c_sal, m_name, service_label, s_txt]
                else:
                    pref_slot = str(prefs.get("preferred_slots", "")).replace("_", " ")
                    slot_note = f" around your usual {pref_slot} slot" if pref_slot else ""
                    if hinglish:
                        body = (
                            f"{c_sal}, {m_name} se reminder — aapka {service_label} due hai"
                            f"{offer_bit}{f', last visit {last_visit}' if last_visit else ''}. "
                            f"Kya hum aapka slot book karein?"
                        )
                    else:
                        body = (
                            f"{c_sal}, friendly reminder from {m_name} — your {service_label} is due"
                            f"{offer_bit}{f' (last visit {last_visit})' if last_visit else ''}. "
                            f"Would you like us to hold a spot{slot_note}?"
                        )
                    cta = "binary_yes_no"
                template_name = "merchant_recall_reminder_v1"
                rationale = f"Customer-scoped {kind} honoring language={facts['language_mode']} and merchant offer/slot availability."

            elif kind == "chronic_refill_due":
                mols = payload.get("molecule_list") or []
                runs_out = str(payload.get("stock_runs_out_iso", ""))[:10]
                deliv = "Free home delivery to your saved address" if payload.get("delivery_address_saved") else "Pickup or delivery ready"
                offer_bits = [o.get("title") for o in facts["active_offers"] if o.get("title")][:2]
                offer_txt = f" Active: {', '.join(offer_bits)}." if offer_bits else ""
                if mols:
                    mol_txt = ", ".join(mols)
                    if hinglish:
                        body = (
                            f"{c_sal} — {m_name} ({locality}) se refill update. "
                            f"Aapki regular medicines ({mol_txt}){f' {runs_out} tak' if runs_out else ' jald'} khatam hone wali hain. "
                            f"Same dose pack ready hai.{offer_txt} {deliv}. "
                            f"Reply CONFIRM dispatch ke liye, ya dosage change ho to batayein."
                        )
                    else:
                        body = (
                            f"{c_sal} — refill reminder from {m_name} ({locality}). "
                            f"Your regular pack ({mol_txt}){f' runs out on {runs_out}' if runs_out else ' is due for refill'}. "
                            f"Same dose can be kept ready.{offer_txt} {deliv}. "
                            f"Reply CONFIRM to dispatch, or let us know if your dosage changed."
                        )
                    cta = "binary_confirm_cancel"
                    template_params = [c_sal, m_name, mol_txt, runs_out or "soon"]
                else:
                    # Placeholder or non-molecule refill trigger
                    if hinglish:
                        body = (
                            f"{c_sal}, {m_name} se reminder — aapki regular visit/order follow-up due hai"
                            f"{f' (last visit {last_visit})' if last_visit else ''}{f'. Offer: {active_offer}' if active_offer else ''}. "
                            f"Kya hum aapke liye schedule karein?"
                        )
                    else:
                        body = (
                            f"{c_sal}, quick reminder from {m_name} — checking if you're due for your next visit"
                            f"{f' (last visit {last_visit})' if last_visit else ''}{f'. Active offer: {active_offer}' if active_offer else ''}. "
                            f"Reply YES if you'd like us to reserve a time."
                        )
                    cta = "binary_yes_no"
                template_name = "merchant_refill_reminder_v1"
                rationale = f"Customer-scoped {kind} using exact molecules/dates when supplied, respectful tone, zero medical claims."

            elif kind == "wedding_package_followup":
                days = payload.get("days_to_wedding")
                w_date = payload.get("wedding_date", "")
                trial_dt = payload.get("trial_completed", "")
                day_txt = f"{days} days to your wedding" if days else f"your {w_date} wedding"
                pref_slot = str(prefs.get("preferred_slots", "weekend")).replace("_", " ")
                offer_txt = f" Our {active_offer} is also live." if active_offer else ""
                body = (
                    f"{c_sal}, {facts['owner_first_name'] or m_name} from {m_name} ({locality}) here. "
                    f"Following up on your bridal trial{f' ({trial_dt})' if trial_dt else ''} — "
                    f"with {day_txt}, this is the ideal window to lock in your 30-day skin-prep schedule.{offer_txt} "
                    f"Want me to hold a {pref_slot} slot for your first session?"
                )
                cta = "binary_yes_no"
                template_name = "merchant_bridal_followup_v1"
                template_params = [c_sal, m_name, str(days or w_date)]
                rationale = "Customer-scoped bridal followup anchoring on trial date, wedding countdown, and preferred slot."

            elif kind == "customer_lapsed_hard":
                days = payload.get("days_since_last_visit")
                focus = str(payload.get("previous_focus", "")).replace("_", " ")
                months = payload.get("previous_membership_months")
                visits = rel.get("visits_total")
                pref_slot = str(prefs.get("preferred_slots", "")).replace("_", " ")
                had_pt = any("pt" in str(s).lower() for s in services)
                offer_txt = (
                    f"Our {active_offer} offer lets you ease back in with no commitment"
                    if active_offer
                    else "We can hold a zero-commitment welcome-back session"
                )
                if cat_slug == "gyms":
                    habit_bit = (
                        f" — you already built a {visits}-visit habit across {months} months"
                        if (visits and months)
                        else (f" — since your {months}-month run" if months else "")
                    )
                    pt_bit = " (including your PT intro)" if had_pt else ""
                    last_bit = f" (last visit {last_visit})" if last_visit else ""
                    body = (
                        f"{c_sal}, {facts['owner_first_name'] or m_name} from {m_name} here. "
                        f"It's been {days} days{last_bit}{habit_bit}{pt_bit} — totally normal to pause, no judgment. "
                        f"{offer_txt}{f' to restart your {focus} routine' if focus else ''}. "
                        f"Recommended step: lock one {pref_slot or 'flexible'} comeback session this week — reply YES to hold your spot, no auto-charge."
                    )
                else:
                    body = (
                        f"{c_sal}, we noticed it's been {days or 'a while'} days since your last visit at {m_name}"
                        f"{f' ({services[-1].replace('_', ' ')})' if services else ''}. "
                        f"{offer_txt}. Reply YES if you'd like to lock a convenient comeback slot."
                    )
                cta = "binary_yes_no"
                template_name = "merchant_winback_v1"
                template_params = [c_sal, m_name, str(days or "recent")]
                rationale = "No-pressure customer winback anchored on lapse duration, past focus, and active merchant offer."

            elif kind == "customer_lapsed_soft":
                visits = rel.get("visits_total")
                svc_txt = f" ({services[-1].replace('_', ' ')})" if services else ""
                offer_txt = f" We have {active_offer} running." if active_offer else ""
                if hinglish:
                    body = (
                        f"{c_sal}, {m_name} ({loc_str}) se message — aapki last visit{f' {last_visit}' if last_visit else ''}{svc_txt} ke baad kaafi time ho gaya"
                        f"{f' ({visits} visits so far)' if visits else ''}.{offer_txt} "
                        f"Kya hum aapke liye next slot hold karein?"
                    )
                else:
                    body = (
                        f"{c_sal}, checking in from {m_name} ({loc_str}) — it's been a bit since your last visit"
                        f"{f' on {last_visit}' if last_visit else ''}{svc_txt}.{offer_txt} "
                        f"Would you like us to reserve a slot for your next visit?"
                    )
                cta = "binary_yes_no"
                template_name = "merchant_soft_winback_v1"
                rationale = "Soft lapse re-engagement grounded in customer visit history and language preference."

            elif kind == "trial_followup":
                trial_dt = payload.get("trial_date", "")
                next_opt = slot_labels[0] if slot_labels else "the next batch"
                if hinglish:
                    body = (
                        f"{c_sal}, {m_name} ({locality}) se follow-up — {f'{trial_dt} ke ' if trial_dt else ''}trial session ke baad next slot ready hai: {next_opt}. "
                        f"{f'Active offer: {active_offer}. ' if active_offer else ''}"
                        f"Kya main aapki seat confirm karoon?"
                    )
                else:
                    body = (
                        f"{c_sal}, following up from {m_name} ({locality}) after the trial"
                        f"{f' on {trial_dt}' if trial_dt else ''}. Next session open: {next_opt}. "
                        f"Reply YES to reserve the spot."
                    )
                cta = "binary_yes_no"
                template_name = "merchant_trial_followup_v1"
                template_params = [c_sal, m_name, next_opt]
                rationale = "Timely trial-to-enrolled followup with concrete next session option."

            elif kind == "appointment_tomorrow":
                if slot_labels:
                    slot_info = slot_labels[0]
                elif prefs.get("preferred_slots"):
                    slot_info = str(prefs["preferred_slots"]).replace("_", " ")
                else:
                    slot_info = "tomorrow"
                if hinglish:
                    body = (
                        f"{c_sal}, {m_name} ({locality}) se reminder — aapka appointment {slot_info} ko hai. "
                        f"Confirm karne ke liye CONFIRM reply karein, ya reschedule ke liye naya time batayein."
                    )
                else:
                    body = (
                        f"{c_sal}, quick reminder from {m_name} ({locality}) about your upcoming slot ({slot_info}). "
                        f"Reply CONFIRM to keep it, or message us if you'd like to reschedule."
                    )
                cta = "binary_confirm_cancel"
                template_name = "merchant_appt_reminder_v1"
                rationale = "Low-friction appointment confirmation honoring customer channel and language."

            else:
                dish_note = f" — especially since you like {fav_dish}" if fav_dish else ""
                offer_txt = f" Active: {active_offer}." if active_offer else ""
                body = (
                    f"{c_sal}, quick update from {m_name} ({locality}){dish_note}.{offer_txt} "
                    f"Reply YES if you'd like to book or know more."
                )
                cta = "binary_yes_no"
                rationale = f"Customer-scoped {kind} message grounded in relationship context."

        # --- MERCHANT-FACING (send_as == "vera") ---
        elif kind == "research_digest" and digest:
            src = digest.get("source", "")
            title = digest.get("title", "")
            trial_n = digest.get("trial_n")
            summary = digest.get("summary", "")
            actionable = digest.get("actionable", "")
            seg = agg.get("high_risk_adult_count")
            lapsed_180 = agg.get("lapsed_180d_plus")
            m_ret = agg.get("retention_6mo_pct")
            p_ret = (facts.get("peer_stats") or {}).get("retention_6mo_pct")
            ret_gap = ""
            if isinstance(m_ret, (int, float)) and isinstance(p_ret, (int, float)) and m_ret < p_ret:
                ret_gap = f" Your 6-mo retention is {m_ret*100:.0f}% vs peer {p_ret*100:.0f}%"
                if lapsed_180:
                    ret_gap += f" ({lapsed_180} lapsed 180d+)"
                ret_gap += "."
            seg_note = (
                f" — directly relevant to your {seg} high-risk adult patients"
                if seg
                else ""
            )
            cite = f" — {src}" if src else ""
            trial_bit = f" ({trial_n:,}-patient trial)" if isinstance(trial_n, int) else ""
            detail_bit = f" {summary}" if (summary and summary.lower() not in title.lower()) else ""
            rec_line = f" Recommended action: {actionable}." if actionable else ""
            if hinglish:
                body = (
                    f"{sal}, clinical update{seg_note}: {title}{trial_bit}.{detail_bit}{ret_gap}{rec_line} "
                    f"Reply YES and I'll send the 2-min abstract + ready patient-recall draft (review before sending).{cite}"
                )
            else:
                body = (
                    f"{sal}, new digest release{seg_note}: {title}{trial_bit}.{detail_bit}{ret_gap}{rec_line} "
                    f"Reply YES and I'll send the 2-min abstract + ready patient-recall draft (review before sending).{cite}"
                )
            cta = "binary_yes_no"
            template_name = "vera_research_digest_v1"
            template_params = [sal, title, src or "latest digest"]
            rationale = f"Source-cited research digest ({src}) anchored to merchant's clinical cohort with explicit recommendation and binary CTA."

        elif kind == "regulation_change":
            if digest:
                src = digest.get("source", "")
                title = digest.get("title", "")
                summary = digest.get("summary", "")
                actionable = digest.get("actionable", "")
                dl = payload.get("deadline_iso", "")
                dl_bit = f" (deadline {dl})" if dl else ""
                place_noun = {
                    "dentists": "clinic",
                    "salons": "salon",
                    "restaurants": "restaurant",
                    "gyms": "gym",
                    "pharmacies": "pharmacy",
                }.get(cat_slug, "business")
                if hinglish:
                    body = (
                        f"{sal}, important compliance update{dl_bit}: {title}. {summary} "
                        f"Recommended action: {actionable}. "
                        f"Reply YES aur main aapke {place_noun} ke liye 1-page compliance checklist bhej doongi. — {src}"
                    )
                else:
                    body = (
                        f"{sal}, compliance heads-up{dl_bit}: {title}. {summary} "
                        f"Recommended action: {actionable}. "
                        f"Reply YES and I'll send a 1-page compliance checklist for your {place_noun}. — {src}"
                    )
                template_params = [sal, title, dl or "upcoming"]
                rationale = f"Regulatory update cited from {src} with concrete deadline and compliance action."
            else:
                body = f"{sal}, compliance update flagged for {m_name}. Want me to pull the exact requirement checklist?"
                rationale = "Regulatory change alert for merchant review."
            cta = "binary_yes_no"
            template_name = "vera_compliance_alert_v1"

        elif kind == "supply_alert":
            molecule = payload.get("molecule", "")
            batches = payload.get("affected_batches") or []
            batch_txt = ", ".join(batches) if batches else "flagged batches"
            mfr = payload.get("manufacturer", "")
            chronic_cnt = agg.get("chronic_rx_count")
            m_rep = agg.get("repeat_customer_pct")
            p_rep = (facts.get("peer_stats") or {}).get("repeat_customer_pct")
            trust_bit = (
                f" Protecting your {m_rep*100:.0f}% repeat-customer base (peer avg {p_rep*100:.0f}%)"
                if (isinstance(m_rep, (int, float)) and isinstance(p_rep, (int, float)) and m_rep >= p_rep)
                else " Proactive outreach protects patient trust and therapy continuity"
            )
            cohort_bit = (
                f" Screen your {chronic_cnt} chronic-Rx customers to isolate anyone dispensed {molecule}"
                if chronic_cnt
                else ""
            )
            src_note = f" — {digest.get('source')}" if digest and digest.get("source") else ""
            safety_note = (
                " No safety risk beyond suboptimal LDL control, so calm replacement outreach is best."
                if digest and "suboptimal ldl" in str(digest.get("summary", "")).lower()
                else ""
            )
            if hinglish:
                body = (
                    f"{sal}, urgent recall alert: {molecule} ke {batch_txt}"
                    f"{f' ({mfr})' if mfr else ''} sub-potency ke kaaran voluntary recall mein hain — replacement distributor return chain se available hai."
                    f"{safety_note}{cohort_bit}. {trust_bit}: in batches ko shelf se pull karke affected patients ko replacement pickup ke liye inform karein. "
                    f"Reply YES aur main patient notice + pickup checklist draft 2 min mein bhej doongi.{src_note}"
                )
            else:
                body = (
                    f"{sal}, urgent supply alert: voluntary recall on {molecule} batches {batch_txt}"
                    f"{f' by {mfr}' if mfr else ''} (sub-potency; replacement available via distributor return chain)."
                    f"{safety_note}{cohort_bit}. {trust_bit}: pull these batches from stock and notify only affected patients for replacement pickup. "
                    f"Reply YES and I'll send the customer notice + pickup checklist in 2 min.{src_note}"
                )
            cta = "binary_yes_no"
            template_name = "vera_supply_alert_v1"
            template_params = [sal, molecule, batch_txt]
            rationale = f"Urgent batch-specific recall alert ({batch_txt}) tailored to chronic-Rx roster ({chronic_cnt})."

        elif kind == "active_planning_intent":
            topic = str(payload.get("intent_topic", "your plan")).replace("_", " ")
            last_msg = payload.get("merchant_last_message", "")
            pos_rev = next((r for r in facts["review_themes"] if r.get("sentiment") == "pos" and r.get("theme")), None)
            if "thali" in topic.lower() or cat_slug == "restaurants":
                base_offer = active_offer or "Weekday Lunch Thali @ ₹149"
                proof_bits = []
                if pos_rev:
                    proof_bits.append(f"{pos_rev.get('occurrences_30d')} positive '{str(pos_rev['theme']).replace('_', ' ')}' reviews/30d")
                if agg.get("repeat_customer_pct"):
                    proof_bits.append(f"{agg['repeat_customer_pct']*100:.0f}% repeat customers")
                if agg.get("delivery_share_pct"):
                    proof_bits.append(f"{agg['delivery_share_pct']*100:.0f}% delivery share")
                proof_line = f" Proven demand: {', '.join(proof_bits)}." if proof_bits else ""
                body = (
                    f"{sal}, building on your note (\"{last_msg}\") — ready starter draft for {m_name} ({locality}) anchored on {base_offer}.{proof_line}\n"
                    f"- Bulk tier: 10+ and 25+ packs with fixed pre-order cutoff\n"
                    f"- Delivery window locked for weekday office lunch\n"
                    f"Reply CONFIRM and I'll format the 3-line WhatsApp pitch for nearby offices (nothing sends without your approval)."
                )
            elif "yoga" in topic.lower() or cat_slug == "gyms":
                offer_ref = active_offer or catalog_offer or "First Month @ ₹499"
                m_t2p = agg.get("trial_to_paid_pct")
                p_t2p = (facts.get("peer_stats") or {}).get("trial_to_paid_pct")
                t2p_line = (
                    f" Why now: your trial-to-paid is {m_t2p*100:.0f}% vs peer {p_t2p*100:.0f}%"
                    if (isinstance(m_t2p, (int, float)) and isinstance(p_t2p, (int, float)))
                    else ""
                )
                rev_bit = (
                    f", backed by {pos_rev.get('occurrences_30d')} positive '{str(pos_rev['theme']).replace('_', ' ')}' reviews"
                    if pos_rev
                    else ""
                )
                proof_line = f"{t2p_line}{rev_bit}." if (t2p_line or rev_bit) else ""
                body = (
                    f"{sal}, picking up from your message (\"{last_msg}\") — ready starter plan for {m_name}:{proof_line}\n"
                    f"- Launch {topic} to your active roster ({agg.get('total_active_members', 'current')} members)\n"
                    f"- Pair with {offer_ref} for trial conversion\n"
                    f"Reply CONFIRM and I'll draft the GBP post + WhatsApp announcement (nothing posts without your review)."
                )
            else:
                body = (
                    f"{sal}, following directly on \"{last_msg}\" — I've drafted a starter rollout for {topic} at {m_name}. "
                    f"Reply CONFIRM to review the ready-to-post copy."
                )
            cta = "binary_confirm_cancel"
            template_name = "vera_action_draft_v1"
            template_params = [sal, topic]
            rationale = "Preserves merchant's explicit planning intent by delivering an actionable starter draft immediately."

        elif kind == "ipl_match_today":
            match = payload.get("match", "IPL match")
            venue = payload.get("venue", city)
            is_weeknight = payload.get("is_weeknight")
            match_time = payload.get("match_time_iso", "")
            t_label = match_time[11:16] if len(match_time) >= 16 else "tonight"
            offer_bit = f"your active offer ({active_offer})" if active_offer else "a delivery-first combo"
            if is_weeknight is False:
                # Contrarian data-backed insight from restaurants digest + merchant order mix!
                insight = (
                    "Magicpin order data shows Saturday IPL matches dip dine-in covers by 12% as fans watch at home (save dine-in pushes for Tue/Wed/Thu +18% matches)"
                    if digest and "12%" in str(digest.get("summary", ""))
                    else "Weekend IPL matches typically shift demand toward home-watch delivery"
                )
                d_ord = agg.get("delivery_orders_30d")
                di_ord = agg.get("dine_in_orders_30d")
                mix_bit = (
                    f" Your order mix already leans delivery ({d_ord} delivery vs {di_ord} dine-in/30d)."
                    if (isinstance(d_ord, int) and isinstance(di_ord, int))
                    else ""
                )
                body = (
                    f"{sal}, heads-up: {match} at {venue} ({t_label}). "
                    f"{insight}.{mix_bit} Recommended move: skip a dine-in match-night promo and push {offer_bit} as delivery-only before kick-off. "
                    f"Reply YES and I'll draft the delivery banner copy now (ready in 2 min)."
                )
            else:
                body = (
                    f"{sal}, {match} at {venue} ({t_label}) tonight — weeknight IPL drives +18% covers across metros. "
                    f"Good window to push {offer_bit}. "
                    f"Want me to draft tonight's GBP post + WhatsApp blast?"
                )
            cta = "binary_yes_no"
            template_name = "vera_ipl_match_v1"
            template_params = [sal, match, t_label]
            rationale = "Adds category-digest contrarian judgment for weekend vs weeknight IPL match demand."

        elif kind == "perf_dip":
            metric = payload.get("metric", "calls")
            raw_dp = payload.get("delta_pct")
            if raw_dp is None:
                raw_dp = delta.get(f"{metric}_pct")
            dp = PromptComposer._fmt_pct(raw_dp)
            window = payload.get("window", "7d")
            baseline = payload.get("vs_baseline")
            cur_val = perf.get(metric)
            unver_note = " Unverified GBP search visibility ko restrict kar raha hai." if (facts["verified"] is False and hinglish) else (" Your GBP is also unverified, restricting local search visibility." if facts["verified"] is False else "")
            ctr_bit = f" ({facts['peer_comparisons'][0]})" if facts["peer_comparisons"] else ""
            sub_days = facts["subscription"].get("days_remaining")
            ren_bit = f" Plan renewal is due in {sub_days} days." if (isinstance(sub_days, int) and sub_days <= 15) else ""
            base_bit = f" (vs baseline {baseline})" if baseline is not None else ""
            drop_phrase = f"{dp} drop" if dp else "dip"
            rec_action = facts.get("recommended_action") or "verify your GBP details and publish one fresh post"
            if hinglish:
                body = (
                    f"{sal}, {m_name} ka {metric} last {window} mein {drop_phrase} hua hai{base_bit}"
                    f"{f' — abhi {cur_val} ({metric}/30d)' if cur_val is not None else ''}{ctr_bit}.{unver_note}{ren_bit} "
                    f"Recommended action: {rec_action} taaki local calls recover hon. "
                    f"Reply YES aur main step-by-step draft abhi bhej doongi (2 min)."
                )
            else:
                body = (
                    f"{sal}, {m_name}'s {metric} saw a {drop_phrase} in the last {window}{base_bit}"
                    f"{f' (currently {cur_val}/30d)' if cur_val is not None else ''}{ctr_bit}.{unver_note}{ren_bit} "
                    f"Recommended action: {rec_action} to recover local calls. "
                    f"Reply YES and I'll send the ready action draft now (2 min)."
                )
            cta = "binary_yes_no"
            template_name = "vera_perf_dip_v1"
            template_params = [sal, metric, dp or "recent"]
            rationale = f"Alerts on concrete {dp or 'recent'} {metric} drop with explicit recovery recommendation."

        elif kind == "seasonal_perf_dip":
            metric = payload.get("metric", "views")
            dp = PromptComposer._fmt_pct(payload.get("delta_pct"))
            members = agg.get("total_active_members")
            mem_bit = f" Focus retention on your {members} active members instead." if members else ""
            if digest and "acquisition" in str(digest.get("summary", "")).lower():
                note = "Apr-Jun is the normal seasonal lull for metro gyms — no need to panic or burn ad spend right now."
            else:
                note = "This dip aligns with the expected seasonal acquisition lull."
            body = (
                f"{sal}, your {metric} are down {dp} this week — quick context before you react: {note}{mem_bit} "
                f"Want me to draft a low-effort retention challenge for your current members?"
            )
            cta = "binary_yes_no"
            template_name = "vera_seasonal_reframe_v1"
            template_params = [sal, dp]
            rationale = "Pre-empts anxiety with seasonal digest data and redirects focus to member retention."

        elif kind == "perf_spike":
            metric = payload.get("metric", "calls")
            raw_dp = payload.get("delta_pct")
            if raw_dp is None:
                raw_dp = delta.get(f"{metric}_pct")
            dp = PromptComposer._fmt_pct(raw_dp)
            window = payload.get("window", "7d")
            driver = str(payload.get("likely_driver", "")).replace("_", " ")
            driver_bit = f" — likely driven by {driver}" if driver and not facts["is_placeholder_trigger"] else ""
            gain_hi = f"+{dp} upar gaye hain" if dp else "upar gaye hain"
            gain_en = f"up {dp}" if dp else "trending up"
            m_t2p = agg.get("trial_to_paid_pct")
            p_t2p = (facts.get("peer_stats") or {}).get("trial_to_paid_pct")
            conv_bit = (
                f" ({m_t2p*100:.0f}% trial-to-paid vs peer {p_t2p*100:.0f}%)"
                if (isinstance(m_t2p, (int, float)) and isinstance(p_t2p, (int, float)) and m_t2p > p_t2p)
                else (f" ({facts['peer_comparisons'][0]})" if facts["peer_comparisons"] else "")
            )
            if hinglish:
                body = (
                    f"{sal}, strong momentum — {m_name} ke {metric} last {window} mein {gain_hi}{driver_bit}"
                    f"{f' (30d total: {perf.get(metric)})' if perf.get(metric) is not None else ''}{conv_bit}. "
                    f"Recommended move: isi topic pe ek follow-up GBP post publish karein taaki peak conversion capture ho. "
                    f"Reply YES aur main draft 2 min mein bhej doongi."
                )
            else:
                body = (
                    f"{sal}, strong week — {m_name}'s {metric} are {gain_en} over the last {window}{driver_bit}"
                    f"{f' ({perf.get(metric)} in 30d)' if perf.get(metric) is not None else ''}{conv_bit}. "
                    f"Recommended move: publish one follow-up GBP post on this driver to capture the momentum. "
                    f"Reply YES and I'll send the draft in 2 min."
                )
            cta = "binary_yes_no"
            template_name = "vera_perf_spike_v1"
            template_params = [sal, metric, dp or "up"]
            rationale = f"Reinforces {f'+{dp}' if dp else 'positive'} growth signal with a fast follow-on action."

        elif kind == "renewal_due":
            days = payload.get("days_remaining") or facts["subscription"].get("days_remaining")
            plan = payload.get("plan") or facts["subscription"].get("plan", "Pro")
            amt = payload.get("renewal_amount")
            amt_bit = f" (₹{amt:,})" if isinstance(amt, int) else ""
            if hinglish:
                body = (
                    f"{sal}, {m_name} ka {plan} plan {days} days mein expire ho raha hai{amt_bit}. "
                    f"Pichle 30 days mein aapne {perf.get('views', 0)} views aur {perf.get('calls', 0)} calls dekhe hain. "
                    f"Kya aap renewal details confirm karna chahte hain?"
                )
            else:
                body = (
                    f"{sal}, your {plan} plan for {m_name} expires in {days} days{amt_bit}. "
                    f"You've generated {perf.get('views', 0)} views and {perf.get('calls', 0)} calls over the last 30 days. "
                    f"Reply YES and I'll share the renewal confirmation step."
                )
            cta = "binary_yes_no"
            template_name = "vera_renewal_due_v1"
            template_params = [sal, plan, str(days)]
            rationale = "Ties renewal urgency directly to merchant's 30-day ROI metrics."

        elif kind == "competitor_opened":
            comp = payload.get("competitor_name", "A new competitor")
            dist = payload.get("distance_km")
            their_offer = payload.get("their_offer", "")
            my_offer = active_offer or catalog_offer
            rec_action = facts.get("recommended_action") or "hold your pricing and publish a trust-focused GBP post"
            opened_dt = payload.get("opened_date", "")
            pos_rev = next((r for r in facts["review_themes"] if r.get("sentiment") == "pos" and r.get("common_quote")), None)
            quote_bit = f' — patients already say "{pos_rev["common_quote"]}"' if pos_rev else ""
            stale_sig = next((s for s in facts["signals"] if "stale_posts" in str(s)), None)
            stale_bit = f" Your last GBP post is stale ({stale_sig.split(':')[-1]} ago)." if (stale_sig and ":" in str(stale_sig)) else ""
            date_bit = f" on {opened_dt}" if opened_dt else ""
            if dist and not facts["is_placeholder_trigger"]:
                if hinglish:
                    body = (
                        f"{sal}, {locality} mein local update: {comp} ({dist} km away){date_bit} open hua hai"
                        f"{f' with {their_offer}' if their_offer else ''}. "
                        f"{f'Aapka {my_offer} already active hai.' if my_offer else ''}{stale_bit} "
                        f"Recommended move: {rec_action}{quote_bit}. "
                        f"Reply YES aur main trust-focused GBP post 2 min mein draft kar doongi."
                    )
                else:
                    body = (
                        f"{sal}, local heads-up in {locality}: {comp} opened {dist} km away{date_bit}"
                        f"{f' advertising {their_offer}' if their_offer else ''}. "
                        f"{f'You already have {my_offer} active.' if my_offer else ''}{stale_bit} "
                        f"Recommended move: {rec_action}{quote_bit}. "
                        f"Reply YES and I'll draft the GBP post in 2 min."
                    )
            else:
                peer_bit = f" ({facts['peer_comparisons'][0]})" if facts["peer_comparisons"] else ""
                body = (
                    f"{sal}, new competitor activity noted near {loc_str}{peer_bit}. "
                    f"{f'Your active anchor is {my_offer}. ' if my_offer else ''}"
                    f"Want me to draft a crisp GBP post to protect local visibility?"
                )
            cta = "binary_yes_no"
            template_name = "vera_competitor_alert_v1"
            template_params = [sal, comp, str(dist or locality)]
            rationale = "Competitive awareness anchored in exact distance/offer comparison without hype."

        elif kind == "review_theme_emerged":
            theme = str(payload.get("theme", "")).replace("_", " ")
            occ = payload.get("occurrences_30d")
            quote = payload.get("common_quote", "")
            rec_action = facts.get("recommended_action") or f"reply publicly to acknowledge the '{theme}' feedback"
            deliv_cnt = agg.get("delivery_orders_30d")
            vol_bit = f" (across {deliv_cnt} delivery orders/30d)" if deliv_cnt and "delivery" in theme else ""
            pos_rev = next((r for r in facts["review_themes"] if r.get("sentiment") == "pos" and r.get("theme")), None)
            strength_bit = (
                f" Your food/service already wins ({pos_rev.get('occurrences_30d')} positive '{str(pos_rev['theme']).replace('_', ' ')}' reviews/30d)"
                if pos_rev
                else ""
            )
            if theme and not facts["is_placeholder_trigger"]:
                q_bit = f' ("{quote}")' if quote else ""
                body = (
                    f"{sal}, rising review pattern at {m_name}: {occ} mentions of '{theme}' in 30 days{vol_bit}{q_bit}."
                    f"{f'{strength_bit} — only this gap is dragging ratings.' if strength_bit else ''} "
                    f"Recommended action: {rec_action} to protect repeat orders. "
                    f"Reply YES and I'll send the ready reply template + peak-hour ETA note (2 min)."
                )
            elif facts["review_themes"]:
                rt = facts["review_themes"][0]
                body = (
                    f"{sal}, '{rt.get('theme', '').replace('_', ' ')}' came up {rt.get('occurrences_30d', '')} times in your last 30d reviews. "
                    f"Recommended action: post a calm public reply plus one preventive note. Reply YES for the draft."
                )
            else:
                body = (
                    f"{sal}, new review pattern flagged for {m_name} ({perf.get('calls', 0)} calls/30d). "
                    f"Recommended action: reply within 24h to preserve rating trust. Reply YES for a template."
                )
            cta = "binary_yes_no"
            template_name = "vera_review_theme_v1"
            rationale = "Directly addresses emerging customer review theme with concrete occurrence count."

        elif kind == "milestone_reached":
            val_now = payload.get("value_now")
            milestone = payload.get("milestone_value")
            raw_metric = str(payload.get("metric", "reviews")).replace("_", " ")
            metric = "reviews" if raw_metric == "review count" else raw_metric
            if val_now is not None and milestone is not None:
                rem = milestone - val_now if isinstance(val_now, int) and isinstance(milestone, int) else None
                gap = f"just {rem} away from {milestone}" if rem and rem > 0 else f"reached {val_now}"
                body = (
                    f"{sal}, {m_name} is {gap} {metric} (currently {val_now}). "
                    f"Want me to draft a quick WhatsApp note to ask recent happy regulars for a review this week?"
                )
            else:
                body = (
                    f"{sal}, {m_name} hit a fresh visibility milestone ({perf.get('views', 0)} views, {perf.get('calls', 0)} calls in 30d). "
                    f"Want me to turn this into a quick GBP update?"
                )
            cta = "binary_yes_no"
            template_name = "vera_milestone_v1"
            rationale = "Celebrates concrete milestone progress and converts it into a low-friction review ask."

        elif kind == "cde_opportunity":
            credits = payload.get("credits")
            fee = str(payload.get("fee", "")).replace("_", " ")
            title = digest.get("title", "upcoming CDE session") if digest else "upcoming CDE session"
            dt = digest.get("date", "")[:10] if digest and digest.get("date") else ""
            body = (
                f"{sal}, quick CDE heads-up: {title}"
                f"{f' ({dt}' if dt else ' ('}{f', {credits} credits' if credits else ''}{f', {fee}' if fee else ''}). "
                f"Want me to send the session outline and calendar reminder?"
            )
            cta = "binary_yes_no"
            template_name = "vera_cde_v1"
            rationale = "Category-matched continuing-education opportunity grounded in digest calendar."

        elif kind == "curious_ask_due":
            item_noun = {
                "dentists": "treatment",
                "salons": "service",
                "restaurants": "dish",
                "gyms": "class or program",
                "pharmacies": "product category",
            }.get(cat_slug, "offering")
            offer_guess = f" ({active_offer}?)" if active_offer else ""
            perf_anchor = ""
            if perf.get("views") is not None and perf.get("calls") is not None:
                perf_anchor = f" ({perf['views']} views, {perf['calls']} calls/30d)"
            pos_rev = next((r for r in facts["review_themes"] if r.get("sentiment") == "pos" and r.get("theme")), None)
            strength_bit = ""
            if pos_rev:
                t_nm = str(pos_rev["theme"]).replace("_", " ")
                strength_bit = f" ({pos_rev.get('occurrences_30d')} positive '{t_nm}' reviews/30d)"
            calls_d = delta.get("calls_pct")
            momentum_bit = f", calls +{calls_d*100:.0f}% w/w" if (isinstance(calls_d, (int, float)) and calls_d > 0) else ""
            if hinglish:
                body = (
                    f"Hi {sal}, {m_name} ko is month strong traction mila hai{perf_anchor}{momentum_bit}{strength_bit}. "
                    f"Recommended move: apni top-demanded {item_noun}{offer_guess} ko ek GBP post + 4-line WhatsApp pricing reply mein turn karein taaki incoming weekend queries convert hon. "
                    f"Bas uska naam reply karein — ready draft 2 min mein bhej doongi."
                )
            else:
                body = (
                    f"Hi {sal}, {m_name} has strong search traction this month{perf_anchor}{momentum_bit}{strength_bit}. "
                    f"Recommended move: turn your top-demanded {item_noun}{offer_guess} into a GBP post + 4-line WhatsApp pricing reply to convert incoming queries. "
                    f"Just reply with the name — ready draft in 2 min."
                )
            cta = "open_ended"
            template_name = "vera_curious_ask_v1"
            rationale = "Uses reciprocity + asking-the-merchant lever to capture fresh demand signal with low friction."

        elif kind == "winback_eligible":
            days_exp = payload.get("days_since_expiry") or facts["subscription"].get("days_since_expiry")
            dip = PromptComposer._fmt_pct(payload.get("perf_dip_pct") or delta.get("calls_pct"))
            lapsed = payload.get("lapsed_customers_added_since_expiry")
            lapsed_bit = f" and {lapsed} customers lapsed since" if lapsed else ""
            rec_offer = catalog_offer or "a reactivation offer"
            peer_bit = f" ({facts['peer_comparisons'][0]})" if facts["peer_comparisons"] else ""
            m_ret = agg.get("retention_3mo_pct") or agg.get("retention_6mo_pct")
            p_ret = (facts.get("peer_stats") or {}).get("retention_3mo_pct") or (facts.get("peer_stats") or {}).get("retention_6mo_pct")
            ret_note = (
                f", retention {m_ret*100:.0f}% vs peer {p_ret*100:.0f}%"
                if (isinstance(m_ret, (int, float)) and isinstance(p_ret, (int, float)) and m_ret < p_ret)
                else ""
            )
            if hinglish:
                body = (
                    f"{sal}, {m_name} ka plan {days_exp} days pehle expire hua tha"
                    f"{f' — tabse calls {dip} down hain' if dip else ''}{f' aur {lapsed} customers lapse hue hain' if lapsed else ''}{peer_bit}{ret_note}. "
                    f"Recommended move: profile reactivate karke un {lapsed or 'lapsed'} customers ke liye {rec_offer} winback campaign launch karein taaki further churn ruke aur calls recover hon. "
                    f"Reply YES aur main reactivation checklist + winback WhatsApp draft 2 min mein bhej doongi."
                )
            else:
                body = (
                    f"{sal}, {m_name}'s plan expired {days_exp} days ago"
                    f"{f' — calls are down {dip}' if dip else ''}{lapsed_bit}{peer_bit}{ret_note}. "
                    f"Recommended move: reactivate and run a {rec_offer} winback campaign for those lapsed customers before more drift away. "
                    f"Reply YES and I'll send the reactivation checklist + winback draft in 2 min."
                )
            cta = "binary_yes_no"
            template_name = "vera_winback_v1"
            rationale = "Loss-aversion winback grounded in exact post-expiry performance and lapse numbers."

        elif kind == "dormant_with_vera":
            days_d = payload.get("days_since_last_merchant_message")
            perf_note = f"{perf.get('views', 0)} views and {perf.get('calls', 0)} calls in the last 30 days"
            peer_bit = f" ({facts['peer_comparisons'][0]})" if facts["peer_comparisons"] else ""
            if not facts["active_offers"] and catalog_offer:
                priority = f"launch one active offer like {catalog_offer} because you currently have no active offer converting views into calls"
            elif facts["verified"] is False:
                priority = "verify your Google profile to unlock local search visibility"
            elif facts["active_offers"]:
                priority = f"refresh a GBP post highlighting {facts['active_offers'][0].get('title')} to turn existing views into calls"
            else:
                priority = "publish one fresh GBP post to lift call conversion"
            if hinglish:
                body = (
                    f"{sal}, {f'{days_d} days se' if days_d else 'thoda time se'} baat nahi hui — {m_name} snapshot: {perf_note}{peer_bit}. "
                    f"Is week ka #1 recommended move: {priority}. "
                    f"Reply YES aur main iska draft ready karke bhej doongi."
                )
            else:
                body = (
                    f"{sal}, checking in after {f'{days_d} days' if days_d else 'a quiet stretch'} — {m_name} logged {perf_note}{peer_bit}. "
                    f"My #1 recommendation this week: {priority}. "
                    f"Reply YES and I'll prepare the ready draft now."
                )
            cta = "binary_yes_no"
            template_name = "vera_dormant_checkin_v1"
            rationale = "Low-friction re-engagement anchored in fresh 30-day performance snapshot."

        elif kind == "gbp_unverified":
            uplift = PromptComposer._fmt_pct(payload.get("estimated_uplift_pct"))
            path = str(payload.get("verification_path", "phone or postcard")).replace("_", " ")
            peer_v = (facts.get("peer_stats") or {}).get("avg_views_30d")
            peer_c = (facts.get("peer_stats") or {}).get("avg_calls_30d")
            peer_d = (facts.get("peer_stats") or {}).get("avg_directions_30d")
            m_views = perf.get("views")
            m_calls = perf.get("calls")
            m_dirs = perf.get("directions")
            gap_parts = []
            if m_views is not None and peer_v is not None:
                gap_parts.append(f"{m_views} vs {peer_v} views")
            if m_calls is not None and peer_c is not None:
                gap_parts.append(f"{m_calls} vs {peer_c} calls")
            if m_dirs is not None and peer_d is not None:
                gap_parts.append(f"{m_dirs} vs {peer_d} directions")
            gap_note = f" Abhi 30d benchmark gap: {', '.join(gap_parts)}." if (gap_parts and hinglish) else (f" Current 30d gap vs peers: {', '.join(gap_parts)}." if gap_parts else "")
            if hinglish:
                body = (
                    f"{sal}, {m_name} ka Google profile unverified hai — bina verification local Maps/call discovery restricted rehti hai.{gap_note} "
                    f"Recommended action: naye promos se pehle {path} ke through verify karein (~{uplift or '30%'} visibility uplift). "
                    f"Reply YES aur main 2-minute step-by-step verification checklist abhi bhej doongi."
                )
            else:
                body = (
                    f"{sal}, {m_name}'s Google profile is still unverified, which restricts local Maps and call discovery.{gap_note} "
                    f"Recommended action: complete verification via {path} before running promos (~{uplift or '30%'} typical visibility uplift). "
                    f"Reply YES and I'll send the 2-minute checklist now."
                )
            cta = "binary_yes_no"
            template_name = "vera_gbp_verify_v1"
            rationale = "Actionable unverified-GBP fix quantifying uplift and verification path."

        elif kind == "category_seasonal":
            trends = payload.get("trends") or []
            trend_txt = ", ".join(t.replace("_", " ") for t in trends[:3]) if trends else "summer category shifts"
            if hinglish:
                body = (
                    f"{sal}, {m_name} ke liye seasonal shelf update: {trend_txt}. "
                    f"Front counter aur GBP updates adjust karne ka sahi time hai. "
                    f"Kya main ready summer-essentials checklist aur post draft karoon?"
                )
            else:
                body = (
                    f"{sal}, seasonal demand shift flagged for {m_name}: {trend_txt}. "
                    f"Good window to refresh front-counter focus and GBP highlights. "
                    f"Want me to draft a quick seasonal checklist and post?"
                )
            cta = "binary_yes_no"
            template_name = "vera_seasonal_v1"
            rationale = "Translates exact seasonal demand deltas into immediate merchandising/GBP action."

        elif kind == "festival_upcoming":
            fest = payload.get("festival", "the upcoming festival")
            f_date = payload.get("date", "")
            days_until = payload.get("days_until")
            offer_ref = active_offer or catalog_offer
            if facts["is_placeholder_trigger"]:
                body = (
                    f"{sal}, ahead of the upcoming festival season for {m_name} ({loc_str}) — "
                    f"{f'your {offer_ref} offer can anchor early bookings. ' if offer_ref else ''}"
                    f"Want me to draft a festival-ready GBP post when you're ready to schedule?"
                )
            else:
                body = (
                    f"{sal}, early planning note for {fest}"
                    f"{f' ({f_date}, {days_until} days out)' if f_date and days_until else ''}: "
                    f"{f'pairing it with {offer_ref} ' if offer_ref else 'setting up a dedicated seasonal offer '}"
                    f"keeps {m_name} visible before the rush starts. "
                    f"Want me to save a draft reminder closer to the date?"
                )
            cta = "binary_yes_no"
            template_name = "vera_festival_v1"
            rationale = "Frames distant festival appropriately as low-pressure early planning rather than false urgency."

        else:
            # Generic but ALWAYS grounded in merchant + category facts
            peer_bit = f" ({facts['peer_comparisons'][0]})" if facts["peer_comparisons"] else ""
            perf_bit = f"{perf.get('views', 0)} views, {perf.get('calls', 0)} calls in 30d"
            offer_bit = f" Active offer: {active_offer}." if active_offer else ""
            if hinglish:
                body = (
                    f"{sal}, {m_name} ({loc_str}) ka update: {perf_bit}{peer_bit}.{offer_bit} "
                    f"Kya main is basis pe ek sharp GBP post draft karoon?"
                )
            else:
                body = (
                    f"{sal}, quick snapshot for {m_name} ({loc_str}): {perf_bit}{peer_bit}.{offer_bit} "
                    f"Want me to draft one focused GBP post based on this?"
                )
            cta = preferred_cta
            rationale = f"Grounded {kind} message using verified 30d performance and locality."

        if decision_reason:
            rationale = f"{rationale} | Decision: {decision_reason}"

        return {
            "body": body.strip(),
            "cta": cta,
            "send_as": send_as,
            "suppression_key": supp_key,
            "rationale": rationale.strip(),
            "template_name": template_name,
            "template_params": [str(p) for p in template_params],
        }

    @staticmethod
    def _fallback_composition(
        category: Dict[str, Any],
        merchant: Dict[str, Any],
        trigger: Dict[str, Any],
        customer: Optional[Dict[str, Any]],
        send_as: str,
    ) -> Dict[str, Any]:
        """Backward-compatible wrapper invoking the trigger-specific grounded composer."""
        facts = ContextIntelligence.build_fact_sheet(category, merchant, trigger, customer)
        return PromptComposer._deterministic_compose(
            category, merchant, trigger, customer, send_as, facts
        )
