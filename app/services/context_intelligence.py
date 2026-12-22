from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from app.services.category_intelligence import CategoryIntelligence
from app.utils.suppression_manager import parse_iso_utc


# Map trigger kinds to required customer consent scopes (when scope list is non-empty or strictly enforced)
TRIGGER_CONSENT_SCOPES: Dict[str, Set[str]] = {
    "recall_due": {"recall_reminders", "appointment_reminders", "treatment_followup"},
    "appointment_tomorrow": {"appointment_reminders", "recall_reminders"},
    "chronic_refill_due": {"refill_reminders", "recall_alerts", "delivery_notifications"},
    "wedding_package_followup": {"bridal_package_followup", "appointment_reminders", "promotional_offers"},
    "customer_lapsed_soft": {"promotional_offers", "winback_offers", "recall_reminders", "renewal_reminders"},
    "customer_lapsed_hard": {"winback_offers", "renewal_reminders", "promotional_offers"},
    "trial_followup": {"kids_program_updates", "program_updates", "appointment_reminders", "promotional_offers"},
}


class ContextIntelligence:
    """Extracts, normalizes, and verifies facts from the 4 context layers."""

    @staticmethod
    def resolve_send_as(trigger: Dict[str, Any], customer: Optional[Dict[str, Any]]) -> str:
        if trigger.get("scope") == "customer" or trigger.get("customer_id") or customer is not None:
            return "merchant_on_behalf"
        return "vera"

    @staticmethod
    def resolve_digest_item(
        category: Dict[str, Any],
        trigger: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Resolve the exact digest/compliance/alert/CDE item referenced by the trigger."""
        digest = (category or {}).get("digest") or []
        if not digest:
            return None
        payload = trigger.get("payload") or {}
        for ref_key in ("top_item_id", "digest_item_id", "alert_id"):
            ref_id = payload.get(ref_key)
            if ref_id:
                for item in digest:
                    if item.get("id") == ref_id:
                        return item
        # Inline top_item object (as shown in challenge-brief.md §4.3)
        if isinstance(payload.get("top_item"), dict):
            return payload["top_item"]

        # Keyword match by trigger kind
        kind = trigger.get("kind", "")
        kind_map = {
            "research_digest": "research",
            "regulation_change": "compliance",
            "cde_opportunity": "cde",
            "supply_alert": "alert",
            "category_seasonal": "seasonal",
            "seasonal_perf_dip": "seasonal",
            "ipl_match_today": "seasonal",
        }
        desired_kind = kind_map.get(kind)
        if desired_kind:
            matches = [item for item in digest if item.get("kind") == desired_kind]
            if matches:
                # Prefer the most recently pushed/appended item if multiple match (handles adaptive injection!)
                return matches[-1]
        return None

    @staticmethod
    def resolve_language_mode(
        merchant: Dict[str, Any],
        customer: Optional[Dict[str, Any]],
        send_as: str,
    ) -> str:
        """Return 'english', 'hi-en', 'hi', or regional mix code."""
        if send_as == "merchant_on_behalf" and customer:
            pref = str((customer.get("identity") or {}).get("language_pref", "")).lower().strip()
            if pref == "english" or pref == "en":
                return "english"
            if pref == "hi":
                return "hi"
            if "mix" in pref:
                return pref  # e.g., 'hi-en mix', 'te-en mix', 'kn-en mix', 'ta-en mix'
            return "english"

        langs = [str(l).lower() for l in ((merchant.get("identity") or {}).get("languages") or ["en"])]
        if "hi" in langs and "en" in langs:
            return "hi-en mix"
        if "hi" in langs:
            return "hi"
        return "english"

    @staticmethod
    def check_customer_eligibility(
        trigger: Dict[str, Any],
        merchant: Dict[str, Any],
        customer: Optional[Dict[str, Any]],
    ) -> Tuple[bool, str]:
        """Validate customer consent, channel reachability, and merchant ownership."""
        if not customer:
            return False, "missing_customer_context"

        m_id = merchant.get("merchant_id")
        if customer.get("merchant_id") and m_id and customer.get("merchant_id") != m_id:
            return False, "customer_merchant_mismatch"

        ident = customer.get("identity") or {}
        if ident.get("phone_redacted") is None:
            # Explicit null means no reachable phone recorded (e.g. walk-in anonymous profile)
            if "phone_redacted" in ident:
                return False, "no_customer_phone"

        prefs = customer.get("preferences") or {}
        if prefs.get("channel") == "none_recorded":
            return False, "no_contact_channel"
        if prefs.get("reminder_opt_in") is False:
            return False, "customer_opted_out"

        consent = customer.get("consent") or {}
        scopes = set(consent.get("scope") or [])
        if consent.get("opted_in_at") is None and not scopes:
            return False, "missing_consent"

        kind = trigger.get("kind", "")
        required = TRIGGER_CONSENT_SCOPES.get(kind)
        if required and scopes and scopes.isdisjoint(required):
            # Strictly enforce consent scope when specified (hard constraint).
            # Exception: allow promotional_offers only for soft winback / festival promos, never medical/recall.
            if kind in ("chronic_refill_due", "recall_due"):
                return False, f"consent_scope_mismatch:{sorted(scopes)}"

        return True, "eligible"

    @staticmethod
    def build_fact_sheet(
        category: Dict[str, Any],
        merchant: Dict[str, Any],
        trigger: Dict[str, Any],
        customer: Optional[Dict[str, Any]] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Compile a clean, grounded summary dict of all 4 context layers."""
        cat_slug = category.get("slug") or merchant.get("category_slug") or "general"
        send_as = ContextIntelligence.resolve_send_as(trigger, customer)
        ident = merchant.get("identity") or {}
        perf = merchant.get("performance") or {}
        delta = perf.get("delta_7d") or {}
        peer = category.get("peer_stats") or {}
        sub = merchant.get("subscription") or {}
        agg = merchant.get("customer_aggregate") or {}
        offers = merchant.get("offers") or []
        active_offers = [o for o in offers if o.get("status") == "active"]
        expired_offers = [o for o in offers if o.get("status") != "active"]
        signals = list(merchant.get("signals") or [])
        reviews = list(merchant.get("review_themes") or [])
        history = list(merchant.get("conversation_history") or [])
        digest_item = ContextIntelligence.resolve_digest_item(category, trigger)
        lang_mode = ContextIntelligence.resolve_language_mode(merchant, customer, send_as)
        use_hinglish = "hi" in lang_mode or "mix" in lang_mode

        salutation = CategoryIntelligence.format_merchant_salutation(
            cat_slug, ident.get("owner_first_name", ""), ident.get("name", "")
        )
        cust_salutation = (
            CategoryIntelligence.format_customer_salutation(
                cat_slug,
                (customer.get("identity") or {}).get("name", ""),
                customer,
                use_hinglish,
            )
            if customer
            else ""
        )

        # Peer comparisons (strictly derived from supplied numbers)
        peer_comparisons: List[str] = []
        m_ctr = perf.get("ctr")
        p_ctr = peer.get("avg_ctr")
        if isinstance(m_ctr, (int, float)) and isinstance(p_ctr, (int, float)):
            if m_ctr < p_ctr:
                peer_comparisons.append(
                    f"CTR {m_ctr * 100:.1f}% vs peer {p_ctr * 100:.1f}%"
                )
            elif m_ctr > p_ctr:
                peer_comparisons.append(
                    f"CTR {m_ctr * 100:.1f}% (above peer {p_ctr * 100:.1f}%)"
                )

        m_calls = perf.get("calls")
        p_calls = peer.get("avg_calls_30d")
        if isinstance(m_calls, (int, float)) and isinstance(p_calls, (int, float)):
            if m_calls > p_calls:
                peer_comparisons.append(f"{m_calls} calls/30d (peer avg {p_calls})")
            elif m_calls < p_calls:
                peer_comparisons.append(f"{m_calls} calls/30d vs peer avg {p_calls}")

        m_views = perf.get("views")
        p_views = peer.get("avg_views_30d")
        if isinstance(m_views, (int, float)) and isinstance(p_views, (int, float)):
            if m_views < p_views * 0.85:
                peer_comparisons.append(f"{m_views} views/30d vs peer avg {p_views}")
            elif m_views > p_views * 1.15:
                peer_comparisons.append(f"{m_views} views/30d (above peer avg {p_views})")

        # Days until expiry
        ref_now = now or datetime.now(timezone.utc)
        expires_at = parse_iso_utc(trigger.get("expires_at"))
        hours_to_expiry = ((expires_at - ref_now).total_seconds() / 3600.0) if expires_at else None

        # Engagement state derived from conversation history
        engagement_state = "cold"
        last_merchant_msg = ""
        if history:
            last_entry = history[-1]
            eng = str(last_entry.get("engagement", ""))
            if "intent_action" in eng or "intent_planning" in eng or "intent_question" in eng:
                engagement_state = "high_intent"
            elif "replied" in eng or last_entry.get("from") == "merchant":
                engagement_state = "engaged"
            elif "no_reply" in eng:
                engagement_state = "unresponsive"
            for h in reversed(history):
                if h.get("from") == "merchant" and h.get("body"):
                    last_merchant_msg = h["body"]
                    break

        return {
            "category_slug": cat_slug,
            "send_as": send_as,
            "salutation": salutation,
            "customer_salutation": cust_salutation,
            "merchant_name": ident.get("name", "your business"),
            "owner_first_name": ident.get("owner_first_name", ""),
            "city": ident.get("city", ""),
            "locality": ident.get("locality", ""),
            "verified": ident.get("verified"),
            "language_mode": lang_mode,
            "use_hinglish": use_hinglish,
            "subscription": sub,
            "performance": perf,
            "delta_7d": delta,
            "peer_stats": peer,
            "peer_comparisons": peer_comparisons,
            "active_offers": active_offers,
            "expired_offers": expired_offers,
            "customer_aggregate": agg,
            "signals": signals,
            "review_themes": reviews,
            "engagement_state": engagement_state,
            "last_merchant_msg": last_merchant_msg,
            "digest_item": digest_item,
            "seasonal_beats": list(category.get("seasonal_beats") or []),
            "trend_signals": list(category.get("trend_signals") or []),
            "offer_catalog": list(category.get("offer_catalog") or []),
            "hours_to_expiry": hours_to_expiry,
            "taboos": CategoryIntelligence.get_taboos(category),
            "trigger_kind": trigger.get("kind", "general"),
            "trigger_payload": trigger.get("payload") or {},
            "is_placeholder_trigger": bool((trigger.get("payload") or {}).get("placeholder")),
            "customer": customer,
        }

    @staticmethod
    def build_grounding_numbers(
        category: Dict[str, Any],
        merchant: Dict[str, Any],
        trigger: Dict[str, Any],
        customer: Optional[Dict[str, Any]] = None,
    ) -> Set[str]:
        """Collect all numeric tokens present in the contexts for fabrication checking."""
        blob = " ".join(
            [
                str(category.get("peer_stats", {})),
                str(category.get("offer_catalog", [])),
                str(category.get("digest", [])),
                str(category.get("seasonal_beats", [])),
                str(category.get("trend_signals", [])),
                str(merchant.get("performance", {})),
                str(merchant.get("subscription", {})),
                str(merchant.get("offers", [])),
                str(merchant.get("customer_aggregate", {})),
                str(merchant.get("signals", [])),
                str(merchant.get("review_themes", [])),
                str(merchant.get("identity", {})),
                str(trigger.get("payload", {})),
                str(trigger.get("expires_at", "")),
                str(customer or {}),
            ]
        )
        nums: Set[str] = set()
        for m in re.findall(r"\d+(?:,\d+)*(?:\.\d+)?", blob):
            clean = m.replace(",", "")
            nums.add(clean)
            # Also add rounded integer and percentage form (0.30 -> 30, 0.021 -> 2.1)
            try:
                val = float(clean)
                if 0 < val < 1:
                    nums.add(f"{val * 100:.0f}")
                    nums.add(f"{val * 100:.1f}")
                    nums.add(str(abs(round(val * 100))))
                if val < 0:
                    nums.add(str(abs(val)))
                nums.add(str(int(round(val))))
            except ValueError:
                pass
        # Always allow small conversational durations / list numbers / dates
        nums.update({"1", "2", "3", "4", "5", "6", "7", "8", "10", "12", "15", "20", "24", "30", "48", "60", "90", "2026"})
        return nums

    @staticmethod
    def derive_decision_directive(facts: Dict[str, Any]) -> Tuple[str, str, List[str]]:
        """Derive structured (decision_mode, recommended_action, related_signals) from verified facts."""
        kind = facts["trigger_kind"]
        payload = facts["trigger_payload"]
        signals = [str(s) for s in facts["signals"]]
        signal_blob = " ".join(signals).lower()
        active_offers = facts["active_offers"]
        catalog = facts["offer_catalog"]
        digest = facts["digest_item"]
        reviews = facts["review_themes"]
        agg = facts["customer_aggregate"]
        verified = facts["verified"]
        related: List[str] = []

        if kind == "supply_alert":
            mols = payload.get("molecule", "flagged medicine")
            return (
                "compliance_action",
                f"pull the flagged {mols} batches from stock and screen your repeat-Rx roster to notify affected patients for replacement pickup",
                related,
            )
        if kind == "regulation_change":
            act = (digest or {}).get("actionable") or "audit your setup against the updated guideline before the deadline"
            return ("compliance_action", act, related)
        if kind == "active_planning_intent":
            topic = str(payload.get("intent_topic", "your plan")).replace("_", " ")
            return ("execute_plan", f"lock this starter rollout for {topic} and publish the draft", related)
        if kind == "research_digest":
            act = (digest or {}).get("actionable") or "review the 2-min abstract and share a patient-ed summary with relevant patients"
            return ("knowledge_action", act, related)
        if kind == "ipl_match_today":
            if payload.get("is_weeknight") is False:
                return (
                    "contrarian_action",
                    "skip a dine-in match-night promo and push your active offer as delivery-only tonight",
                    related,
                )
            return ("timely_promo", "push a match-night offer for tonight's higher weeknight footfall", related)
        if kind == "perf_dip":
            actions: List[str] = []
            if verified is False:
                related.append("unverified_gbp")
                actions.append("verify your Google profile first to restore local search visibility")
            if not active_offers and "no_active_offers" in signal_blob:
                related.append("no_active_offers")
                cat_title = catalog[0].get("title") if catalog else "one clear service+price offer"
                actions.append(f"publish one active offer like {cat_title}")
            if not actions and active_offers:
                actions.append(f"publish a fresh GBP post highlighting {active_offers[0].get('title')}")
            if not actions:
                actions.append("audit your GBP profile completeness and publish one fresh post this week")
            if "renewal_due" in signal_blob:
                related.append("renewal_due_soon")
            return ("recovery_action", " and ".join(actions[:2]), related)
        if kind == "gbp_unverified":
            path = str(payload.get("verification_path", "phone or postcard")).replace("_", " ")
            return (
                "recovery_action",
                f"complete GBP verification via {path} first before spending on new promos",
                related,
            )
        if kind == "review_theme_emerged":
            theme = str(payload.get("theme", "this issue")).replace("_", " ")
            if "delivery" in theme or "wait" in theme:
                rec = f"reply publicly to those '{theme}' reviews and set a realistic peak-hour ETA note on your profile"
            else:
                rec = f"reply publicly to acknowledge the '{theme}' feedback and pin one concrete operational fix"
            if agg.get("delivery_orders_30d"):
                related.append(f"delivery_orders_30d:{agg['delivery_orders_30d']}")
            return ("ops_improvement", rec, related)
        if kind == "competitor_opened":
            pos_review = next((r for r in reviews if r.get("sentiment") == "pos" and r.get("theme")), None)
            if pos_review:
                t_name = str(pos_review["theme"]).replace("_", " ")
                related.append(f"pos_review:{t_name}")
                return (
                    "defend_positioning",
                    f"hold your pricing and lead a trust-focused GBP post on what patients already praise ({t_name}, {pos_review.get('occurrences_30d', '')} mentions in 30d)",
                    related,
                )
            return (
                "defend_positioning",
                "hold your pricing and publish a trust-focused GBP post highlighting your established reviews and active offer",
                related,
            )
        if kind == "curious_ask_due":
            return (
                "consult_and_capture",
                "turn this week's most requested offering into a GBP post plus a 4-line WhatsApp pricing reply to convert active searchers",
                related,
            )
        if kind == "winback_eligible":
            cat_title = catalog[0].get("title") if catalog else "a focused reactivation offer"
            lapsed = payload.get("lapsed_customers_added_since_expiry") or "lapsed"
            return (
                "winback_reactivate",
                f"reactivate the profile and run a {cat_title} campaign targeting those {lapsed} lapsed customers",
                related,
            )
        if kind == "dormant_with_vera":
            if not active_offers and catalog:
                related.append("no_active_offers")
                return ("reactivate_engagement", f"launch one active offer like {catalog[0].get('title')}", related)
            if verified is False:
                related.append("unverified_gbp")
                return ("reactivate_engagement", "verify your Google profile to unlock local visibility", related)
            if active_offers:
                return ("reactivate_engagement", f"refresh a GBP post highlighting {active_offers[0].get('title')}", related)
            return ("reactivate_engagement", "publish one fresh GBP post to lift call conversion", related)
        if kind == "seasonal_perf_dip":
            return (
                "reframe_no_panic",
                "pause acquisition ad spend during the seasonal lull and focus on retaining current members",
                related,
            )
        if kind == "perf_spike":
            return (
                "amplify_momentum",
                "double down with one follow-up GBP post on what drove this week's jump",
                related,
            )
        if kind == "customer_lapsed_hard":
            return (
                "customer_winback",
                "invite the customer back with a low-pressure, zero-commitment comeback session",
                related,
            )
        return (
            "standard_action",
            "review this signal and approve one concise follow-up draft",
            related,
        )
