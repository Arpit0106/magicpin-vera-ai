from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.services.category_intelligence import CategoryIntelligence
from app.services.context_intelligence import ContextIntelligence
from app.storage.context_store import store
from app.utils.suppression_manager import parse_iso_utc, suppression_manager

MAX_ACTIONS_PER_TICK = 20

# Trigger kinds where timeliness / merchant impact warrants higher baseline priority
HIGH_IMPACT_KINDS = frozenset({
    "supply_alert",
    "active_planning_intent",
    "regulation_change",
    "perf_dip",
    "renewal_due",
})


@dataclass
class ScoreBreakdown:
    merchant_relevance: float
    trigger_relevance: float
    category_fit: float
    freshness: float
    urgency: float
    engagement_signal: float
    customer_relevance: float
    total: float


@dataclass
class DecisionRecord:
    merchant_id: str
    selected_trigger_id: str
    selected_kind: str
    send_as: str
    score: ScoreBreakdown
    relevant_merchant_facts: List[str]
    relevant_category_facts: List[str]
    rejected_alternatives: List[Dict[str, Any]]
    reason_for_selection: str
    reason_for_now: str
    confidence: str  # "high", "medium", "low"
    decision_mode: str = "standard_action"
    recommended_action: str = ""
    related_signals: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RankedCandidate:
    category: Dict[str, Any]
    merchant: Dict[str, Any]
    trigger: Dict[str, Any]
    customer: Optional[Dict[str, Any]]
    send_as: str
    merchant_id: str
    trigger_id: str
    score: ScoreBreakdown
    facts: Dict[str, Any]
    decision_record: Optional[DecisionRecord] = None


class DecisionEngine:
    """Deterministic multi-factor decision and trigger ranking engine.

    Python decides WHAT, WHEN, and WHETHER to send.
    AI only helps HOW to communicate.
    """

    def __init__(self, max_actions: int = MAX_ACTIONS_PER_TICK) -> None:
        self.max_actions = max_actions
        self.last_decision_records: List[DecisionRecord] = []
        self.last_rejections: List[Dict[str, Any]] = []

    @staticmethod
    def _score_candidate(
        category: Dict[str, Any],
        merchant: Dict[str, Any],
        trigger: Dict[str, Any],
        customer: Optional[Dict[str, Any]],
        facts: Dict[str, Any],
        now: datetime,
    ) -> ScoreBreakdown:
        kind = trigger.get("kind", "general")
        payload = trigger.get("payload") or {}
        cat_slug = facts["category_slug"]
        signals = [str(s).lower() for s in facts["signals"]]
        is_placeholder = facts["is_placeholder_trigger"]

        # 1. Urgency (0.0 - 1.5) — intentionally capped so urgency alone cannot dominate!
        raw_urgency = trigger.get("urgency", 1)
        try:
            u_val = max(1.0, min(5.0, float(raw_urgency)))
        except (TypeError, ValueError):
            u_val = 1.0
        urgency_score = round((u_val / 5.0) * 1.5, 3)

        # 2. Trigger relevance (0.0 - 2.5)
        trig_rel = 1.2
        if is_placeholder:
            trig_rel = 0.45
        elif len(payload) >= 2:
            trig_rel = 1.75
        if facts.get("digest_item"):
            trig_rel += 0.55
        if kind in ("active_planning_intent", "supply_alert", "regulation_change"):
            trig_rel += 0.45
        if kind == "festival_upcoming":
            days_until = payload.get("days_until")
            if isinstance(days_until, (int, float)) and days_until > 90:
                trig_rel = max(0.2, trig_rel - 0.9)
            elif isinstance(days_until, (int, float)) and days_until <= 14:
                trig_rel += 0.6
        trig_rel = round(min(2.5, max(0.0, trig_rel)), 3)

        # 3. Merchant relevance / opportunity (0.0 - 2.5)
        merch_rel = 0.7
        signal_blob = " ".join(signals)
        if kind == "active_planning_intent":
            merch_rel += 1.5  # Merchant literally asked for this!
        elif kind == "supply_alert":
            merch_rel += 1.4 if (facts["customer_aggregate"].get("chronic_rx_count", 0) or 0) > 0 else 1.0
        elif kind == "perf_dip" and ("perf_dip" in signal_blob or (facts["delta_7d"].get("calls_pct", 0) or 0) <= -0.2):
            merch_rel += 1.3
        elif kind == "renewal_due" and ("renewal_due" in signal_blob or (facts["subscription"].get("days_remaining") or 999) <= 15):
            merch_rel += 1.05
        elif kind == "gbp_unverified" and facts.get("verified") is False:
            merch_rel += 1.15
        elif kind == "winback_eligible" and facts["subscription"].get("status") == "expired":
            merch_rel += 1.05
        elif kind == "research_digest" and ("high_risk_adult" in signal_blob or "ctr_below_peer" in signal_blob):
            merch_rel += 1.25
        elif kind == "review_theme_emerged" and facts["review_themes"]:
            merch_rel += 1.0
        elif kind == "ipl_match_today" and (facts["active_offers"] or "ipl_eligible" in signal_blob):
            merch_rel += 1.15
        elif kind == "seasonal_perf_dip" and "seasonal_dip" in signal_blob:
            merch_rel += 1.05
        elif kind == "competitor_opened" and facts["active_offers"]:
            merch_rel += 0.9
        elif kind == "curious_ask_due" and facts["engagement_state"] in ("engaged", "high_intent", "unresponsive"):
            merch_rel += 0.85
        elif kind == "dormant_with_vera" and "dormant" in signal_blob:
            merch_rel += 0.8
        elif kind == "perf_spike" and (facts["delta_7d"].get("calls_pct", 0) or 0) > 0:
            merch_rel += 0.75
        elif kind == "milestone_reached" and not is_placeholder:
            merch_rel += 0.7

        if facts["active_offers"] and kind in ("recall_due", "competitor_opened", "ipl_match_today", "customer_lapsed_hard", "wedding_package_followup", "chronic_refill_due"):
            merch_rel += 0.35
        if payload.get("metric") == "calls" and (facts["delta_7d"].get("calls_pct", 0) or 0) <= -0.35:
            merch_rel += 0.25
        merch_rel = round(min(2.5, max(0.0, merch_rel)), 3)

        # 4. Category fit (0.0 - 1.5)
        fit_mult = CategoryIntelligence.trigger_fit_multiplier(cat_slug, kind)
        cat_fit = round(min(1.5, max(0.1, 1.0 * fit_mult)), 3)

        # 5. Freshness / expiry proximity (0.0 - 1.5)
        hours = facts.get("hours_to_expiry")
        if hours is None:
            freshness = 0.6
        elif hours <= 24:
            freshness = 1.5  # Action window closing today!
        elif hours <= 72:
            freshness = 1.25
        elif hours <= 168:
            freshness = 1.0
        elif hours <= 720:
            freshness = 0.75
        elif hours <= 2160:
            freshness = 0.45
        else:
            freshness = 0.25
        freshness = round(freshness, 3)

        # 6. Historical engagement signal (-0.3 - +0.8)
        eng_state = facts["engagement_state"]
        if eng_state == "high_intent":
            eng_score = 0.8
        elif eng_state == "engaged":
            eng_score = 0.55
        elif eng_state == "unresponsive":
            eng_score = -0.15 if kind not in HIGH_IMPACT_KINDS else 0.1
        else:
            eng_score = 0.2
        eng_score = round(eng_score, 3)

        # 7. Customer relevance (0.0 - 1.0)
        cust_rel = 0.0
        if customer:
            rel = customer.get("relationship") or {}
            visits = rel.get("visits_total") or 0
            cust_rel = 0.35
            if visits >= 3:
                cust_rel += 0.25
            if rel.get("services_received"):
                cust_rel += 0.2
            if payload.get("available_slots") or payload.get("molecule_list") or payload.get("wedding_date") or payload.get("next_session_options"):
                cust_rel += 0.2
            if customer.get("state") == "churned":
                cust_rel = max(0.1, cust_rel - 0.15)
            cust_rel = round(min(1.0, cust_rel), 3)

        total = round(
            merch_rel + trig_rel + cat_fit + freshness + urgency_score + eng_score + cust_rel,
            3,
        )
        return ScoreBreakdown(
            merchant_relevance=merch_rel,
            trigger_relevance=trig_rel,
            category_fit=cat_fit,
            freshness=freshness,
            urgency=urgency_score,
            engagement_signal=eng_score,
            customer_relevance=cust_rel,
            total=total,
        )

    @staticmethod
    def _build_reason_for_now(trigger: Dict[str, Any], facts: Dict[str, Any]) -> str:
        kind = trigger.get("kind", "general")
        payload = trigger.get("payload") or {}
        hours = facts.get("hours_to_expiry")
        if kind == "active_planning_intent":
            return "Merchant explicitly asked a planning follow-up; immediate response preserves momentum."
        if kind == "supply_alert":
            return "Active batch recall/safety alert requiring timely customer-protection action."
        if kind == "ipl_match_today":
            return "Match occurs today; recommendation is only actionable before kick-off."
        if kind == "regulation_change":
            dl = payload.get("deadline_iso")
            return f"Compliance change active with deadline {dl}." if dl else "Active regulatory compliance update."
        if kind == "chronic_refill_due":
            dt = payload.get("stock_runs_out_iso", "")[:10]
            return f"Permitted refill stock runs out on {dt}." if dt else "Scheduled chronic refill window is open."
        if kind == "recall_due":
            return f"Customer recall window is open (due {payload.get('due_date', 'soon')})."
        if kind == "perf_dip":
            metric = payload.get("metric", "calls")
            raw_dp = payload.get("delta_pct")
            if raw_dp is None:
                raw_dp = facts["delta_7d"].get(f"{metric}_pct")
            if isinstance(raw_dp, (int, float)):
                return f"Performance dropped {abs(raw_dp * 100):.0f}% in recent {payload.get('window', '7d')} window."
            return f"Recent {metric} dip detected in {payload.get('window', '7d')} window."
        if kind == "renewal_due":
            return f"Subscription has {payload.get('days_remaining', 'few')} days remaining."
        if hours is not None and hours <= 72:
            return f"Trigger expires in {max(1, int(hours))} hours."
        return f"Eligible {kind} trigger aligned with current merchant state."

    @staticmethod
    def _extract_key_facts(facts: Dict[str, Any]) -> Tuple[List[str], List[str]]:
        m_facts: List[str] = []
        perf = facts["performance"]
        if perf.get("views") is not None:
            m_facts.append(f"views_30d={perf['views']}")
        if perf.get("calls") is not None:
            m_facts.append(f"calls_30d={perf['calls']}")
        if perf.get("ctr") is not None:
            m_facts.append(f"ctr={perf['ctr']}")
        if facts["active_offers"]:
            m_facts.append(f"active_offer={facts['active_offers'][0].get('title')}")
        if facts["signals"]:
            m_facts.append(f"signals={facts['signals'][:3]}")

        c_facts: List[str] = [f"category={facts['category_slug']}"]
        if facts.get("peer_comparisons"):
            c_facts.append(f"peer_cmp={facts['peer_comparisons'][0]}")
        if facts.get("digest_item"):
            di = facts["digest_item"]
            c_facts.append(f"digest={di.get('id') or di.get('source') or di.get('title', '')[:40]}")
        return m_facts, c_facts

    def evaluate_triggers_with_records(
        self,
        available_trigger_ids: List[str],
        current_time_str: str,
    ) -> Tuple[List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]], str]], List[DecisionRecord]]:
        """Evaluate, filter, rank, and deduplicate triggers with full decision records."""
        now = parse_iso_utc(current_time_str) or datetime.now(timezone.utc)
        candidates: List[RankedCandidate] = []
        rejections: List[Dict[str, Any]] = []

        # Deduplicate trigger IDs in input deterministically while preserving first seen
        unique_trigger_ids = sorted(set(available_trigger_ids or []))

        for trigger_id in unique_trigger_ids:
            trigger = store.get("trigger", trigger_id)
            if not trigger:
                rejections.append({"trigger_id": trigger_id, "reason": "trigger_not_found"})
                continue

            # Ensure trigger id is consistent
            tid = trigger.get("id") or trigger_id
            payload = trigger.get("payload") or {}

            # Gate 1: Expiration
            expires_at = parse_iso_utc(trigger.get("expires_at"))
            if expires_at is not None and now >= expires_at:
                rejections.append({"trigger_id": tid, "reason": "expired"})
                continue

            # Gate 2: Suppression key
            suppression_key = trigger.get("suppression_key") or ""
            if suppression_key and suppression_manager.is_suppressed(suppression_key):
                rejections.append({"trigger_id": tid, "reason": "suppressed_key"})
                continue

            # Gate 3: Resolve merchant
            merchant_id = trigger.get("merchant_id") or payload.get("merchant_id")
            if not merchant_id:
                rejections.append({"trigger_id": tid, "reason": "missing_merchant_id"})
                continue

            if suppression_manager.is_trigger_dispatched(merchant_id, tid):
                rejections.append({"trigger_id": tid, "merchant_id": merchant_id, "reason": "already_dispatched"})
                continue

            # Gate 4: Opt-out / hostile / active wait backoff
            if suppression_manager.is_merchant_opted_out(merchant_id, now):
                rejections.append({"trigger_id": tid, "merchant_id": merchant_id, "reason": "merchant_opted_out"})
                continue

            if suppression_manager.is_merchant_waiting(merchant_id, now):
                rejections.append({"trigger_id": tid, "merchant_id": merchant_id, "reason": "merchant_in_backoff_wait"})
                continue

            merchant = store.get("merchant", merchant_id)
            if not merchant:
                rejections.append({"trigger_id": tid, "merchant_id": merchant_id, "reason": "merchant_not_found"})
                continue

            # Gate 5: Resolve category (with graceful unknown-category fallback)
            category_slug = merchant.get("category_slug") or merchant.get("category") or "general"
            category = store.get("category", category_slug)
            if not category:
                profile = CategoryIntelligence.get_profile(category_slug)
                category = {
                    "slug": category_slug,
                    "display_name": profile.display_name,
                    "voice": {"tone": profile.tone, "vocab_taboo": list(profile.base_taboos)},
                    "offer_catalog": [],
                    "peer_stats": {},
                    "digest": [],
                    "seasonal_beats": [],
                    "trend_signals": [],
                }

            # Gate 6: Customer scope & consent check
            customer_id = trigger.get("customer_id") or payload.get("customer_id")
            customer = None
            send_as = "vera"
            if trigger.get("scope") == "customer" or customer_id:
                send_as = "merchant_on_behalf"
                if customer_id:
                    customer = store.get("customer", customer_id)
                eligible, elig_reason = ContextIntelligence.check_customer_eligibility(trigger, merchant, customer)
                if not eligible:
                    rejections.append({
                        "trigger_id": tid,
                        "merchant_id": merchant_id,
                        "customer_id": customer_id,
                        "reason": elig_reason,
                    })
                    continue

            # Gate 7: Skip obviously mismatched placeholder triggers
            kind = trigger.get("kind", "general")
            is_placeholder = bool(payload.get("placeholder"))
            if is_placeholder and CategoryIntelligence.trigger_fit_multiplier(category_slug, kind) < 0.8:
                rejections.append({
                    "trigger_id": tid,
                    "merchant_id": merchant_id,
                    "reason": f"cross_category_mismatch:{kind}_for_{category_slug}",
                })
                continue

            facts = ContextIntelligence.build_fact_sheet(category, merchant, trigger, customer, now=now)
            score = self._score_candidate(category, merchant, trigger, customer, facts, now)
            candidates.append(
                RankedCandidate(
                    category=category,
                    merchant=merchant,
                    trigger=trigger,
                    customer=customer,
                    send_as=send_as,
                    merchant_id=merchant_id,
                    trigger_id=tid,
                    score=score,
                    facts=facts,
                )
            )

        # Group by merchant so we compare competing triggers and pick the single strongest one per merchant
        by_merchant: Dict[str, List[RankedCandidate]] = {}
        for cand in candidates:
            by_merchant.setdefault(cand.merchant_id, []).append(cand)

        winners: List[RankedCandidate] = []
        records: List[DecisionRecord] = []

        for merchant_id in sorted(by_merchant.keys()):
            group = by_merchant[merchant_id]
            # Deterministic ranking with stable tie-breaking:
            # 1. Total score desc
            # 2. Merchant relevance desc
            # 3. Trigger relevance desc
            # 4. Urgency desc
            # 5. Freshness desc
            # 6. Trigger ID asc
            group.sort(
                key=lambda c: (
                    -c.score.total,
                    -c.score.merchant_relevance,
                    -c.score.trigger_relevance,
                    -c.score.urgency,
                    -c.score.freshness,
                    c.trigger_id,
                )
            )
            best = group[0]
            # Restraint floor: don't emit weak spammy placeholder triggers below minimum quality
            if best.score.total < 2.2:
                rejections.append({
                    "trigger_id": best.trigger_id,
                    "merchant_id": merchant_id,
                    "reason": f"below_quality_threshold:{best.score.total}",
                })
                continue

            rejected_alts = [
                {
                    "trigger_id": alt.trigger_id,
                    "kind": alt.trigger.get("kind"),
                    "score": alt.score.total,
                    "reason": f"lower_rank_than_{best.trigger_id} ({alt.score.total} vs {best.score.total})",
                }
                for alt in group[1:]
            ]
            m_facts, c_facts = self._extract_key_facts(best.facts)
            if best.score.total >= 6.5 and not best.facts["is_placeholder_trigger"]:
                confidence = "high"
            elif best.score.total >= 4.5:
                confidence = "medium"
            else:
                confidence = "low"

            reason_sel = (
                f"Selected {best.trigger_id} ({best.trigger.get('kind')}) with score {best.score.total:.2f} "
                f"(merch_rel={best.score.merchant_relevance:.2f}, trig_rel={best.score.trigger_relevance:.2f}, "
                f"cat_fit={best.score.category_fit:.2f}, fresh={best.score.freshness:.2f}, urg={best.score.urgency:.2f})"
            )
            if rejected_alts:
                reason_sel += f"; beat {len(rejected_alts)} competing trigger(s) for {merchant_id}"

            decision_mode, recommended_action, related_signals = ContextIntelligence.derive_decision_directive(best.facts)
            record = DecisionRecord(
                merchant_id=merchant_id,
                selected_trigger_id=best.trigger_id,
                selected_kind=best.trigger.get("kind", "general"),
                send_as=best.send_as,
                score=best.score,
                relevant_merchant_facts=m_facts,
                relevant_category_facts=c_facts,
                rejected_alternatives=rejected_alts,
                reason_for_selection=reason_sel,
                reason_for_now=self._build_reason_for_now(best.trigger, best.facts),
                confidence=confidence,
                decision_mode=decision_mode,
                recommended_action=recommended_action,
                related_signals=related_signals,
            )
            best.decision_record = record
            winners.append(best)
            records.append(record)

        # Global deterministic ordering across merchants, capped at max_actions (20)
        winners.sort(
            key=lambda c: (
                -c.score.total,
                -c.score.urgency,
                -c.score.freshness,
                c.merchant_id,
                c.trigger_id,
            )
        )
        selected = winners[: self.max_actions]
        selected_records = [w.decision_record for w in selected if w.decision_record is not None]

        # Track overflow rejections if > max_actions
        for w in winners[self.max_actions :]:
            rejections.append({
                "trigger_id": w.trigger_id,
                "merchant_id": w.merchant_id,
                "reason": "tick_action_cap_reached",
            })

        self.last_decision_records = selected_records
        self.last_rejections = rejections

        resolved_tuples = [
            (w.category, w.merchant, w.trigger, w.customer, w.send_as)
            for w in selected
        ]
        return resolved_tuples, selected_records

    def evaluate_triggers(
        self,
        available_trigger_ids: List[str],
        current_time_str: str,
    ) -> List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]], str]]:
        """Backward-compatible wrapper returning resolved context tuples."""
        resolved, _ = self.evaluate_triggers_with_records(available_trigger_ids, current_time_str)
        return resolved


decision_engine = DecisionEngine()
