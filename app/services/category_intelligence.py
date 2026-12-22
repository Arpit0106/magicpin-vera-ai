from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set


@dataclass(frozen=True)
class CategoryProfile:
    slug: str
    display_name: str
    tone: str
    register: str
    salutation_style: str  # "doctor", "first_name", "namaste_or_first"
    focus_areas: List[str]
    allowed_vocab: List[str]
    base_taboos: List[str]
    customer_tone: str
    medical_caution: bool = False
    preferred_cta_map: Dict[str, str] = field(default_factory=dict)
    trigger_relevance_boost: Dict[str, float] = field(default_factory=dict)


CATEGORY_PROFILES: Dict[str, CategoryProfile] = {
    "dentists": CategoryProfile(
        slug="dentists",
        display_name="Dentists",
        tone="clinical, collegial, peer-to-peer, evidence-led",
        register="respectful_collegial",
        salutation_style="doctor",
        focus_areas=["appointments", "recalls", "patient retention", "treatment follow-ups", "compliance"],
        allowed_vocab=[
            "fluoride varnish", "scaling", "caries", "occlusion", "bruxism",
            "endodontic", "periodontal", "implant", "aligner", "OPG", "IOPA", "RCT", "CAD/CAM",
        ],
        base_taboos=["guaranteed", "100% safe", "completely cure", "miracle", "best in city", "doctor approved"],
        customer_tone="warm-clinical, reassuring, zero overclaims",
        medical_caution=True,
        preferred_cta_map={
            "research_digest": "open_ended",
            "regulation_change": "binary_yes_no",
            "recall_due": "multi_choice_slot",
            "competitor_opened": "binary_yes_no",
            "cde_opportunity": "binary_yes_no",
        },
        trigger_relevance_boost={
            "regulation_change": 1.15,
            "research_digest": 1.15,
            "recall_due": 1.15,
            "cde_opportunity": 1.05,
            "perf_dip": 1.05,
            "chronic_refill_due": -0.35,  # wrong vertical for typical dental practice
        },
    ),
    "salons": CategoryProfile(
        slug="salons",
        display_name="Salons & Beauty",
        tone="warm, practical, visual, service-oriented",
        register="approachable_expert",
        salutation_style="first_name",
        focus_areas=["repeat visits", "rebooking", "seasonal services", "bridal packages", "offer utilization"],
        allowed_vocab=[
            "balayage", "highlights", "keratin", "smoothening", "hair spa",
            "manicure", "pedicure", "facial", "bridal trial", "walk-in",
        ],
        base_taboos=["guaranteed glow", "permanent results", "instant transformation", "miracle", "best in city"],
        customer_tone="warm, celebratory, helpful, stylist-personal",
        medical_caution=False,
        preferred_cta_map={
            "wedding_package_followup": "binary_yes_no",
            "curious_ask_due": "open_ended",
            "festival_upcoming": "binary_yes_no",
            "appointment_tomorrow": "binary_confirm_cancel",
        },
        trigger_relevance_boost={
            "wedding_package_followup": 1.20,
            "festival_upcoming": 1.10,
            "curious_ask_due": 1.10,
            "appointment_tomorrow": 1.10,
            "customer_lapsed_soft": 1.10,
            "chronic_refill_due": -0.40,
        },
    ),
    "restaurants": CategoryProfile(
        slug="restaurants",
        display_name="Restaurants & Cafes",
        tone="operator-to-operator, fast-paced, concise, demand-aware",
        register="fellow_operator",
        salutation_style="first_name",
        focus_areas=["orders", "repeat customers", "menu discovery", "peak/off-peak demand", "delivery speed"],
        allowed_vocab=[
            "footfall", "covers", "AOV", "table turnover", "reservations",
            "weekend brunch", "happy hour", "thali", "delivery", "dine-in",
        ],
        base_taboos=["best food in city", "guaranteed packed house", "miracle marketing", "viral guarantee"],
        customer_tone="crisp, appetizing, practical, quick-order",
        medical_caution=False,
        preferred_cta_map={
            "ipl_match_today": "binary_yes_no",
            "active_planning_intent": "binary_yes_no",
            "review_theme_emerged": "binary_yes_no",
            "milestone_reached": "binary_yes_no",
        },
        trigger_relevance_boost={
            "ipl_match_today": 1.25,
            "active_planning_intent": 1.20,
            "review_theme_emerged": 1.15,
            "milestone_reached": 1.05,
            "festival_upcoming": 1.05,
            "chronic_refill_due": -0.45,
        },
    ),
    "gyms": CategoryProfile(
        slug="gyms",
        display_name="Gyms & Fitness",
        tone="energetic, disciplined, coach-to-operator, data-grounded",
        register="coach_to_operator",
        salutation_style="first_name",
        focus_areas=["membership renewals", "attendance", "trial conversions", "member retention", "class density"],
        allowed_vocab=[
            "footfall", "membership churn", "PT sessions", "trial-to-paid",
            "HIIT", "yoga", "pilates", "strength", "attendance", "retention",
        ],
        base_taboos=["guaranteed weight loss", "shred in 7 days", "miracle transformation", "fastest results"],
        customer_tone="encouraging, no-shame, no-pressure, goal-aligned",
        medical_caution=False,
        preferred_cta_map={
            "seasonal_perf_dip": "binary_yes_no",
            "customer_lapsed_hard": "binary_yes_no",
            "trial_followup": "binary_yes_no",
            "active_planning_intent": "binary_yes_no",
        },
        trigger_relevance_boost={
            "active_planning_intent": 1.20,
            "customer_lapsed_hard": 1.15,
            "trial_followup": 1.15,
            "seasonal_perf_dip": 1.10,
            "perf_spike": 1.05,
            "festival_upcoming": 0.90,
            "chronic_refill_due": -0.40,
        },
    ),
    "pharmacies": CategoryProfile(
        slug="pharmacies",
        display_name="Pharmacies & Medical Stores",
        tone="utility-first, trustworthy, precise, compliance-aware",
        register="neighbourhood_pharmacist",
        salutation_style="namaste_or_first",
        focus_areas=["permitted refills", "repeat purchases", "batch recalls", "availability", "delivery reliability"],
        allowed_vocab=[
            "OTC", "Schedule H", "Schedule H1", "generic", "branded",
            "molecule", "MRP", "batch", "sub-potency", "repeat-Rx", "refill",
        ],
        base_taboos=[
            "miracle cure", "guaranteed result", "100% safe", "completely cure",
            "cures diabetes", "cures cancer", "doctor recommended", "best price",
        ],
        customer_tone="respectful, precise, senior-friendly, dosage-safe",
        medical_caution=True,
        preferred_cta_map={
            "supply_alert": "binary_yes_no",
            "chronic_refill_due": "binary_confirm_cancel",
            "category_seasonal": "binary_yes_no",
            "gbp_unverified": "binary_yes_no",
        },
        trigger_relevance_boost={
            "supply_alert": 1.35,
            "chronic_refill_due": 1.20,
            "category_seasonal": 1.10,
            "gbp_unverified": 1.10,
            "regulation_change": 1.15,
        },
    ),
}

DEFAULT_PROFILE = CategoryProfile(
    slug="general",
    display_name="Local Business",
    tone="practical, respectful, peer-to-peer",
    register="helpful_partner",
    salutation_style="first_name",
    focus_areas=["customer retention", "visibility", "offer utilization", "profile health"],
    allowed_vocab=["bookings", "views", "calls", "repeat customers", "Google profile"],
    base_taboos=["guaranteed", "miracle", "100% safe", "best in city"],
    customer_tone="warm, helpful, concise",
    medical_caution=False,
    preferred_cta_map={},
    trigger_relevance_boost={},
)


class CategoryIntelligence:
    """Category-specific voice, strategy, taboos, and trigger-fit rules."""

    @staticmethod
    def get_profile(category_slug: Optional[str]) -> CategoryProfile:
        if not category_slug:
            return DEFAULT_PROFILE
        return CATEGORY_PROFILES.get(category_slug.strip().lower(), DEFAULT_PROFILE)

    @staticmethod
    def get_taboos(category: Dict[str, Any]) -> List[str]:
        slug = (category or {}).get("slug", "")
        profile = CategoryIntelligence.get_profile(slug)
        voice = (category or {}).get("voice", {}) or {}
        raw_taboos = voice.get("vocab_taboo") or voice.get("taboos") or []
        combined: List[str] = []
        seen = set()
        for t in list(raw_taboos) + list(profile.base_taboos):
            if not isinstance(t, str):
                continue
            # Strip explanatory parentheticals like "FDA-approved (use only when...)"
            cleaned = t.split("(")[0].strip()
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                combined.append(cleaned)
        return combined

    @staticmethod
    def format_merchant_salutation(category_slug: str, owner_first_name: str, merchant_name: str) -> str:
        """Format owner greeting cleanly without double 'Dr. Dr.' prefixes."""
        profile = CategoryIntelligence.get_profile(category_slug)
        name = (owner_first_name or "").strip()
        if not name:
            return f"{merchant_name} team" if merchant_name else "Partner"
        if profile.salutation_style == "doctor":
            if name.lower().startswith("dr.") or name.lower().startswith("dr "):
                # Normalize "Dr Asha" -> "Dr. Asha"
                bare = name[3:].lstrip(". ").strip()
                return f"Dr. {bare}" if bare else "Doc"
            return f"Dr. {name}"
        return name

    @staticmethod
    def format_customer_salutation(
        category_slug: str,
        customer_name: str,
        customer: Optional[Dict[str, Any]],
        use_hinglish: bool,
    ) -> str:
        raw = (customer_name or "").strip()
        if not raw or "walk-in" in raw.lower() or "no profile" in raw.lower():
            return "Namaste" if use_hinglish else "Hi"
        # Handle "(parent: Sneha)" -> "Hi Sneha"
        if "parent:" in raw.lower():
            parts = raw.split("parent:", 1)
            parent_name = parts[1].strip(" )")
            if parent_name:
                return f"Hi {parent_name}"
        prefs = (customer or {}).get("preferences", {}) or {}
        ident = (customer or {}).get("identity", {}) or {}
        channel = str(prefs.get("channel", "")).lower()
        if category_slug == "pharmacies" and (ident.get("senior_citizen") or "via_son" in channel or "via_parent" in channel):
            return "Namaste"
        return f"Hi {raw}"

    @staticmethod
    def trigger_fit_multiplier(category_slug: str, trigger_kind: str) -> float:
        profile = CategoryIntelligence.get_profile(category_slug)
        boost = profile.trigger_relevance_boost.get(trigger_kind, 1.0)
        return max(0.3, boost)

    @staticmethod
    def preferred_cta(category_slug: str, trigger_kind: str, send_as: str) -> str:
        profile = CategoryIntelligence.get_profile(category_slug)
        if trigger_kind in profile.preferred_cta_map:
            return profile.preferred_cta_map[trigger_kind]
        if send_as == "merchant_on_behalf":
            if trigger_kind in ("recall_due", "appointment_tomorrow"):
                return "multi_choice_slot"
            if trigger_kind == "chronic_refill_due":
                return "binary_confirm_cancel"
            return "binary_yes_no"
        if trigger_kind in ("research_digest", "curious_ask_due"):
            return "open_ended"
        return "binary_yes_no"
