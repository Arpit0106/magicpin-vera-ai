from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from app.services.category_intelligence import CategoryIntelligence
from app.services.context_intelligence import ContextIntelligence

VALID_CTAS = frozenset({
    "open_ended",
    "binary_yes_no",
    "binary_confirm_cancel",
    "multi_choice_slot",
    "none",
})

VALID_SEND_AS = frozenset({"vera", "merchant_on_behalf"})

URL_PATTERN = re.compile(
    r"(?:https?://|www\.)\S+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|in|org|net|io|co|ly|me|app)(?:/\S*)?",
    re.IGNORECASE,
)

GENERIC_FILLER_PATTERNS = [
    r"i hope you(?:'re| are) doing well",
    r"i'm reaching out today",
    r"increase your sales",
    r"boost your business today",
    r"amazing deal",
    r"huge discount",
    r"don't miss this incredible",
    r"let me know if (?:you are |you're )?interested",
]

FABRICATED_OFFER_PATTERNS = [
    r"\bfree for life\b",
    r"\bguaranteed roi\b",
    r"\blast\s+\d+\s+minutes?\s+only\b",
]

COMPETING_CTA_PATTERNS = [
    re.compile(r"reply\s+yes\b.*\bno\b.*\bmaybe\b", re.IGNORECASE | re.DOTALL),
    re.compile(r"\breply\s+yes\b.*\breply\s+confirm\b", re.IGNORECASE | re.DOTALL),
    re.compile(r"\breply\s+1\b.*\breply\s+yes\b", re.IGNORECASE | re.DOTALL),
]

MEDICAL_OVERCLAIM_PATTERNS = [
    r"\bcures?\s+(?:diabetes|cancer|bp|hypertension|cavities|caries)\b",
    r"\b100%\s*(?:safe|effective|guaranteed|cure)\b",
    r"\bno side effects\b",
    r"\bpermanently\s+(?:cures?|eliminates?|removes?)\b",
]


class MessageValidator:
    """Deterministic post-generation validator and sanitizer for outbound messages."""

    @staticmethod
    def sanitize_body(body: str) -> str:
        if not body:
            return ""
        text = str(body).strip()
        # Hard constraint: strip any accidental URLs
        text = URL_PATTERN.sub("", text)
        # Prevent "Dr. Dr. Asha"
        text = re.sub(r"\bDr\.\s+Dr\.?\s+", "Dr. ", text, flags=re.IGNORECASE)
        # Collapse extra spaces (preserve intentional single newlines)
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Strip trailing orphan punctuation left after URL removal
        text = re.sub(r"(?:Read more|Link|Check here):\s*$", "", text, flags=re.IGNORECASE).strip()
        return text

    @staticmethod
    def normalize_cta(cta: Optional[str], fallback: str = "binary_yes_no") -> str:
        if not cta:
            return fallback
        val = str(cta).strip().lower()
        if val in VALID_CTAS:
            return val
        if "confirm" in val:
            return "binary_confirm_cancel"
        if "slot" in val or "choice" in val:
            return "multi_choice_slot"
        if "yes" in val or "binary" in val:
            return "binary_yes_no"
        if "open" in val:
            return "open_ended"
        if "none" in val:
            return "none"
        return fallback

    @staticmethod
    def _check_numeric_grounding(body: str, grounding_nums: Set[str]) -> List[str]:
        """Flag specific multi-digit numbers or percentages absent from context."""
        issues: List[str] = []
        # Skip phone-like placeholder strings and common template refs
        scrubbed = re.sub(r"Reply\s+[123]\b", "", body, flags=re.IGNORECASE)
        # Look for percentages or ₹ prices or 3+ digit numbers
        for match in re.finditer(r"(?:₹\s*)?(\d+(?:,\d+)*(?:\.\d+)?)\s*%?", scrubbed):
            raw = match.group(1).replace(",", "")
            try:
                num_val = float(raw)
            except ValueError:
                continue
            # Ignore small conversational numbers / times / single-digit days
            if num_val <= 20 and "%" not in match.group(0) and "₹" not in match.group(0):
                continue
            # Check exact or rounded match
            if raw in grounding_nums:
                continue
            int_str = str(int(round(num_val)))
            if int_str in grounding_nums:
                continue
            if f"{num_val:.1f}" in grounding_nums:
                continue
            # Handle 4999 vs 4,999 or currency-adjacent
            issues.append(f"ungrounded_number:{match.group(0).strip()}")
        return issues

    @staticmethod
    def validate(
        message: Dict[str, Any],
        category: Dict[str, Any],
        merchant: Dict[str, Any],
        trigger: Dict[str, Any],
        customer: Optional[Dict[str, Any]] = None,
        previous_bodies: Optional[List[str]] = None,
        strict_grounding: bool = True,
    ) -> Tuple[bool, List[str], Dict[str, Any]]:
        """Validate a composed message dict.

        Returns:
            (is_valid, issues, sanitized_message)
        """
        issues: List[str] = []
        sanitized = dict(message or {})

        body_raw = str(sanitized.get("body") or "")
        if URL_PATTERN.search(body_raw):
            issues.append("url_removed_from_body")
        body = MessageValidator.sanitize_body(body_raw)
        sanitized["body"] = body

        if not body:
            issues.append("empty_body")
            return False, issues, sanitized

        # Enforce send_as
        expected_send_as = ContextIntelligence.resolve_send_as(trigger, customer)
        send_as = sanitized.get("send_as") or expected_send_as
        if send_as not in VALID_SEND_AS or send_as != expected_send_as:
            sanitized["send_as"] = expected_send_as

        # Enforce CTA enum
        cat_slug = (category or {}).get("slug") or (merchant or {}).get("category_slug") or "general"
        preferred_cta = CategoryIntelligence.preferred_cta(
            cat_slug, trigger.get("kind", "general"), expected_send_as
        )
        sanitized["cta"] = MessageValidator.normalize_cta(sanitized.get("cta"), preferred_cta)

        # Ensure suppression_key and rationale
        if not sanitized.get("suppression_key"):
            sanitized["suppression_key"] = trigger.get("suppression_key") or f"{trigger.get('kind', 'msg')}:{merchant.get('merchant_id', '')}:{trigger.get('id', '')}"
        if not sanitized.get("rationale"):
            sanitized["rationale"] = f"Grounded {trigger.get('kind', 'general')} message for {merchant.get('merchant_id', 'merchant')}."

        body_lower = body.lower()

        # Check category taboo words
        taboos = CategoryIntelligence.get_taboos(category)
        for taboo in taboos:
            t_low = taboo.lower().strip()
            if t_low and len(t_low) >= 4 and re.search(rf"\b{re.escape(t_low)}\b", body_lower):
                issues.append(f"taboo_phrase:{taboo}")

        # Check medical overclaims
        profile = CategoryIntelligence.get_profile(cat_slug)
        if profile.medical_caution:
            for pat in MEDICAL_OVERCLAIM_PATTERNS:
                if re.search(pat, body_lower):
                    issues.append("unsupported_medical_claim")
                    break

        # Check generic filler preambles
        for pat in GENERIC_FILLER_PATTERNS:
            if re.search(pat, body_lower):
                issues.append(f"generic_filler:{pat}")

        # Check competing CTAs
        if any(pat.search(body_lower) for pat in COMPETING_CTA_PATTERNS):
            issues.append("competing_ctas")

        # Check contradictory CTA (declaring 'none' while asking user to reply)
        if sanitized["cta"] == "none" and re.search(r"\breply\s+(?:yes|confirm|1)\b", body_lower):
            issues.append("contradictory_cta")

        # Check fabricated urgency/discount overclaims
        for pat in FABRICATED_OFFER_PATTERNS:
            if re.search(pat, body_lower):
                issues.append(f"unsupported_offer_or_urgency:{pat}")
                break

        # Anti-repetition check
        if previous_bodies:
            norm_new = re.sub(r"\s+", " ", body_lower).strip()
            for prev in previous_bodies:
                if re.sub(r"\s+", " ", str(prev).lower()).strip() == norm_new:
                    issues.append("duplicate_body_verbatim")
                    break

        # Check expired offers mistakenly pitched as active
        expired_titles = [
            str(o.get("title", "")).strip()
            for o in (merchant or {}).get("offers", [])
            if o.get("status") in ("expired", "paused", "inactive") and o.get("title")
        ]
        active_titles_low = {
            str(o.get("title", "")).strip().lower()
            for o in (merchant or {}).get("offers", [])
            if o.get("status") == "active" and o.get("title")
        }
        for exp_title in expired_titles:
            t_low = exp_title.lower()
            if t_low not in active_titles_low and len(t_low) >= 6 and t_low in body_lower:
                # Only flag if not explicitly framed as expired/previous/ended
                if not re.search(r"\b(?:expired|ended|previous|paused|past)\b", body_lower):
                    issues.append(f"expired_offer_pitched:{exp_title}")

        # Factual numeric grounding check (for LLM outputs)
        if strict_grounding:
            grounding_nums = ContextIntelligence.build_grounding_numbers(
                category, merchant, trigger, customer
            )
            num_issues = MessageValidator._check_numeric_grounding(body, grounding_nums)
            issues.extend(num_issues)

        # Fatal issues require regeneration or deterministic fallback
        fatal = [
            i for i in issues
            if i != "url_removed_from_body"
        ]
        return len(fatal) == 0, issues, sanitized
