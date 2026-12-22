"""Official challenge submission entrypoint (`bot.py`).

Implements:
    compose(category: dict, merchant: dict, trigger: dict, customer: dict | None = None) -> dict
and re-exports the FastAPI `app` so `uvicorn bot:app --host 0.0.0.0 --port 8080` works directly.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

from app.services.context_intelligence import ContextIntelligence
from app.services.prompt_composer import PromptComposer
from main import app  # noqa: F401 — enables `uvicorn bot:app`


def compose(
    category: Dict[str, Any],
    merchant: Dict[str, Any],
    trigger: Dict[str, Any],
    customer: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compose a grounded, validated WhatsApp message from the 4 context layers.

    Returns a dict containing the exact required keys:
        body, cta, send_as, suppression_key, rationale
    """
    use_llm = os.environ.get("BOT_USE_LLM", "true").lower() == "true"
    send_as = ContextIntelligence.resolve_send_as(trigger, customer)
    result = PromptComposer.compose_proactive(
        category=category,
        merchant=merchant,
        trigger=trigger,
        customer=customer,
        send_as=send_as,
        timeout=8.0,
        use_llm=use_llm,
    )
    return {
        "body": result["body"],
        "cta": result["cta"],
        "send_as": result["send_as"],
        "suppression_key": result["suppression_key"],
        "rationale": result["rationale"],
    }
