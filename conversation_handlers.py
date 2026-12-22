"""Multi-turn conversation handler interface (challenge-brief.md §7.4)."""

from __future__ import annotations

from typing import Any, Dict

from app.services.reply_engine import ReplyEngine


def respond(state: Dict[str, Any], merchant_message: str) -> Dict[str, Any]:
    """Given conversation state and the merchant's latest message, return next reply."""
    conversation_id = state.get("conversation_id", "conv_standalone")
    merchant_id = state.get("merchant_id", "")
    customer_id = state.get("customer_id")
    from_role = state.get("from_role", "merchant")
    turn_number = int(state.get("turn_number", 1))
    return ReplyEngine.process_reply(
        conversation_id=conversation_id,
        merchant_id=merchant_id,
        customer_id=customer_id,
        from_role=from_role,
        message=merchant_message,
        turn_number=turn_number,
        received_at=state.get("received_at"),
    )
