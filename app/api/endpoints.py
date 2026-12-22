import json
import time
from datetime import datetime, timezone
from typing import Any, List

from fastapi import APIRouter, Response, status

from app.models.schemas import (
    ActionModel,
    ContextPushConflictResponse,
    ContextPushErrorResponse,
    ContextPushRequest,
    ContextPushResponse,
    ReplyRequest,
    ReplyResponse,
    TeardownResponse,
    TickRequest,
    TickResponse,
)
from app.services.conversation_manager import conversation_manager
from app.services.decision_engine import decision_engine
from app.services.prompt_composer import PromptComposer
from app.services.reply_engine import ReplyEngine
from app.storage.context_store import VALID_SCOPES, store
from app.utils.llm_client import llm_client
from app.utils.suppression_manager import parse_iso_utc, suppression_manager

router = APIRouter()
START_TIME = time.monotonic()
SUBMITTED_AT = "2026-04-26T08:00:00Z"
MAX_CONTEXT_BYTES = 500 * 1024  # 500 KB per official spec
TICK_TIME_BUDGET_SECONDS = 22.0  # Safe margin below 30s judge timeout
REPLY_LLM_TIMEOUT_SECONDS = 10.0  # Safe margin below 30s judge timeout


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _unique_conversation_id(merchant_id: str, trigger_id: str) -> str:
    base = f"conv_{merchant_id}_{trigger_id}"
    candidate = base
    idx = 2
    while suppression_manager.is_conversation_id_used(candidate):
        candidate = f"{base}_{idx}"
        idx += 1
    suppression_manager.register_conversation_id(candidate)
    return candidate


@router.get("/healthz")
@router.get("/v1/healthz")
async def healthz():
    """Liveness probe. Always fast and reliable."""
    return {
        "status": "ok",
        "uptime_seconds": int(time.monotonic() - START_TIME),
        "contexts_loaded": store.get_counts(),
    }


@router.get("/metadata")
@router.get("/v1/metadata")
async def metadata():
    """Bot identity, model configuration, and architecture summary."""
    return {
        "team_name": "Arpit AI",
        "team_members": ["Arpit Raikwar"],
        "model": llm_client.active_model_name(),
        "approach": (
            "Hybrid deterministic + LLM architecture: Context & Category Intelligence -> "
            "Multi-factor Trigger Ranking with decision records & hard consent/suppression gates -> "
            "Trigger-specific composition with post-generation factual/taboo/CTA validation -> "
            "Deterministic-first multi-turn Conversation Engine."
        ),
        "contact_email": "arpitraikwar0106@gmail.com",
        "version": "2.0.0",
        "submitted_at": SUBMITTED_AT,
    }


@router.post("/v1/context", response_model=Any)
async def push_context(body: ContextPushRequest, response: Response):
    """Idempotent versioned context ingestion endpoint.

    - Invalid scope / version -> HTTP 400
    - Payload > 500 KB -> HTTP 400
    - Same version re-push -> HTTP 200 idempotent no-op (does not overwrite)
    - Higher version -> HTTP 200 atomic replacement
    - Lower version -> HTTP 409 stale_version
    """
    if body.scope not in VALID_SCOPES:
        response.status_code = status.HTTP_400_BAD_REQUEST
        return ContextPushErrorResponse(
            accepted=False,
            reason="invalid_scope",
            details=f"scope must be one of {sorted(VALID_SCOPES)}",
        )

    if body.version < 1:
        response.status_code = status.HTTP_400_BAD_REQUEST
        return ContextPushErrorResponse(
            accepted=False,
            reason="invalid_version",
            details="version must be >= 1",
        )

    try:
        payload_bytes = len(json.dumps(body.payload, ensure_ascii=False).encode("utf-8"))
    except Exception as exc:
        response.status_code = status.HTTP_400_BAD_REQUEST
        return ContextPushErrorResponse(
            accepted=False,
            reason="invalid_payload",
            details=str(exc),
        )

    if payload_bytes > MAX_CONTEXT_BYTES:
        response.status_code = status.HTTP_400_BAD_REQUEST
        return ContextPushErrorResponse(
            accepted=False,
            reason="payload_too_large",
            details=f"Payload size {payload_bytes} bytes exceeds 500 KB limit",
        )

    accepted, current_version, push_status = store.push(
        scope=body.scope,
        context_id=body.context_id,
        version=body.version,
        payload=body.payload,
    )
    if not accepted:
        response.status_code = status.HTTP_409_CONFLICT
        return ContextPushConflictResponse(
            accepted=False,
            reason="stale_version",
            current_version=current_version,
        )

    return ContextPushResponse(
        accepted=True,
        ack_id=f"ack_{body.context_id}_v{body.version}",
        stored_at=_utc_now_iso(),
    )


@router.post("/v1/tick", response_model=TickResponse)
async def tick(body: TickRequest):
    """Periodic wake-up endpoint with multi-factor ranking and strict latency budget."""
    tick_start = time.monotonic()
    resolved_candidates, decision_records = decision_engine.evaluate_triggers_with_records(
        body.available_triggers, body.now
    )
    actions: List[ActionModel] = []
    now_dt = parse_iso_utc(body.now)

    total_candidates = len(resolved_candidates)
    for idx, (category, merchant, trigger, customer, send_as) in enumerate(resolved_candidates):
        merchant_id = merchant["merchant_id"]
        trigger_id = trigger.get("id") or ""
        suppression_key = trigger.get("suppression_key") or f"{trigger.get('kind', 'msg')}:{merchant_id}:{trigger_id}"
        rec = decision_records[idx] if idx < len(decision_records) else None

        remaining = TICK_TIME_BUDGET_SECONDS - (time.monotonic() - tick_start)
        remaining_count = max(1, total_candidates - idx)
        # Share remaining budget fairly so every action stays well under 30s total
        per_action_timeout = max(0.0, min(8.0, (remaining - 1.5) / remaining_count))
        use_llm = llm_client.is_llm_enabled() and per_action_timeout >= 2.5

        composition = PromptComposer.compose_proactive(
            category=category,
            merchant=merchant,
            trigger=trigger,
            customer=customer,
            send_as=send_as,
            timeout=per_action_timeout,
            use_llm=use_llm,
            decision_reason=rec.reason_for_selection if rec else None,
            decision_mode=rec.decision_mode if rec else None,
            recommended_action=rec.recommended_action if rec else None,
            sim_now=body.now,
        )

        if not composition or not composition.get("body"):
            continue

        conversation_id = _unique_conversation_id(merchant_id, trigger_id)
        conversation_manager.get_or_create_conversation(
            conversation_id=conversation_id,
            merchant_id=merchant_id,
            customer_id=customer.get("customer_id") if customer else None,
            trigger_id=trigger_id,
            suppression_key=suppression_key,
            active_topic=trigger.get("kind", ""),
        )
        conversation_manager.add_message(
            conversation_id, send_as, composition["body"], cta=composition.get("cta", "")
        )

        suppression_manager.suppress(suppression_key)
        suppression_manager.mark_trigger_dispatched(merchant_id, trigger_id)
        suppression_manager.record_merchant_touch(merchant_id, at=now_dt)

        actions.append(
            ActionModel(
                conversation_id=conversation_id,
                merchant_id=merchant_id,
                customer_id=customer.get("customer_id") if customer else None,
                send_as=send_as,
                trigger_id=trigger_id,
                template_name=composition.get("template_name") or "vera_generic_v1",
                template_params=composition.get("template_params")
                or [merchant.get("identity", {}).get("owner_first_name", "Partner")],
                body=composition["body"],
                cta=composition.get("cta", "binary_yes_no"),
                suppression_key=suppression_key,
                rationale=composition.get("rationale", "Proactive context-grounded action."),
            )
        )

    return TickResponse(actions=actions)


@router.post("/v1/reply", response_model=ReplyResponse)
async def reply(body: ReplyRequest):
    """Receive a merchant or customer reply and return the next move synchronously."""
    res = ReplyEngine.process_reply(
        conversation_id=body.conversation_id,
        merchant_id=body.merchant_id or "",
        customer_id=body.customer_id,
        from_role=body.from_role,
        message=body.message,
        turn_number=body.turn_number,
        received_at=body.received_at,
        timeout=REPLY_LLM_TIMEOUT_SECONDS,
    )
    action = res.get("action", "send")
    return ReplyResponse(
        action=action,
        body=res.get("body") if action == "send" else None,
        cta=res.get("cta") if action == "send" else None,
        wait_seconds=res.get("wait_seconds") if action == "wait" else None,
        rationale=res.get("rationale", "Advanced conversation turn."),
    )


@router.post("/v1/teardown", response_model=TeardownResponse)
async def teardown():
    """Optional end-of-test cleanup endpoint (challenge-testing-brief.md §11)."""
    store.clear()
    suppression_manager.clear()
    conversation_manager.clear()
    return TeardownResponse(status="cleared", cleared_at=_utc_now_iso())
