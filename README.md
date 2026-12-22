# magicpin Vera AI Challenge — Upgraded Hybrid Bot (v2.0)

A deterministic-first, hybrid AI merchant assistant implementing the 4-context composition framework (`CategoryContext`, `MerchantContext`, `TriggerContext`, `CustomerContext`) with principled multi-factor trigger ranking, post-generation factual/policy validation, and stateful multi-turn conversation handling.

## Architecture

> **Python decides WHAT, WHEN, and WHETHER to send. AI improves HOW to communicate.**

1. **Context Intelligence** (`app/services/context_intelligence.py`) — Normalizes all 4 context layers, resolves `top_item_id` / `digest_item_id` / `alert_id` references (including mid-test adaptive injections), computes peer benchmarks, enforces customer consent/reachability gates, honors customer-level `language_pref`, and builds a numeric grounding index.
2. **Category Intelligence** (`app/services/category_intelligence.py`) — Distinct strategies, tone, allowed vocabulary, taboos, salutation rules (prevents `"Dr. Dr."`), CTA defaults, and trigger-fit multipliers for `dentists`, `salons`, `restaurants`, `gyms`, `pharmacies`, plus an unknown-category fallback.
3. **Decision & Trigger Ranking Engine** (`app/services/decision_engine.py`) — Replaces urgency-only sorting with deterministic multi-factor scoring (`merchant_relevance`, `trigger_relevance`, `category_fit`, `freshness`, `urgency` capped at 1.5, `engagement_signal`, `customer_relevance`) and hard gates (expiry, suppression, opt-outs, backoff windows, customer consent, cross-category placeholder mismatch, 20-action tick cap). Produces structured `DecisionRecord`s with selected facts, rejected alternatives, reason for selection, reason for now, and confidence.
4. **Message Composer & Validator** (`app/services/prompt_composer.py`, `app/services/message_validator.py`) — Builds compact, fact-grounded LLM prompts (`temperature=0`, `seed=42` where supported), validates outputs deterministically (zero URLs, category taboos, medical overclaims, generic filler, competing CTAs, verbatim repetition, ungrounded numbers) with one corrective retry, and falls back immediately to a rich, trigger-specific deterministic composer covering every trigger kind.
5. **Conversation Engine** (`app/services/reply_engine.py`, `app/services/conversation_manager.py`, `conversation_handlers.py`) — Deterministic-first handling for hostile/opt-out (suppresses future merchant ticks for 30 days), auto-replies (pattern + duplicate escalation: prompt -> wait 4h -> end), intent transitions (immediate action draft + `CONFIRM`, zero qualifying regression), duplicate-confirmation prevention, wait/backoff, out-of-scope redirects, price objections, human handoffs, and LLM-assisted grounded Q&A.
6. **Versioned State & API Layer** (`app/storage/context_store.py`, `app/utils/suppression_manager.py`, `app/api/endpoints.py`) — Thread-safe `(scope, context_id)` store with true idempotent same-version no-ops, atomic higher-version replacement, HTTP 409 on stale versions, HTTP 400 on invalid scope/version/>500KB payloads, strict tick/reply latency budgets (<30s), and `POST /v1/teardown`.

## Endpoints

- `GET /v1/healthz` (and `/healthz`)
- `GET /v1/metadata` (and `/metadata`)
- `POST /v1/context`
- `POST /v1/tick`
- `POST /v1/reply`
- `POST /v1/teardown`

## Running Locally

```bash
pip install -r requirements.txt
# Set credentials in environment variables only (see .env.example)
uvicorn main:app --host 0.0.0.0 --port 8080
```

Generate the 30 canonical submission entries and run tests:

```bash
python scripts/generate_submission.py
python -m unittest discover -s tests -v
python judge_simulator.py
```

## Tradeoffs & Additional Context

- **Safety over raw throughput**: `LLMClient` enforces per-request timeouts derived from a 22s tick budget and falls back cleanly to grounded deterministic drafts rather than risking a 30s judge timeout.
- **Zero URLs enforced**: While the main brief notes URLs can add value, `examples/api-call-examples.md` explicitly penalizes URLs (-3 per URL), so the validator strips URLs universally.
- **Additional context that would help most**: live merchant booking-slot calendars, verified offer redemption history, and per-customer dispensed batch IDs (to avoid estimating affected chronic-Rx counts during recalls).

## Deployment

Configured for Render via `render.yaml` (`uvicorn main:app --host 0.0.0.0 --port $PORT`, health check `/v1/healthz`). Set `OPENAI_API_KEY` (or another provider's key) strictly in platform environment variables.
