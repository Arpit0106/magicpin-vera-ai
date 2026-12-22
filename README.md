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

## Five Evaluation Dimensions

1. **Decision Quality** — Multi-factor deterministic ranking (merchant relevance, trigger relevance, category fit, freshness, urgency capped at `1.5`, engagement signal, customer relevance) with explicit `decision_mode`, `recommended_action`, and `rejected_alternatives` in `DecisionRecord`.
2. **Specificity** — Grounded strictly in verified numbers, dates, peer benchmarks, active offers, customer history, review quotes, and source-cited digest items. Zero fabricated claims.
3. **Category Fit** — Distinct tone, vocabulary, taboos, CTA patterns, and salutation rules for `dentists`, `salons`, `restaurants`, `gyms`, and `pharmacies`, plus safe unknown-category fallback.
4. **Merchant Fit** — Uses merchant performance deltas, peer gaps (`views`/`calls`/`CTR`/`retention`), active vs expired offers, customer roster aggregates, and language preference.
5. **Engagement Compulsion** — One concrete reason to act now, an explicit low-risk recommendation, and one clear primary CTA (`binary_yes_no`, `binary_confirm_cancel`, `multi_choice_slot`, or `open_ended`).

## Verified Results (Local)

- **Unit & regression tests** (`python -m unittest discover -s tests -v`): **22 / 22 `OK`** (verified under both UTF-8 and Windows `cp1252` modes).
- **Official `judge_simulator.py` scenario suite** (Ollama `llama3`): **4 / 4 `[PASS]`** (`warmup`, `auto_reply`, `intent`, `hostile`).
- **5-pass local 5-dimension evaluation** (70 scores, simulated time `2026-04-26T10:35:00Z`, all 4 context scopes loaded, deterministic bot mode, Ollama `llama3` scorer, **0 penalties**, **0 parse fallbacks**):
  - Specificity: **8.10 / 10** (`stdev 0.04`)
  - Category Fit: **8.87 / 10** (`stdev 0.06`)
  - Merchant Fit: **8.69 / 10** (`stdev 0.19`)
  - Decision Quality: **7.13 / 10** (`stdev 0.30`)
  - Engagement Compulsion: **7.56 / 10** (`stdev 0.16`)
  - **Total: 40.34 ± 0.29 / 50** (range `40.00–40.71`; note: local 8B `llama3` benchmark only, not an official competition score).
- **Measured `/v1/tick` latency**: ~`2.05s` per tick (vs 30s judge timeout).
- **Canonical submission**: `submission.jsonl` (30 validated entries).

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
