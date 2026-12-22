#!/usr/bin/env python3
"""Generate submission.jsonl containing the exact 30 canonical test pairs."""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bot
from dataset import generate_dataset


def main() -> None:
    use_llm = os.environ.get("SUBMISSION_USE_LLM", "false").lower() == "true"
    os.environ["BOT_USE_LLM"] = "true" if use_llm else "false"

    rnd = random.Random(generate_dataset.SEED)
    seed_dir = ROOT / "dataset"
    categories = {}
    for f in (seed_dir / "categories").glob("*.json"):
        with open(f, encoding="utf-8") as fp:
            data = json.load(fp)
            categories[data["slug"]] = data
    with open(seed_dir / "merchants_seed.json", encoding="utf-8") as fp:
        m_seeds = json.load(fp)["merchants"]
    with open(seed_dir / "customers_seed.json", encoding="utf-8") as fp:
        c_seeds = json.load(fp)["customers"]
    with open(seed_dir / "triggers_seed.json", encoding="utf-8") as fp:
        t_seeds = json.load(fp)["triggers"]
    merchants = generate_dataset.expand_merchants(m_seeds, rnd)
    customers = generate_dataset.expand_customers(c_seeds, merchants, rnd)
    triggers = generate_dataset.expand_triggers(t_seeds, merchants, customers, rnd)

    m_map = {m["merchant_id"]: m for m in merchants}
    c_map = {c["customer_id"]: c for c in customers}
    t_map = {t["id"]: t for t in triggers}

    by_kind = {}
    for t in triggers:
        by_kind.setdefault(t["kind"], []).append(t)

    pairs = []
    tid = 1
    for kind, ts in sorted(by_kind.items()):
        for t in ts[:2]:
            pairs.append({
                "test_id": f"T{tid:02d}",
                "trigger_id": t["id"],
                "merchant_id": t["merchant_id"],
                "customer_id": t.get("customer_id"),
            })
            tid += 1
            if len(pairs) >= 30:
                break
        if len(pairs) >= 30:
            break

    out_path = ROOT / "submission.jsonl"
    with out_path.open("w", encoding="utf-8") as fp:
        for pair in pairs:
            trigger = t_map[pair["trigger_id"]]
            merchant = m_map[pair["merchant_id"]]
            customer = c_map.get(pair["customer_id"]) if pair["customer_id"] else None
            category = categories[merchant["category_slug"]]
            composed = bot.compose(category, merchant, trigger, customer)
            row = {"test_id": pair["test_id"], **composed}
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(pairs)} entries to {out_path} (use_llm={use_llm})")


if __name__ == "__main__":
    main()
