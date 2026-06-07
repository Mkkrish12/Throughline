"""
Archetype 2 — Hop Chain

Money moves A→B→C→D→E in a directed line (never cycling back).
Each leg is a separate p2p_transfer. No account touches the same counterparty
twice, so no simple cycle detector catches it.

- Total end-to-end: $2,000–$8,000 but each leg is $300–$800
- Chain length: 4–7 hops

Difficulty:
  easy   — all hops happen on the same or adjacent days
  medium — 1-day gaps between hops
  hard   — 2–3 day delays between hops + mix legitimate transactions into each
            account to bury the chain
"""

from __future__ import annotations

import datetime
import math
from typing import Any, Dict, List, Tuple

import numpy as np

ARCHETYPE_NAME = "hop_chain"
RING_ID_PREFIX = "HC"

AMOUNT_MIN = 300.0
AMOUNT_MAX = 800.0

COVER_MERCHANT_CATS = ["grocery", "dining", "retail", "fuel", "services"]


def generate(
    accounts: List[Dict[str, Any]],
    n_fraud_txns: int,
    start_date: datetime.datetime,
    end_date: datetime.datetime,
    difficulty: str,
    ring_counter: int,
    rng: np.random.Generator,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Build a hop chain using a sequence of fresh accounts from the pool.
    Returns (fraud_transactions, chain_accounts).
    """
    # Chain length: 4–7 hops means 5–8 accounts
    chain_len = int(rng.integers(4, 8))
    chain_len = min(chain_len, len(accounts))

    ring_id = f"{RING_ID_PREFIX}-{ring_counter:03d}"

    candidates = [a for a in accounts if not a["is_fraud_account"]]
    if len(candidates) < chain_len:
        candidates = accounts
    chain_accounts = candidates[:chain_len]

    for acct in chain_accounts:
        acct["is_fraud_account"] = True
        acct["fraud_archetype"] = ARCHETYPE_NAME
        acct["ring_id"] = ring_id

    chain_ids = [a["account_id"] for a in chain_accounts]

    # Use ceiling so we always generate AT LEAST n_fraud_txns hops.
    # The per-archetype trim in agent.py will reduce to exactly the budget.
    n_hops = chain_len - 1
    n_chains = max(1, math.ceil(n_fraud_txns / n_hops))

    total_days = (end_date - start_date).days

    # Delay between hops (in days)
    if difficulty == "easy":
        hop_delay_range = (0, 1)
    elif difficulty == "medium":
        hop_delay_range = (1, 2)
    else:  # hard
        hop_delay_range = (2, 4)

    txns: List[Dict[str, Any]] = []

    for chain_idx in range(n_chains):
        # Pick a start day for this chain
        max_start = max(0, total_days - n_hops * hop_delay_range[1] - 1)
        start_day = int(rng.integers(0, max(1, max_start)))
        current_date = start_date + datetime.timedelta(days=start_day)

        for hop in range(n_hops):
            sender_acct = chain_accounts[hop]
            receiver_acct = chain_accounts[hop + 1]

            sender_id = sender_acct["account_id"]
            receiver_id = receiver_acct["account_id"]

            # Hop delay: advance current_date
            if hop > 0:
                delay = int(rng.integers(hop_delay_range[0], hop_delay_range[1] + 1))
                current_date = current_date + datetime.timedelta(days=delay)

            hour = int(rng.integers(8, 20))  # business-ish hours
            minute = int(rng.integers(0, 60))
            ts = datetime.datetime(
                current_date.year, current_date.month, current_date.day, hour, minute
            )
            ts = max(min(ts, end_date - datetime.timedelta(minutes=1)), start_date)

            amount = round(float(rng.uniform(AMOUNT_MIN, AMOUNT_MAX)), 2)

            txns.append(
                _make_hop_txn(
                    ts=ts,
                    sender=sender_acct,
                    sender_id=sender_id,
                    receiver_id=receiver_id,
                    amount=amount,
                    ring_id=ring_id,
                    rng=rng,
                )
            )

        # Hard: insert cover transactions for each chain account
        if difficulty == "hard":
            for acct in chain_accounts:
                n_cover = int(rng.integers(1, 4))
                for _ in range(n_cover):
                    day_off = int(rng.integers(0, total_days))
                    cover_date = start_date.date() + datetime.timedelta(days=day_off)
                    hour = int(rng.integers(8, 22))
                    minute = int(rng.integers(0, 60))
                    ts = datetime.datetime(
                        cover_date.year, cover_date.month, cover_date.day, hour, minute
                    )
                    ts = max(min(ts, end_date - datetime.timedelta(minutes=1)), start_date)
                    cat = rng.choice(COVER_MERCHANT_CATS)
                    merchant_id = f"MR-{rng.integers(1000, 9999):04d}"
                    txns.append(
                        {
                            "timestamp": ts.strftime("%m/%d/%Y %H:%M"),
                            "txn_type": "merchant_purchase",
                            "account_id": acct["account_id"],
                            "counterparty_id": merchant_id,
                            "counterparty_type": "merchant",
                            "account_open_date": acct["account_open_date"],
                            "account_type": acct["account_type"],
                            "kyc_tier": acct["kyc_tier"],
                            "amount": round(float(rng.uniform(15.0, 150.0)), 2),
                            "avg_30d_txn_amount": 0.0,
                            "pct_deviation_from_avg": 0.0,
                            "device_id": acct["device_id"],
                            "ip_region": acct["ip_region"],
                            "counterparty_ip_region": acct["ip_region"],
                            "shared_device_flag": False,
                            "session_duration_seconds": int(rng.integers(60, 600)),
                            "time_since_last_txn_hours": None,
                            "txn_sequence_in_session": 1,
                            "hour_of_day": ts.hour,
                            "is_weekend": ts.weekday() >= 5,
                            "merchant_category": cat,
                            "merchant_id": merchant_id,
                            "is_fraud": True,
                            "fraud_archetype": ARCHETYPE_NAME,
                            "ring_id": ring_id,
                        }
                    )

    return txns, chain_accounts


def _make_hop_txn(
    ts: datetime.datetime,
    sender: Dict[str, Any],
    sender_id: str,
    receiver_id: str,
    amount: float,
    ring_id: str,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    return {
        "timestamp": ts.strftime("%m/%d/%Y %H:%M"),
        "txn_type": "p2p_transfer",
        "account_id": sender_id,
        "counterparty_id": receiver_id,
        "counterparty_type": "account",
        "account_open_date": sender["account_open_date"],
        "account_type": sender["account_type"],
        "kyc_tier": sender["kyc_tier"],
        "amount": amount,
        "avg_30d_txn_amount": 0.0,
        "pct_deviation_from_avg": 0.0,
        "device_id": sender["device_id"],
        "ip_region": sender["ip_region"],
        "counterparty_ip_region": sender["ip_region"],
        "shared_device_flag": False,
        "session_duration_seconds": int(rng.integers(30, 300)),
        "time_since_last_txn_hours": None,
        "txn_sequence_in_session": 1,
        "hour_of_day": ts.hour,
        "is_weekend": ts.weekday() >= 5,
        "merchant_category": None,
        "merchant_id": None,
        "is_fraud": True,
        "fraud_archetype": ARCHETYPE_NAME,
        "ring_id": ring_id,
    }
