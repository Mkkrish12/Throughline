"""
Archetype 1 — Night Ring

5–12 accounts transfer money in a closed circle (A→B→C→...→A) exclusively
between 2:00am and 4:00am. All accounts opened within the same 2-week window.
Amounts $300–$900 per leg (just below common reporting thresholds).

Difficulty:
  easy   — every transfer in the 2–4am window
  medium — same + 2–3 shared device_ids across ring accounts
  hard   — 20% of transfers during business hours + daytime cover transactions
           that make the accounts look individually legitimate
"""

from __future__ import annotations

import datetime
import math
import random
from typing import Any, Dict, List, Tuple

import numpy as np

RING_ID_PREFIX = "NR"
ARCHETYPE_NAME = "night_ring"

# Amount range designed to stay below $900 reporting threshold
AMOUNT_MIN = 300.0
AMOUNT_MAX = 899.0

# Open-date window: all ring accounts opened within 14 days of each other
OPEN_WINDOW_DAYS = 14

# Cover-transaction categories used on hard difficulty
COVER_MERCHANT_CATS = ["grocery", "dining", "fuel", "retail"]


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
    Build a night ring using accounts from the pool.

    Mutates accounts in-place to mark fraud ring members.
    Returns (fraud_transactions, updated_accounts).
    """
    ring_size = int(rng.integers(5, 13))  # 5–12 inclusive
    ring_size = min(ring_size, len(accounts))

    ring_id = f"{RING_ID_PREFIX}-{ring_counter:03d}"

    # --- Select ring accounts: pick a contiguous or random slice ---
    # Prefer accounts that are not already in another ring
    candidates = [a for a in accounts if not a["is_fraud_account"]]
    if len(candidates) < ring_size:
        candidates = accounts
    ring_accounts = candidates[:ring_size]

    # --- Assign a shared open-date window ---
    # Anchor date: between 30 and 80 days before end_date
    anchor_days_back = int(rng.integers(30, 81))
    anchor_date = (end_date - datetime.timedelta(days=anchor_days_back)).date()

    if difficulty == "hard":
        # Stagger slightly — within the same 14-day window but not identical
        open_offsets = rng.integers(0, OPEN_WINDOW_DAYS + 1, size=ring_size)
    else:
        open_offsets = rng.integers(0, OPEN_WINDOW_DAYS + 1, size=ring_size)

    # Shared device assignment (medium/hard: 2–3 shared devices)
    shared_devices: List[str] = []
    if difficulty in ("medium", "hard"):
        n_shared = int(rng.integers(2, 4))
        shared_devices = [f"DV-{rng.integers(10000, 99999):05d}" for _ in range(n_shared)]

    for idx, acct in enumerate(ring_accounts):
        open_date = anchor_date + datetime.timedelta(days=int(open_offsets[idx]))
        acct["account_open_date"] = open_date.strftime("%m/%d/%Y")
        acct["is_fraud_account"] = True
        acct["fraud_archetype"] = ARCHETYPE_NAME
        acct["ring_id"] = ring_id
        if shared_devices:
            acct["device_id"] = shared_devices[idx % len(shared_devices)]

    # --- Generate circular transfers ---
    # The chain is: ring[0] → ring[1] → ... → ring[-1] → ring[0]
    ring_ids = [a["account_id"] for a in ring_accounts]
    txns: List[Dict[str, Any]] = []

    # Use ceiling so we always generate AT LEAST n_fraud_txns legs.
    # The per-archetype trim in agent.py will reduce to exactly the budget.
    n_rounds = max(1, math.ceil(n_fraud_txns / ring_size))

    # Spread rounds across the 90-day window
    total_days = (end_date - start_date).days

    for round_idx in range(n_rounds):
        # Pick a night date
        day_offset = int(rng.integers(0, total_days))
        base_date = start_date.date() + datetime.timedelta(days=day_offset)

        for leg_idx in range(ring_size):
            sender_acct = ring_accounts[leg_idx]
            receiver_acct = ring_accounts[(leg_idx + 1) % ring_size]

            sender_id = sender_acct["account_id"]
            receiver_id = receiver_acct["account_id"]

            # Hour selection
            if difficulty == "hard" and rng.random() < 0.20:
                # 20% chance: business hours (9am–5pm)
                hour = int(rng.integers(9, 18))
            else:
                # Night window 2–4am
                hour = int(rng.integers(2, 4))

            minute = int(rng.integers(0, 60))
            ts = datetime.datetime(
                base_date.year, base_date.month, base_date.day, hour, minute
            )
            # Ensure within window
            ts = max(min(ts, end_date - datetime.timedelta(minutes=1)), start_date)

            amount = round(float(rng.uniform(AMOUNT_MIN, AMOUNT_MAX)), 2)

            device = sender_acct["device_id"]
            ip_reg = sender_acct["ip_region"]

            txns.append(
                _make_txn(
                    ts=ts,
                    sender=sender_acct,
                    sender_id=sender_id,
                    receiver_id=receiver_id,
                    amount=amount,
                    device=device,
                    ip_region=ip_reg,
                    ring_id=ring_id,
                    rng=rng,
                )
            )

    # --- Hard difficulty: insert daytime cover transactions ---
    if difficulty == "hard":
        cover_budget = max(2, n_rounds)
        for _ in range(cover_budget):
            acct = ring_accounts[int(rng.integers(0, ring_size))]
            day_offset = int(rng.integers(0, total_days))
            base_date = start_date.date() + datetime.timedelta(days=day_offset)
            hour = int(rng.integers(9, 18))
            minute = int(rng.integers(0, 60))
            ts = datetime.datetime(
                base_date.year, base_date.month, base_date.day, hour, minute
            )
            ts = max(min(ts, end_date - datetime.timedelta(minutes=1)), start_date)
            cat = rng.choice(COVER_MERCHANT_CATS)
            merchant_id = f"MR-{rng.integers(1000, 9999):04d}"
            cover = {
                "timestamp": ts.strftime("%m/%d/%Y %H:%M"),
                "txn_type": "merchant_purchase",
                "account_id": acct["account_id"],
                "counterparty_id": merchant_id,
                "counterparty_type": "merchant",
                "account_open_date": acct["account_open_date"],
                "account_type": acct["account_type"],
                "kyc_tier": acct["kyc_tier"],
                "amount": round(float(rng.uniform(15.0, 120.0)), 2),
                "avg_30d_txn_amount": 0.0,   # recomputed by assembler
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
            txns.append(cover)

    return txns, ring_accounts


def _make_txn(
    ts: datetime.datetime,
    sender: Dict[str, Any],
    sender_id: str,
    receiver_id: str,
    amount: float,
    device: str,
    ip_region: str,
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
        "avg_30d_txn_amount": 0.0,    # recomputed by assembler
        "pct_deviation_from_avg": 0.0,
        "device_id": device,
        "ip_region": ip_region,
        "counterparty_ip_region": ip_region,
        "shared_device_flag": False,   # updated by assembler
        "session_duration_seconds": int(rng.integers(60, 300)),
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
