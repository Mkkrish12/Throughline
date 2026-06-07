"""
Archetype 4 — Slow Bleed

A single account behaves completely normally for 60 days, then in the final
30-day window makes 3–5 transactions per day, each within 5% of a threshold
(default $500). No single transaction exceeds the threshold. The cumulative
total is $15,000–$40,000 over the bleed window.

No circular flows, no shared devices, no night-only hours — the only signal is
the sudden velocity increase combined with the suspiciously uniform amounts
just below threshold. Requires at least two signals to detect:
  - velocity (3–5 txns/day sustained over 30 days)
  - amount distribution (all within narrow band below threshold)

Difficulty:
  easy   — consistent threshold probing; all amounts within 5% of one threshold
  medium — same, but amounts vary within 5% of threshold
  hard   — probe two thresholds ($200 and $500 alternately); insert a few
            legitimate small purchases to break up the pattern
"""

from __future__ import annotations

import datetime
from typing import Any, Dict, List, Tuple

import numpy as np

ARCHETYPE_NAME = "slow_bleed"
RING_ID_PREFIX = "SB"


def generate(
    accounts: List[Dict[str, Any]],
    n_fraud_txns: int,
    start_date: datetime.datetime,
    end_date: datetime.datetime,
    difficulty: str,
    threshold: float,
    ring_counter: int,
    rng: np.random.Generator,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Build a slow bleed pattern on one account.
    Returns (fraud_transactions, [bleed_account]).
    """
    ring_id = f"{RING_ID_PREFIX}-{ring_counter:03d}"

    candidates = [a for a in accounts if not a["is_fraud_account"]]
    if not candidates:
        candidates = accounts
    bleed_account = candidates[0]

    bleed_account["is_fraud_account"] = True
    bleed_account["fraud_archetype"] = ARCHETYPE_NAME
    bleed_account["ring_id"] = ring_id

    # --- Define windows ---
    total_window = (end_date - start_date).days  # should be ~90
    clean_days = 60
    bleed_days = total_window - clean_days  # ~30

    # Make sure account is old enough
    open_days_back = int(rng.integers(120, 360))
    open_date = (end_date - datetime.timedelta(days=open_days_back)).date()
    bleed_account["account_open_date"] = open_date.strftime("%m/%d/%Y")

    bleed_start = start_date + datetime.timedelta(days=clean_days)

    # --- Target thresholds ---
    if difficulty == "hard":
        thresholds = [threshold, 200.0]
    else:
        thresholds = [threshold]

    # --- Generate clean-window transactions ---
    # These establish the account's baseline history. They are NOT labeled
    # as fraudulent (is_fraud=False) — the fraud is the bleed behavior itself.
    # They still carry ring_id so the assembler can compute accurate rolling stats.
    clean_txns: List[Dict[str, Any]] = _generate_normal_window(
        acct=bleed_account,
        start=start_date,
        end_dt=bleed_start,
        n_txns=int(rng.integers(40, 80)),
        rng=rng,
        ring_id=ring_id,
        is_fraud=False,
    )

    # --- Generate bleed-window transactions ---
    # n_fraud_txns is the budget for FRAUD-LABELED transactions only.
    # The clean-window history (is_fraud=False) does not subtract from this budget.
    bleed_txns: List[Dict[str, Any]] = []
    current_date = bleed_start.date()
    end_date_only = end_date.date()

    target_n = n_fraud_txns
    total_bleed_txns = 0

    while current_date < end_date_only and total_bleed_txns < max(1, target_n):
        txns_today = int(rng.integers(3, 6))  # 3–5 per day
        active_threshold = rng.choice(thresholds)

        for _ in range(txns_today):
            if total_bleed_txns >= max(1, target_n):
                break

            # Amount within 5% below threshold (never AT or above)
            pct_below = rng.uniform(0.001, 0.049)
            amount = round(active_threshold * (1.0 - pct_below), 2)
            # Safety: never exceed threshold
            amount = min(amount, active_threshold - 0.01)

            hour = int(rng.integers(8, 22))
            minute = int(rng.integers(0, 60))
            ts = datetime.datetime(
                current_date.year, current_date.month, current_date.day, hour, minute
            )
            ts = max(min(ts, end_date - datetime.timedelta(minutes=1)), bleed_start)

            merchant_id = f"MR-{rng.integers(1000, 9999):04d}"
            cat = rng.choice(["retail", "services", "electronics"])

            bleed_txns.append(
                {
                    "timestamp": ts.strftime("%m/%d/%Y %H:%M"),
                    "txn_type": "merchant_purchase",
                    "account_id": bleed_account["account_id"],
                    "counterparty_id": merchant_id,
                    "counterparty_type": "merchant",
                    "account_open_date": bleed_account["account_open_date"],
                    "account_type": bleed_account["account_type"],
                    "kyc_tier": bleed_account["kyc_tier"],
                    "amount": amount,
                    "avg_30d_txn_amount": 0.0,
                    "pct_deviation_from_avg": 0.0,
                    "device_id": bleed_account["device_id"],
                    "ip_region": bleed_account["ip_region"],
                    "counterparty_ip_region": bleed_account["ip_region"],
                    "shared_device_flag": False,
                    "session_duration_seconds": int(rng.integers(60, 600)),
                    "time_since_last_txn_hours": None,
                    "txn_sequence_in_session": int(rng.integers(1, 4)),
                    "hour_of_day": ts.hour,
                    "is_weekend": ts.weekday() >= 5,
                    "merchant_category": cat,
                    "merchant_id": merchant_id,
                    "is_fraud": True,
                    "fraud_archetype": ARCHETYPE_NAME,
                    "ring_id": ring_id,
                }
            )
            total_bleed_txns += 1

        # Hard: occasional legitimate small purchase to break up pattern
        if difficulty == "hard" and rng.random() < 0.2:
            ts_leg = datetime.datetime(
                current_date.year, current_date.month, current_date.day,
                int(rng.integers(8, 22)), int(rng.integers(0, 60))
            )
            ts_leg = max(min(ts_leg, end_date - datetime.timedelta(minutes=1)), bleed_start)
            merchant_id = f"MR-{rng.integers(1000, 9999):04d}"
            bleed_txns.append(
                {
                    "timestamp": ts_leg.strftime("%m/%d/%Y %H:%M"),
                    "txn_type": "merchant_purchase",
                    "account_id": bleed_account["account_id"],
                    "counterparty_id": merchant_id,
                    "counterparty_type": "merchant",
                    "account_open_date": bleed_account["account_open_date"],
                    "account_type": bleed_account["account_type"],
                    "kyc_tier": bleed_account["kyc_tier"],
                    "amount": round(float(rng.uniform(5.0, 50.0)), 2),
                    "avg_30d_txn_amount": 0.0,
                    "pct_deviation_from_avg": 0.0,
                    "device_id": bleed_account["device_id"],
                    "ip_region": bleed_account["ip_region"],
                    "counterparty_ip_region": bleed_account["ip_region"],
                    "shared_device_flag": False,
                    "session_duration_seconds": int(rng.integers(30, 300)),
                    "time_since_last_txn_hours": None,
                    "txn_sequence_in_session": 1,
                    "hour_of_day": ts_leg.hour,
                    "is_weekend": ts_leg.weekday() >= 5,
                    "merchant_category": rng.choice(["grocery", "dining", "fuel"]),
                    "merchant_id": merchant_id,
                    "is_fraud": True,
                    "fraud_archetype": ARCHETYPE_NAME,
                    "ring_id": ring_id,
                }
            )

        current_date += datetime.timedelta(days=1)

    all_txns = clean_txns + bleed_txns
    return all_txns, [bleed_account]


def _generate_normal_window(
    acct: Dict[str, Any],
    start: datetime.datetime,
    end_dt: datetime.datetime,
    n_txns: int,
    rng: np.random.Generator,
    ring_id: str,
    is_fraud: bool = True,
) -> List[Dict[str, Any]]:
    """Generate realistic-looking transactions in the clean window of the bleed account."""
    if end_dt <= start:
        return []

    total_seconds = int((end_dt - start).total_seconds())
    if total_seconds <= 0:
        return []

    cats = ["grocery", "dining", "retail", "fuel", "services"]
    txns = []

    for _ in range(n_txns):
        day_off = int(rng.integers(0, max(1, total_seconds // 86400)))
        hour = int(rng.integers(7, 22))
        minute = int(rng.integers(0, 60))
        ts = start + datetime.timedelta(days=day_off, hours=hour, minutes=minute)
        ts = max(min(ts, end_dt - datetime.timedelta(minutes=1)), start)

        cat = rng.choice(cats)
        merchant_id = f"MR-{rng.integers(1000, 9999):04d}"
        amount = round(float(rng.uniform(10.0, 200.0)), 2)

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
                "amount": amount,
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
                "is_fraud": is_fraud,
                "fraud_archetype": ARCHETYPE_NAME if is_fraud else None,
                "ring_id": ring_id if is_fraud else None,
            }
        )

    return txns
