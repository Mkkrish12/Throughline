"""
Archetype 5 — Geographic Ghost

An account with 60+ days of clean domestic history suddenly originates 5–8
transactions from foreign ip_regions (JP, UK, FR, DE) over a 3–5 day window,
all small amounts ($10–$90), then returns to completely normal domestic behavior.

The signal requires two fields combined:
  - ip_region (foreign country code vs. consistent domestic state)
  - temporal pattern (abrupt departure window contrasted with 60+ days of
    domestic history before and after)

No single column filter catches this:
  - The foreign amounts are small and plausible
  - The merchant categories are unremarkable (dining, retail)
  - The account itself has an established history

Difficulty:
  easy   — all foreign txns from a single country, clearly visible block
  medium — two foreign countries used
  hard   — spread across 3–4 countries, amounts blend with domestic baseline,
            foreign window is in the middle of the 90-day period (not at end)
"""

from __future__ import annotations

import datetime
from typing import Any, Dict, List, Tuple

import numpy as np

ARCHETYPE_NAME = "geo_ghost"
RING_ID_PREFIX = "GG"

FOREIGN_COUNTRIES = ["JP", "GB", "FR", "DE", "AU", "SG", "NL", "ES"]
FOREIGN_MERCHANT_CATS = ["dining", "retail", "travel", "services"]

DOMESTIC_MERCHANT_CATS = ["grocery", "dining", "retail", "fuel", "services"]

AMOUNT_FOREIGN_MIN = 10.0
AMOUNT_FOREIGN_MAX = 90.0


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
    Build a geo ghost pattern on one account.
    Returns (fraud_transactions, [ghost_account]).
    """
    ring_id = f"{RING_ID_PREFIX}-{ring_counter:03d}"

    candidates = [a for a in accounts if not a["is_fraud_account"]]
    if not candidates:
        candidates = accounts
    ghost_account = candidates[0]

    ghost_account["is_fraud_account"] = True
    ghost_account["fraud_archetype"] = ARCHETYPE_NAME
    ghost_account["ring_id"] = ring_id

    # Account must be established — at least 120 days old
    open_days_back = int(rng.integers(150, 400))
    open_date = (end_date - datetime.timedelta(days=open_days_back)).date()
    ghost_account["account_open_date"] = open_date.strftime("%m/%d/%Y")

    domestic_region = ghost_account["ip_region"]
    total_days = (end_date - start_date).days  # ~90

    # --- Pick the foreign window ---
    if difficulty == "hard":
        # Place the foreign window somewhere in the middle, not at the end
        foreign_start_day = int(rng.integers(30, total_days - 15))
    else:
        # Place toward the end of the 90-day window
        foreign_start_day = int(rng.integers(55, total_days - 10))

    foreign_window_days = int(rng.integers(3, 6))   # 3–5 days
    foreign_start = start_date + datetime.timedelta(days=foreign_start_day)
    foreign_end   = foreign_start + datetime.timedelta(days=foreign_window_days)
    foreign_end   = min(foreign_end, end_date)

    # --- Choose foreign countries ---
    if difficulty == "easy":
        n_countries = 1
    elif difficulty == "medium":
        n_countries = 2
    else:  # hard
        n_countries = int(rng.integers(3, 5))

    foreign_countries = list(rng.choice(FOREIGN_COUNTRIES, size=n_countries, replace=False))

    # --- Pre-foreign domestic transactions (clean-looking history) ---
    # Not labeled as fraud — they establish the account baseline.
    # The fraud is the abrupt foreign departure, not the history itself.
    pre_foreign_n = int(rng.integers(30, 60))
    pre_txns = _domestic_txns(
        acct=ghost_account,
        start=start_date,
        end_dt=foreign_start,
        n=pre_foreign_n,
        ip_region=domestic_region,
        ring_id=ring_id,
        rng=rng,
        is_fraud=False,
    )

    # --- Foreign burst transactions ---
    # n_fraud_txns is the budget for FRAUD-LABELED transactions only.
    # Pre/post domestic history txns (is_fraud=False) do not subtract from it.
    n_foreign = int(rng.integers(5, 9))   # 5–8 foreign txns
    n_foreign = min(n_foreign, max(1, n_fraud_txns))
    foreign_txns: List[Dict[str, Any]] = []

    for i in range(n_foreign):
        day_off = int(rng.integers(0, max(1, foreign_window_days)))
        ts = foreign_start + datetime.timedelta(
            days=day_off,
            hours=int(rng.integers(0, 24)),
            minutes=int(rng.integers(0, 60)),
        )
        ts = max(min(ts, foreign_end - datetime.timedelta(minutes=1)), foreign_start)

        country = foreign_countries[i % len(foreign_countries)]
        cat = rng.choice(FOREIGN_MERCHANT_CATS)
        merchant_id = f"MR-{rng.integers(1000, 9999):04d}"

        if difficulty == "hard":
            # Blend amounts with domestic baseline so they look less anomalous
            amount = round(float(rng.uniform(15.0, 120.0)), 2)
        else:
            amount = round(float(rng.uniform(AMOUNT_FOREIGN_MIN, AMOUNT_FOREIGN_MAX)), 2)

        foreign_txns.append(
            {
                "timestamp": ts.strftime("%m/%d/%Y %H:%M"),
                "txn_type": "merchant_purchase",
                "account_id": ghost_account["account_id"],
                "counterparty_id": merchant_id,
                "counterparty_type": "merchant",
                "account_open_date": ghost_account["account_open_date"],
                "account_type": ghost_account["account_type"],
                "kyc_tier": ghost_account["kyc_tier"],
                "amount": amount,
                "avg_30d_txn_amount": 0.0,
                "pct_deviation_from_avg": 0.0,
                "device_id": ghost_account["device_id"],
                "ip_region": country,                # FOREIGN region — the signal
                "counterparty_ip_region": country,
                "shared_device_flag": False,
                "session_duration_seconds": int(rng.integers(30, 600)),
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

    # --- Post-foreign domestic transactions (return to normal) ---
    post_foreign_n = int(rng.integers(10, 25))
    post_txns = _domestic_txns(
        acct=ghost_account,
        start=foreign_end,
        end_dt=end_date,
        n=post_foreign_n,
        ip_region=domestic_region,
        ring_id=ring_id,
        rng=rng,
        is_fraud=False,
    )

    all_txns = pre_txns + foreign_txns + post_txns
    return all_txns, [ghost_account]


def _domestic_txns(
    acct: Dict[str, Any],
    start: datetime.datetime,
    end_dt: datetime.datetime,
    n: int,
    ip_region: str,
    ring_id: str,
    rng: np.random.Generator,
    is_fraud: bool = True,
) -> List[Dict[str, Any]]:
    """Generate domestic-looking transactions for the ghost account."""
    if end_dt <= start or n <= 0:
        return []

    total_seconds = int((end_dt - start).total_seconds())
    if total_seconds <= 0:
        return []

    txns = []
    for _ in range(n):
        day_off = int(rng.integers(0, max(1, total_seconds // 86400)))
        hour = int(rng.integers(7, 22))
        minute = int(rng.integers(0, 60))
        ts = start + datetime.timedelta(days=day_off, hours=hour, minutes=minute)
        ts = max(min(ts, end_dt - datetime.timedelta(minutes=1)), start)

        cat = rng.choice(DOMESTIC_MERCHANT_CATS)
        merchant_id = f"MR-{rng.integers(1000, 9999):04d}"
        amount = round(float(rng.uniform(10.0, 300.0)), 2)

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
                "ip_region": ip_region,
                "counterparty_ip_region": ip_region,
                "shared_device_flag": False,
                "session_duration_seconds": int(rng.integers(60, 600)),
                "time_since_last_txn_hours": None,
                "txn_sequence_in_session": int(rng.integers(1, 4)),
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
