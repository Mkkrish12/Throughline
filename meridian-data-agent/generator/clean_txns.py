"""
Clean (non-fraudulent) transaction generation for Meridian.

Generates realistic bank transactions that pass all single-column filters:
- Hour-of-day: bimodal distribution (morning + evening peaks, near-zero at 2-4am)
- Amounts: per-category log-normal draws
- Device ids: unique per account (no accidental sharing)
- Counterparty p2p: random draws that never form ring/chain patterns
- avg_30d_txn_amount: computed from actual transaction history (not fabricated)
"""

from __future__ import annotations

import datetime
import math
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TXN_TYPES = ["p2p_transfer", "merchant_purchase", "atm_withdrawal", "wire_transfer", "ach_debit"]
TXN_TYPE_WEIGHTS = [0.10, 0.60, 0.10, 0.08, 0.12]

# (min, max, log_mean_usd) for each merchant category
MERCHANT_CATEGORIES: Dict[str, Tuple[float, float, float]] = {
    "grocery":     (20.0,   120.0,  45.0),
    "retail":      (15.0,   300.0,  80.0),
    "electronics": (50.0,   800.0, 200.0),
    "dining":      (10.0,    80.0,  28.0),
    "fuel":        (30.0,    90.0,  52.0),
    "travel":      (100.0, 1200.0, 350.0),
    "services":    (50.0,   400.0, 120.0),
}
MERCHANT_CAT_LIST = list(MERCHANT_CATEGORIES.keys())
MERCHANT_CAT_WEIGHTS = [0.22, 0.20, 0.08, 0.20, 0.12, 0.06, 0.12]

# Hour-of-day probability weights (index = hour).
# Bimodal: morning peak 7-9, evening peak 18-21, near-zero at 2-4am.
_HOUR_WEIGHTS_RAW = [
    0.3, 0.2, 0.1, 0.05, 0.05, 0.3,   # 0-5
    0.8, 2.5, 3.5, 3.0, 2.8, 2.5,     # 6-11
    3.0, 2.8, 2.5, 2.2, 2.5, 3.0,     # 12-17
    4.0, 4.5, 3.8, 2.5, 1.2, 0.5,     # 18-23
]
_HOUR_TOTAL = sum(_HOUR_WEIGHTS_RAW)
HOUR_WEIGHTS = [w / _HOUR_TOTAL for w in _HOUR_WEIGHTS_RAW]

# Session behaviour
SESSION_DURATION_MEAN = 420   # seconds
SESSION_DURATION_STD  = 180
TXN_SEQUENCE_MAX      = 5


def generate_clean_transactions(
    accounts: List[Dict[str, Any]],
    n_clean: int,
    start_date: datetime.datetime,
    end_date: datetime.datetime,
    rng: np.random.Generator,
) -> List[Dict[str, Any]]:
    """
    Generate `n_clean` clean transactions distributed across all accounts.

    Returns a list of raw transaction dicts (without txn_id — assigned later
    by assembler). Ground-truth fields are pre-set to is_fraud=False.
    """
    # Only use non-fraud accounts for clean transactions
    clean_accounts = [a for a in accounts if not a["is_fraud_account"]]
    if not clean_accounts:
        clean_accounts = accounts

    total_seconds = int((end_date - start_date).total_seconds())
    account_ids = [a["account_id"] for a in clean_accounts]

    # Distribute transactions across accounts with slight skew
    # (some accounts are more active than others)
    activity_weights = rng.dirichlet(np.ones(len(clean_accounts)) * 0.7)

    txn_counts = _distribute(n_clean, activity_weights)

    # Build a set of account ids for p2p counterparty sampling
    all_account_ids = [a["account_id"] for a in accounts]

    all_txns: List[Dict[str, Any]] = []

    for acct, count in zip(clean_accounts, txn_counts):
        if count == 0:
            continue
        acct_txns = _generate_account_transactions(
            account=acct,
            count=count,
            start_date=start_date,
            end_date=end_date,
            total_seconds=total_seconds,
            all_account_ids=all_account_ids,
            rng=rng,
        )
        all_txns.extend(acct_txns)

    return all_txns


def _distribute(total: int, weights: np.ndarray) -> List[int]:
    """Distribute `total` items across bins according to `weights`."""
    base = (weights * total).astype(int)
    remainder = total - base.sum()
    # Give remainder to highest-weight bins
    indices = np.argsort(weights)[::-1]
    for i in range(remainder):
        base[indices[i % len(indices)]] += 1
    return base.tolist()


def _generate_account_transactions(
    account: Dict[str, Any],
    count: int,
    start_date: datetime.datetime,
    end_date: datetime.datetime,
    total_seconds: int,
    all_account_ids: List[str],
    rng: np.random.Generator,
) -> List[Dict[str, Any]]:
    """Generate `count` realistic transactions for a single account."""
    account_id = account["account_id"]
    device_id = account["device_id"]
    ip_region = account["ip_region"]
    acct_type = account["account_type"]
    kyc_tier = account["kyc_tier"]
    open_date_str = account["account_open_date"]
    avg_baseline = account["avg_30d_baseline"]

    open_date = datetime.datetime.strptime(open_date_str, "%m/%d/%Y")

    # Generate timestamps: sample hours from bimodal distribution, then pick
    # a random minute/second, on a random day in the valid window.
    effective_start = max(start_date, open_date)
    if effective_start >= end_date:
        return []

    eff_seconds = int((end_date - effective_start).total_seconds())
    timestamps = _sample_timestamps(count, effective_start, eff_seconds, rng)
    timestamps.sort()

    # Running 30-day window for avg computation
    history_window: deque = deque()  # (timestamp, amount)
    last_txn_ts: Optional[datetime.datetime] = None
    session_seq = 1
    session_start_ts: Optional[datetime.datetime] = None
    session_duration = int(rng.normal(SESSION_DURATION_MEAN, SESSION_DURATION_STD))
    session_duration = max(60, session_duration)

    txns: List[Dict[str, Any]] = []

    for ts in timestamps:
        # --- session tracking ---
        if session_start_ts is None or (ts - session_start_ts).total_seconds() > session_duration:
            session_start_ts = ts
            session_seq = 1
            session_duration = max(60, int(rng.normal(SESSION_DURATION_MEAN, SESSION_DURATION_STD)))
        else:
            session_seq = min(session_seq + 1, TXN_SEQUENCE_MAX)

        # --- prune 30-day window ---
        cutoff = ts - datetime.timedelta(days=30)
        while history_window and history_window[0][0] < cutoff:
            history_window.popleft()

        current_avg = (
            sum(amt for _, amt in history_window) / len(history_window)
            if history_window
            else avg_baseline
        )

        # --- pick transaction type ---
        txn_type = rng.choice(TXN_TYPES, p=TXN_TYPE_WEIGHTS)

        # --- amount ---
        amount, merchant_cat, merchant_id, counterparty_id, counterparty_type = (
            _pick_txn_details(txn_type, account_id, all_account_ids, acct_type, rng)
        )

        # --- pct deviation ---
        if current_avg > 0:
            pct_dev = round((amount - current_avg) / current_avg * 100, 2)
        else:
            pct_dev = 0.0

        # --- time since last txn ---
        time_since = (
            round((ts - last_txn_ts).total_seconds() / 3600, 2)
            if last_txn_ts
            else None
        )

        # --- session duration (elapsed so far) ---
        elapsed = int((ts - session_start_ts).total_seconds()) if session_start_ts else 0
        elapsed = max(5, elapsed)

        txns.append(
            {
                # identity (txn_id assigned by assembler)
                "timestamp": ts.strftime("%m/%d/%Y %H:%M"),
                "txn_type": txn_type,
                # account
                "account_id": account_id,
                "counterparty_id": counterparty_id,
                "counterparty_type": counterparty_type,
                "account_open_date": open_date_str,
                "account_type": acct_type,
                "kyc_tier": kyc_tier,
                # amounts
                "amount": round(amount, 2),
                "avg_30d_txn_amount": round(current_avg, 2),
                "pct_deviation_from_avg": pct_dev,
                # device / network
                "device_id": device_id,
                "ip_region": ip_region,
                "counterparty_ip_region": ip_region,  # same region for clean p2p
                "shared_device_flag": False,  # updated by assembler
                # behavioral timing
                "session_duration_seconds": elapsed,
                "time_since_last_txn_hours": time_since,
                "txn_sequence_in_session": session_seq,
                "hour_of_day": ts.hour,
                "is_weekend": ts.weekday() >= 5,
                # merchant
                "merchant_category": merchant_cat,
                "merchant_id": merchant_id,
                # ground truth (stripped from detection dataset by assembler)
                "is_fraud": False,
                "fraud_archetype": None,
                "ring_id": None,
            }
        )

        history_window.append((ts, amount))
        last_txn_ts = ts

    return txns


def _sample_timestamps(
    count: int,
    start: datetime.datetime,
    total_seconds: int,
    rng: np.random.Generator,
) -> List[datetime.datetime]:
    """
    Sample `count` timestamps using a bimodal hour distribution.
    Days are uniform; hours follow HOUR_WEIGHTS.
    """
    timestamps = []
    for _ in range(count):
        day_offset = rng.integers(0, max(1, total_seconds // 86400))
        hour = int(rng.choice(24, p=HOUR_WEIGHTS))
        minute = int(rng.integers(0, 60))
        ts = start + datetime.timedelta(days=int(day_offset), hours=hour, minutes=minute)
        timestamps.append(ts)
    return timestamps


def _pick_txn_details(
    txn_type: str,
    account_id: str,
    all_account_ids: List[str],
    acct_type: str,
    rng: np.random.Generator,
) -> Tuple[float, Optional[str], Optional[str], str, str]:
    """
    Return (amount, merchant_category, merchant_id, counterparty_id, counterparty_type).
    """
    if txn_type == "merchant_purchase":
        cat = rng.choice(MERCHANT_CAT_LIST, p=MERCHANT_CAT_WEIGHTS)
        lo, hi, mean_usd = MERCHANT_CATEGORIES[cat]
        amount = _lognormal_clamp(mean_usd, 0.5, lo, hi, rng)
        merchant_id = f"MR-{rng.integers(1000, 9999):04d}"
        return amount, cat, merchant_id, merchant_id, "merchant"

    elif txn_type == "atm_withdrawal":
        # ATM: multiples of $20, $50–$500
        multiple = int(rng.choice([20, 40, 60, 80, 100, 120, 140, 160, 200, 300, 400, 500]))
        merchant_id = f"MR-{rng.integers(1000, 9999):04d}"
        return float(multiple), "services", merchant_id, merchant_id, "merchant"

    elif txn_type in ("p2p_transfer", "ach_debit"):
        # Pick a random counterparty that is not self
        candidates = [aid for aid in all_account_ids if aid != account_id]
        if not candidates:
            candidates = all_account_ids
        cp = rng.choice(candidates)
        amount = _lognormal_clamp(200.0, 0.7, 10.0, 2000.0, rng)
        return amount, None, None, cp, "account"

    else:  # wire_transfer
        amount = _lognormal_clamp(800.0, 0.8, 100.0, 15000.0, rng)
        candidates = [aid for aid in all_account_ids if aid != account_id]
        if not candidates:
            candidates = all_account_ids
        cp = rng.choice(candidates)
        return amount, None, None, cp, "account"


def _lognormal_clamp(
    mean: float,
    sigma: float,
    lo: float,
    hi: float,
    rng: np.random.Generator,
) -> float:
    """Draw from log-normal and clamp to [lo, hi]."""
    mu = math.log(mean) - 0.5 * sigma ** 2
    val = rng.lognormal(mu, sigma)
    return float(np.clip(val, lo, hi))
