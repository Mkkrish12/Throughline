"""
Archetype 3 — Synthetic Identity Cluster

8–15 accounts registered within a narrow window share overlapping device_ids
(2–3 devices spread across the cluster) and originate from the same ip_region.
Each account makes only small-to-medium merchant purchases — no large transfers,
no circular flows. The cluster looks individually clean but the coordinated
registration metadata is the signal.

Optionally emits 1–2 dormant shell accounts (registered in the window,
zero transactions) to mirror the Crestline ring's AC-0004 / AC-0008 pattern.

Difficulty:
  easy   — same 72-hour registration window, same device + IP for all
  medium — same window + shell accounts
  hard   — stagger registration across 2 weeks, slightly varied ip_regions,
            shell accounts included
"""

from __future__ import annotations

import datetime
import math
from typing import Any, Dict, List, Tuple

import numpy as np

ARCHETYPE_NAME = "synthetic_cluster"
RING_ID_PREFIX = "SC"

CLUSTER_MERCHANT_CATS = ["grocery", "retail", "dining", "services", "fuel"]
CLUSTER_MERCHANT_WEIGHTS = [0.30, 0.25, 0.25, 0.10, 0.10]

# Amount range: small-to-medium, deliberately below any threshold
AMOUNT_MIN = 20.0
AMOUNT_MAX = 450.0

# Nearby country codes for slight ip_region variation on hard
NEARBY_REGIONS = ["CA", "MX", "GB", "PR"]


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
    Build a synthetic identity cluster.
    Returns (fraud_transactions, cluster_accounts_including_shells).
    """
    cluster_size = int(rng.integers(8, 16))   # 8–15
    n_shells = 0
    if difficulty in ("medium", "hard"):
        n_shells = int(rng.integers(1, 3))    # 1–2 dormant shells

    total_needed = cluster_size + n_shells
    total_needed = min(total_needed, len(accounts))
    cluster_size = max(1, total_needed - n_shells)

    ring_id = f"{RING_ID_PREFIX}-{ring_counter:03d}"

    candidates = [a for a in accounts if not a["is_fraud_account"]]
    if len(candidates) < total_needed:
        candidates = accounts
    selected = candidates[:total_needed]

    active_accounts = selected[:cluster_size]
    shell_accounts  = selected[cluster_size:]

    # --- Shared devices: 2–3 devices for the active cluster ---
    n_shared = int(rng.integers(2, 4))
    shared_devices = [f"DV-{rng.integers(10000, 99999):05d}" for _ in range(n_shared)]

    # --- Registration window ---
    anchor_days_back = int(rng.integers(20, 80))
    anchor_date = (end_date - datetime.timedelta(days=anchor_days_back)).date()

    # Base ip_region for the cluster
    base_ip = rng.choice(
        ["CA", "TX", "FL", "NY", "GA", "IL", "OH", "PA", "NC", "MI"]
    )

    if difficulty == "hard":
        reg_window = 14  # spread across 2 weeks
    else:
        reg_window = 3   # tight 72-hour window

    # --- Mutate active accounts ---
    for idx, acct in enumerate(active_accounts):
        open_offset = int(rng.integers(0, reg_window + 1))
        open_date = anchor_date + datetime.timedelta(days=open_offset)
        acct["account_open_date"] = open_date.strftime("%m/%d/%Y")
        acct["is_fraud_account"] = True
        acct["fraud_archetype"] = ARCHETYPE_NAME
        acct["ring_id"] = ring_id
        acct["device_id"] = shared_devices[idx % n_shared]

        if difficulty == "hard":
            # Slightly vary ip_region for some accounts
            if rng.random() < 0.3:
                acct["ip_region"] = rng.choice(NEARBY_REGIONS)
            else:
                acct["ip_region"] = base_ip
        else:
            acct["ip_region"] = base_ip

    # --- Mutate shell accounts (no transactions) ---
    for acct in shell_accounts:
        open_offset = int(rng.integers(0, reg_window + 1))
        open_date = anchor_date + datetime.timedelta(days=open_offset)
        acct["account_open_date"] = open_date.strftime("%m/%d/%Y")
        acct["is_fraud_account"] = True
        acct["fraud_archetype"] = ARCHETYPE_NAME
        acct["ring_id"] = ring_id
        acct["device_id"] = shared_devices[0]
        acct["ip_region"] = base_ip

    # --- Generate transactions for active accounts ---
    txns_per_account = max(1, math.ceil(n_fraud_txns / max(1, cluster_size)))
    total_days = (end_date - start_date).days
    txns: List[Dict[str, Any]] = []

    for acct in active_accounts:
        open_date_dt = datetime.datetime.strptime(acct["account_open_date"], "%m/%d/%Y")
        effective_start = max(start_date, open_date_dt)

        for _ in range(txns_per_account):
            eff_days = max(1, (end_date - effective_start).days)
            day_off = int(rng.integers(0, eff_days))
            txn_date = effective_start.date() + datetime.timedelta(days=day_off)
            hour = int(rng.integers(8, 22))
            minute = int(rng.integers(0, 60))
            ts = datetime.datetime(
                txn_date.year, txn_date.month, txn_date.day, hour, minute
            )
            ts = max(min(ts, end_date - datetime.timedelta(minutes=1)), start_date)

            cat = rng.choice(CLUSTER_MERCHANT_CATS, p=CLUSTER_MERCHANT_WEIGHTS)
            merchant_id = f"MR-{rng.integers(1000, 9999):04d}"
            amount = round(float(rng.uniform(AMOUNT_MIN, AMOUNT_MAX)), 2)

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
                    "session_duration_seconds": int(rng.integers(60, 900)),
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

    return txns, selected  # selected = active + shells
