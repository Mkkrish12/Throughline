"""
Dataset assembler for Meridian.

Responsibilities:
1. Merge clean and fraud transaction lists
2. Compute avg_30d_txn_amount and pct_deviation_from_avg from actual account
   history in a single chronological pass (never fabricated independently)
3. Set shared_device_flag by scanning all device_ids across all transactions
4. Assign sequential txn_id values (TX-00001…)
5. Shuffle final list by timestamp
6. Write two output files:
     transactions_[seed].json  — detection dataset (no ground truth fields)
     ground_truth_[seed].json  — full dataset including is_fraud, fraud_archetype, ring_id
7. Return a summary dict describing what was embedded
"""

from __future__ import annotations

import collections
import datetime
import json
import os
from typing import Any, Dict, List, Tuple

import numpy as np

# Fields excluded from the detection dataset
GROUND_TRUTH_FIELDS = {"is_fraud", "fraud_archetype", "ring_id"}


def assemble_and_write(
    all_txns: List[Dict[str, Any]],
    accounts: List[Dict[str, Any]],
    seed: int,
    output_dir: str,
) -> Dict[str, Any]:
    """
    Full assembly pipeline.

    Parameters
    ----------
    all_txns    : Raw list of transaction dicts from clean + archetype generators.
                  avg_30d_txn_amount and pct_deviation_from_avg may be 0 placeholders.
    accounts    : Full account pool (used to resolve account metadata).
    seed        : Used in output filenames.
    output_dir  : Directory to write JSON files into.

    Returns
    -------
    dict with keys: txn_file, gt_file, summary
    """
    os.makedirs(output_dir, exist_ok=True)

    # -----------------------------------------------------------------------
    # Step 1: Sort all transactions chronologically for per-account rolling
    #         stat computation.
    # -----------------------------------------------------------------------
    all_txns.sort(key=lambda t: _parse_ts(t["timestamp"]))

    # -----------------------------------------------------------------------
    # Step 2: Compute avg_30d_txn_amount and pct_deviation_from_avg in a
    #         single chronological pass per account.
    # -----------------------------------------------------------------------
    all_txns = _compute_rolling_stats(all_txns)

    # -----------------------------------------------------------------------
    # Step 3: Compute shared_device_flag.
    #         A device is "shared" if it appears on more than one account_id.
    # -----------------------------------------------------------------------
    device_to_accounts: Dict[str, set] = collections.defaultdict(set)
    for txn in all_txns:
        device_to_accounts[txn["device_id"]].add(txn["account_id"])

    shared_devices: set = {
        dev for dev, accts in device_to_accounts.items() if len(accts) > 1
    }
    for txn in all_txns:
        txn["shared_device_flag"] = txn["device_id"] in shared_devices

    # -----------------------------------------------------------------------
    # Step 4: Shuffle by timestamp (stable sort preserves intra-second order)
    #         then assign sequential txn_ids.
    # -----------------------------------------------------------------------
    # Already sorted chronologically — add a tiny random jitter so consecutive
    # records for the same minute aren't always in insertion order.
    rng = np.random.default_rng(seed + 1)
    jitter = rng.integers(0, 1000, size=len(all_txns))
    all_txns = [t for _, t in sorted(zip(jitter, all_txns), key=lambda x: (
        _parse_ts(x[1]["timestamp"]), x[0]
    ))]

    for idx, txn in enumerate(all_txns):
        txn["txn_id"] = f"TX-{idx + 1:05d}"

    # -----------------------------------------------------------------------
    # Step 5: Build summary.
    # -----------------------------------------------------------------------
    summary = _build_summary(all_txns, accounts)

    # -----------------------------------------------------------------------
    # Step 6: Write output files.
    # -----------------------------------------------------------------------
    txn_file = os.path.join(output_dir, f"transactions_{seed}.json")
    gt_file  = os.path.join(output_dir, f"ground_truth_{seed}.json")

    detection_records = []
    ground_truth_records = []

    FIELD_ORDER = [
        "txn_id", "timestamp", "txn_type",
        "account_id", "counterparty_id", "counterparty_type",
        "account_open_date", "account_type", "kyc_tier",
        "amount", "avg_30d_txn_amount", "pct_deviation_from_avg",
        "device_id", "ip_region", "counterparty_ip_region", "shared_device_flag",
        "session_duration_seconds", "time_since_last_txn_hours",
        "txn_sequence_in_session", "hour_of_day", "is_weekend",
        "merchant_category", "merchant_id",
    ]
    GT_EXTRA = ["is_fraud", "fraud_archetype", "ring_id"]

    for txn in all_txns:
        det_row = {f: txn.get(f) for f in FIELD_ORDER}
        gt_row  = {f: txn.get(f) for f in FIELD_ORDER + GT_EXTRA}
        detection_records.append(det_row)
        ground_truth_records.append(gt_row)

    with open(txn_file, "w", encoding="utf-8") as f:
        json.dump(detection_records, f, indent=2, default=_json_default)

    with open(gt_file, "w", encoding="utf-8") as f:
        json.dump(ground_truth_records, f, indent=2, default=_json_default)

    return {
        "txn_file": os.path.abspath(txn_file),
        "gt_file": os.path.abspath(gt_file),
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parse_ts(ts_str: str) -> datetime.datetime:
    """Parse MM/DD/YYYY HH:MM into a datetime."""
    return datetime.datetime.strptime(ts_str, "%m/%d/%Y %H:%M")


def _compute_rolling_stats(
    txns: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    For each transaction (already sorted chronologically), compute:
      - avg_30d_txn_amount: mean of all prior transactions in the last 30 days
                            for that account (not including current txn)
      - pct_deviation_from_avg: (amount - avg) / avg * 100

    Uses a per-account deque of (timestamp, amount) pairs.
    """
    account_windows: Dict[str, collections.deque] = collections.defaultdict(collections.deque)
    account_last_ts: Dict[str, datetime.datetime] = {}

    for txn in txns:
        acct_id = txn["account_id"]
        ts = _parse_ts(txn["timestamp"])
        amount = float(txn["amount"])
        window = account_windows[acct_id]

        # Prune entries older than 30 days
        cutoff = ts - datetime.timedelta(days=30)
        while window and window[0][0] < cutoff:
            window.popleft()

        # Compute avg BEFORE including current txn (prior history only)
        if window:
            avg = sum(a for _, a in window) / len(window)
        else:
            avg = amount  # no history yet — treat avg as equal to this txn

        pct_dev = round((amount - avg) / avg * 100, 2) if avg > 0 else 0.0

        txn["avg_30d_txn_amount"] = round(avg, 2)
        txn["pct_deviation_from_avg"] = pct_dev

        # Compute time_since_last_txn_hours
        last_ts = account_last_ts.get(acct_id)
        if last_ts is not None:
            txn["time_since_last_txn_hours"] = round(
                (ts - last_ts).total_seconds() / 3600, 2
            )
        # else: leave as None (first transaction for this account)

        window.append((ts, amount))
        account_last_ts[acct_id] = ts

    return txns


def _build_summary(
    txns: List[Dict[str, Any]],
    accounts: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build a summary dict describing the embedded fraud."""
    total = len(txns)
    fraud_txns = [t for t in txns if t.get("is_fraud")]
    clean_txns = [t for t in txns if not t.get("is_fraud")]

    actual_fraud_rate = len(fraud_txns) / total if total > 0 else 0.0

    archetype_counts: Dict[str, int] = collections.Counter(
        t["fraud_archetype"] for t in fraud_txns if t.get("fraud_archetype")
    )
    ring_ids: set = {t["ring_id"] for t in fraud_txns if t.get("ring_id")}

    fraud_accounts = [a for a in accounts if a.get("is_fraud_account")]
    clean_accounts = [a for a in accounts if not a.get("is_fraud_account")]

    shared_device_txns = sum(1 for t in txns if t.get("shared_device_flag"))

    return {
        "total_transactions": total,
        "clean_transactions": len(clean_txns),
        "fraud_transactions": len(fraud_txns),
        "actual_fraud_rate": round(actual_fraud_rate, 4),
        "total_accounts": len(accounts),
        "clean_accounts": len(clean_accounts),
        "fraud_accounts": len(fraud_accounts),
        "fraud_rings_embedded": len(ring_ids),
        "ring_ids": sorted(ring_ids),
        "archetype_counts": dict(archetype_counts),
        "shared_device_transactions": shared_device_txns,
    }


def _json_default(obj: Any) -> Any:
    """JSON serializer for types not serializable by default."""
    if isinstance(obj, (datetime.date, datetime.datetime)):
        return obj.isoformat()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
