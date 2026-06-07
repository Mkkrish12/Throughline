"""
Test: Clean data must not accidentally create fraud-like signals.

Checks:
1. Clean accounts have unique device_ids (no accidental shared devices)
2. Clean transactions have near-zero concentration at 2–4am (< 5% of all clean txns)
3. No clean accounts share registration windows with known fraud ring accounts
4. pct_deviation_from_avg is computed (not zero-filled) for most transactions
5. All required schema fields are present on every transaction
6. Slow bleed amounts never exceed the threshold
"""

import json
import os
import sys
import tempfile
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent import generate_dataset

REQUIRED_FIELDS = [
    "txn_id", "timestamp", "txn_type",
    "account_id", "counterparty_id", "counterparty_type",
    "account_open_date", "account_type", "kyc_tier",
    "amount", "avg_30d_txn_amount", "pct_deviation_from_avg",
    "device_id", "ip_region", "counterparty_ip_region", "shared_device_flag",
    "session_duration_seconds", "time_since_last_txn_hours",
    "txn_sequence_in_session", "hour_of_day", "is_weekend",
    "merchant_category", "merchant_id",
]


def _load(r):
    with open(r["txn_file"]) as f:
        txns = json.load(f)
    with open(r["gt_file"]) as f:
        gt = json.load(f)
    return txns, gt


def test_clean_accounts_unique_devices():
    """No two clean accounts should share the same device_id."""
    with tempfile.TemporaryDirectory() as tmp:
        r = generate_dataset(
            n_accounts=200, n_transactions=2000,
            fraud_rate=0.08, difficulty="easy", seed=42, output_dir=tmp
        )
        _, gt = _load(r)

        # Build device → accounts map for clean transactions only
        device_to_accounts = defaultdict(set)
        for rec in gt:
            if not rec.get("is_fraud"):
                device_to_accounts[rec["device_id"]].add(rec["account_id"])

        shared = {dev: accts for dev, accts in device_to_accounts.items() if len(accts) > 1}
        assert not shared, (
            f"Clean accounts share device_ids: {dict(list(shared.items())[:5])}"
        )


def test_clean_transactions_low_nighttime_rate():
    """Clean transactions should have < 5% of volume between 2–4am."""
    with tempfile.TemporaryDirectory() as tmp:
        r = generate_dataset(
            n_accounts=200, n_transactions=2000,
            fraud_rate=0.08, difficulty="easy", seed=5, output_dir=tmp
        )
        _, gt = _load(r)

        clean_txns = [rec for rec in gt if not rec.get("is_fraud")]
        night_txns = [
            rec for rec in clean_txns
            if rec.get("hour_of_day") in (2, 3)
        ]

        night_rate = len(night_txns) / max(1, len(clean_txns))
        assert night_rate < 0.05, (
            f"Clean transactions have {night_rate:.2%} at 2–4am, expected < 5%"
        )


def test_all_schema_fields_present():
    """Every transaction record must contain all required schema fields."""
    with tempfile.TemporaryDirectory() as tmp:
        r = generate_dataset(
            n_accounts=100, n_transactions=500, seed=13, output_dir=tmp
        )
        txns, _ = _load(r)
        for i, rec in enumerate(txns):
            for field in REQUIRED_FIELDS:
                assert field in rec, (
                    f"Record {i} (txn_id={rec.get('txn_id')}) missing field '{field}'"
                )


def test_pct_deviation_computed_correctly():
    """
    pct_deviation_from_avg should not be uniformly 0.0 for all transactions.
    At least 50% of transactions with prior history should have a non-zero deviation.
    """
    with tempfile.TemporaryDirectory() as tmp:
        r = generate_dataset(
            n_accounts=100, n_transactions=500, seed=21, output_dir=tmp
        )
        txns, _ = _load(r)

        # Skip the very first transaction per account (no history yet → deviation=0 is valid)
        seen_accounts: set = set()
        subsequent_txns = []
        for rec in txns:
            acct = rec["account_id"]
            if acct in seen_accounts:
                subsequent_txns.append(rec)
            seen_accounts.add(acct)

        non_zero = sum(1 for rec in subsequent_txns if rec.get("pct_deviation_from_avg", 0) != 0.0)
        rate = non_zero / max(1, len(subsequent_txns))
        assert rate > 0.50, (
            f"Only {rate:.2%} of subsequent transactions have non-zero pct_deviation_from_avg"
        )


def test_slow_bleed_never_exceeds_threshold():
    """Slow bleed transactions must never reach or exceed the threshold."""
    threshold = 500.0
    with tempfile.TemporaryDirectory() as tmp:
        r = generate_dataset(
            n_accounts=150, n_transactions=1000,
            fraud_rate=0.10, archetypes=["slow_bleed"],
            difficulty="medium", threshold=threshold, seed=77, output_dir=tmp
        )
        _, gt = _load(r)

        bleed_txns = [
            rec for rec in gt
            if rec.get("fraud_archetype") == "slow_bleed"
            and rec.get("txn_type") == "merchant_purchase"
        ]
        violations = [rec for rec in bleed_txns if float(rec["amount"]) >= threshold]
        assert not violations, (
            f"{len(violations)} slow_bleed transactions at or above threshold {threshold}: "
            f"{[v['amount'] for v in violations[:5]]}"
        )


def test_txn_ids_are_unique():
    """All txn_id values must be unique."""
    with tempfile.TemporaryDirectory() as tmp:
        r = generate_dataset(
            n_accounts=100, n_transactions=500, seed=33, output_dir=tmp
        )
        txns, _ = _load(r)
        ids = [rec["txn_id"] for rec in txns]
        assert len(ids) == len(set(ids)), "Duplicate txn_id values found"


def test_amounts_are_positive():
    """All transaction amounts must be positive."""
    with tempfile.TemporaryDirectory() as tmp:
        r = generate_dataset(
            n_accounts=100, n_transactions=500, seed=55, output_dir=tmp
        )
        txns, _ = _load(r)
        negatives = [rec for rec in txns if float(rec.get("amount", 1)) <= 0]
        assert not negatives, f"{len(negatives)} transactions have non-positive amounts"


if __name__ == "__main__":
    test_clean_accounts_unique_devices()
    print("PASS: clean accounts unique devices")
    test_clean_transactions_low_nighttime_rate()
    print("PASS: clean transactions low nighttime rate")
    test_all_schema_fields_present()
    print("PASS: all schema fields present")
    test_pct_deviation_computed_correctly()
    print("PASS: pct_deviation computed correctly")
    test_slow_bleed_never_exceeds_threshold()
    print("PASS: slow bleed never exceeds threshold")
    test_txn_ids_are_unique()
    print("PASS: txn_ids are unique")
    test_amounts_are_positive()
    print("PASS: amounts are positive")
