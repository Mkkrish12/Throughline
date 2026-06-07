"""
Test: actual fraud rate is within ±1% of the target for multiple seeds/difficulties.
"""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent import generate_dataset

TOLERANCE = 0.01  # ±1%


def _actual_fraud_rate(gt_file: str) -> float:
    with open(gt_file) as f:
        records = json.load(f)
    if not records:
        return 0.0
    fraud_count = sum(1 for r in records if r.get("is_fraud"))
    return fraud_count / len(records)


def test_fraud_rate_easy():
    with tempfile.TemporaryDirectory() as tmp:
        r = generate_dataset(
            n_accounts=150, n_transactions=1000,
            fraud_rate=0.08, difficulty="easy", seed=1, output_dir=tmp
        )
        rate = _actual_fraud_rate(r["gt_file"])
        assert abs(rate - 0.08) <= TOLERANCE, (
            f"Easy difficulty: fraud rate {rate:.4f} outside ±1% of 0.08"
        )


def test_fraud_rate_medium():
    with tempfile.TemporaryDirectory() as tmp:
        r = generate_dataset(
            n_accounts=150, n_transactions=1000,
            fraud_rate=0.08, difficulty="medium", seed=2, output_dir=tmp
        )
        rate = _actual_fraud_rate(r["gt_file"])
        assert abs(rate - 0.08) <= TOLERANCE, (
            f"Medium difficulty: fraud rate {rate:.4f} outside ±1% of 0.08"
        )


def test_fraud_rate_hard():
    with tempfile.TemporaryDirectory() as tmp:
        r = generate_dataset(
            n_accounts=150, n_transactions=1000,
            fraud_rate=0.08, difficulty="hard", seed=3, output_dir=tmp
        )
        rate = _actual_fraud_rate(r["gt_file"])
        assert abs(rate - 0.08) <= TOLERANCE, (
            f"Hard difficulty: fraud rate {rate:.4f} outside ±1% of 0.08"
        )


def test_fraud_rate_custom():
    """Custom fraud rate 5% should be honoured."""
    with tempfile.TemporaryDirectory() as tmp:
        r = generate_dataset(
            n_accounts=200, n_transactions=2000,
            fraud_rate=0.05, difficulty="medium", seed=99, output_dir=tmp
        )
        rate = _actual_fraud_rate(r["gt_file"])
        assert abs(rate - 0.05) <= TOLERANCE, (
            f"Custom 5% fraud rate: actual {rate:.4f} outside ±1%"
        )


def test_all_archetypes_present():
    """With all archetypes enabled, all five ring_id prefixes should appear."""
    with tempfile.TemporaryDirectory() as tmp:
        r = generate_dataset(
            n_accounts=300, n_transactions=2000,
            fraud_rate=0.10, difficulty="medium", seed=42, output_dir=tmp
        )
        with open(r["gt_file"]) as f:
            records = json.load(f)

        fraud_records = [rec for rec in records if rec.get("is_fraud")]
        archetypes_found = {rec.get("fraud_archetype") for rec in fraud_records}

        expected = {"night_ring", "hop_chain", "synthetic_cluster", "slow_bleed", "geo_ghost"}
        missing = expected - archetypes_found
        assert not missing, f"Archetypes not found in output: {missing}"


def test_single_archetype_only():
    """Requesting only night_ring should produce no other archetype fraud."""
    with tempfile.TemporaryDirectory() as tmp:
        r = generate_dataset(
            n_accounts=100, n_transactions=500,
            fraud_rate=0.08, archetypes=["night_ring"],
            difficulty="easy", seed=10, output_dir=tmp
        )
        with open(r["gt_file"]) as f:
            records = json.load(f)

        fraud_records = [rec for rec in records if rec.get("is_fraud")]
        archetypes_found = {rec.get("fraud_archetype") for rec in fraud_records}
        unexpected = archetypes_found - {"night_ring"}
        assert not unexpected, f"Unexpected archetypes in single-archetype run: {unexpected}"


if __name__ == "__main__":
    test_fraud_rate_easy()
    print("PASS: fraud rate easy")
    test_fraud_rate_medium()
    print("PASS: fraud rate medium")
    test_fraud_rate_hard()
    print("PASS: fraud rate hard")
    test_fraud_rate_custom()
    print("PASS: fraud rate custom 5%")
    test_all_archetypes_present()
    print("PASS: all archetypes present")
    test_single_archetype_only()
    print("PASS: single archetype only")
