"""
Test: same seed always produces identical output files (sha256 hash comparison).
"""

import hashlib
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent import generate_dataset


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_identical_output_same_seed():
    """Two calls with the same seed must produce bit-identical JSON files."""
    with tempfile.TemporaryDirectory() as tmp:
        dir1 = os.path.join(tmp, "run1")
        dir2 = os.path.join(tmp, "run2")

        r1 = generate_dataset(
            n_accounts=100,
            n_transactions=500,
            fraud_rate=0.08,
            seed=42,
            output_dir=dir1,
        )
        r2 = generate_dataset(
            n_accounts=100,
            n_transactions=500,
            fraud_rate=0.08,
            seed=42,
            output_dir=dir2,
        )

        assert _file_sha256(r1["txn_file"]) == _file_sha256(r2["txn_file"]), (
            "Transaction files differ between runs with the same seed"
        )
        assert _file_sha256(r1["gt_file"]) == _file_sha256(r2["gt_file"]), (
            "Ground truth files differ between runs with the same seed"
        )


def test_different_seeds_produce_different_output():
    """Different seeds must produce different files."""
    with tempfile.TemporaryDirectory() as tmp:
        dir1 = os.path.join(tmp, "seed42")
        dir2 = os.path.join(tmp, "seed99")

        r1 = generate_dataset(n_accounts=100, n_transactions=500, seed=42, output_dir=dir1)
        r2 = generate_dataset(n_accounts=100, n_transactions=500, seed=99, output_dir=dir2)

        assert _file_sha256(r1["txn_file"]) != _file_sha256(r2["txn_file"]), (
            "Different seeds produced identical transaction files"
        )


def test_ground_truth_contains_all_fields():
    """Ground truth file must contain is_fraud, fraud_archetype, and ring_id."""
    with tempfile.TemporaryDirectory() as tmp:
        r = generate_dataset(n_accounts=50, n_transactions=200, seed=7, output_dir=tmp)
        with open(r["gt_file"]) as f:
            records = json.load(f)
        assert len(records) > 0
        sample = records[0]
        for field in ("is_fraud", "fraud_archetype", "ring_id", "txn_id"):
            assert field in sample, f"Missing field '{field}' in ground truth"


def test_detection_dataset_has_no_ground_truth_fields():
    """Detection dataset must NOT contain is_fraud, fraud_archetype, or ring_id."""
    with tempfile.TemporaryDirectory() as tmp:
        r = generate_dataset(n_accounts=50, n_transactions=200, seed=7, output_dir=tmp)
        with open(r["txn_file"]) as f:
            records = json.load(f)
        assert len(records) > 0
        sample = records[0]
        for field in ("is_fraud", "fraud_archetype", "ring_id"):
            assert field not in sample, (
                f"Ground truth field '{field}' leaked into detection dataset"
            )


if __name__ == "__main__":
    test_identical_output_same_seed()
    print("PASS: identical output same seed")
    test_different_seeds_produce_different_output()
    print("PASS: different seeds produce different output")
    test_ground_truth_contains_all_fields()
    print("PASS: ground truth contains all fields")
    test_detection_dataset_has_no_ground_truth_fields()
    print("PASS: detection dataset has no ground truth fields")
