"""
Meridian Fraud Dataset Generation Agent
========================================
Entry point exposing three interfaces:

1. Python function  — generate_dataset(...)
2. FastAPI endpoint — POST /generate
3. CLI (Typer)      — python agent.py [options]

Run the API server:
    uvicorn agent:app --reload --port 8000

Run via CLI:
    python agent.py --n-transactions 5000 --difficulty hard --seed 99
    python agent.py --archetypes night_ring hop_chain --seed 42
"""

from __future__ import annotations

import datetime
import random
import sys
from typing import Any, Dict, List, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Generator imports
# ---------------------------------------------------------------------------
from generator.accounts import generate_account_pool
from generator.clean_txns import generate_clean_transactions
from generator.assembler import assemble_and_write

from generator.archetypes import (
    night_ring,
    hop_chain,
    synthetic_cluster,
    slow_bleed,
    geo_ghost,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ALL_ARCHETYPES = ["night_ring", "hop_chain", "synthetic_cluster", "slow_bleed", "geo_ghost"]

ARCHETYPE_MODULES = {
    "night_ring":         night_ring,
    "hop_chain":          hop_chain,
    "synthetic_cluster":  synthetic_cluster,
    "slow_bleed":         slow_bleed,
    "geo_ghost":          geo_ghost,
}

# Approximate proportion of fraud budget each archetype consumes when enabled.
# Weights are relative; they are normalized at runtime.
ARCHETYPE_WEIGHTS = {
    "night_ring":         3.0,   # many ring rounds
    "hop_chain":          2.5,   # multiple chains
    "synthetic_cluster":  2.0,   # cluster txns
    "slow_bleed":         3.5,   # sustained daily volume
    "geo_ghost":          1.5,   # relatively few txns
}


# ---------------------------------------------------------------------------
# Core generation function
# ---------------------------------------------------------------------------

def generate_dataset(
    n_accounts: int = 300,
    n_transactions: int = 5000,
    fraud_rate: float = 0.08,
    archetypes: List[str] = None,
    difficulty: str = "medium",
    threshold: float = 500.0,
    seed: int = 42,
    output_dir: str = "./output",
) -> Dict[str, Any]:
    """
    Generate a synthetic fraud dataset.

    Parameters
    ----------
    n_accounts      : Number of synthetic accounts to create.
    n_transactions  : Target total transaction count.
    fraud_rate      : Target fraction of fraudulent transactions (±1% tolerance).
    archetypes      : List of fraud archetypes to embed. Defaults to all five.
    difficulty      : "easy", "medium", or "hard" — controls detection evasiveness.
    threshold       : Alert threshold the slow_bleed archetype probes (USD).
    seed            : Random seed for full reproducibility.
    output_dir      : Directory to write output JSON files into.

    Returns
    -------
    dict with keys:
        txn_file  — absolute path to transactions_[seed].json
        gt_file   — absolute path to ground_truth_[seed].json
        summary   — embedding summary (counts, archetype breakdown, etc.)
    """
    if archetypes is None:
        archetypes = list(ALL_ARCHETYPES)

    # Validate
    unknown = set(archetypes) - set(ALL_ARCHETYPES)
    if unknown:
        raise ValueError(f"Unknown archetypes: {unknown}. Valid: {ALL_ARCHETYPES}")
    if difficulty not in ("easy", "medium", "hard"):
        raise ValueError(f"difficulty must be 'easy', 'medium', or 'hard', got '{difficulty}'")
    if not (0.0 < fraud_rate < 1.0):
        raise ValueError(f"fraud_rate must be between 0 and 1, got {fraud_rate}")

    # --- Seed all randomness ---
    rng = np.random.default_rng(seed)
    random.seed(seed)

    # --- Date window: 90 days ending today ---
    end_date   = datetime.datetime.combine(datetime.date.today(), datetime.time(23, 59))
    start_date = end_date - datetime.timedelta(days=90)

    # --- Budget allocation ---
    n_fraud_target = int(n_transactions * fraud_rate)
    n_clean_target = n_transactions - n_fraud_target

    # Distribute fraud budget across enabled archetypes
    archetype_budgets = _allocate_budgets(archetypes, n_fraud_target, rng)

    # --- Generate account pool ---
    # Reserve enough accounts for fraud archetypes.
    # Each archetype needs roughly:
    #   night_ring:        12 accounts
    #   hop_chain:          8 accounts
    #   synthetic_cluster: 17 accounts (15 active + 2 shells)
    #   slow_bleed:         1 account
    #   geo_ghost:          1 account
    archetype_account_needs = {
        "night_ring":        12,
        "hop_chain":          8,
        "synthetic_cluster": 17,
        "slow_bleed":         1,
        "geo_ghost":          1,
    }
    fraud_accounts_needed = sum(archetype_account_needs[a] for a in archetypes)
    n_accounts_total = max(n_accounts, fraud_accounts_needed + 20)

    accounts = generate_account_pool(n_accounts_total, end_date.date(), rng)

    # --- Generate fraud transactions ---
    # Each archetype is trimmed independently to its own budget so no single
    # archetype crowds out others. Background/history txns (is_fraud=False)
    # produced by slow_bleed and geo_ghost are kept intact — they don't count
    # toward the fraud budget but help the assembler compute correct baselines.
    fraud_txns: List[Dict[str, Any]] = []
    ring_counter = 1
    fraud_account_cursor = 0  # index into accounts list for fraud account selection

    for archetype_name in archetypes:
        budget = archetype_budgets[archetype_name]
        if budget <= 0:
            continue

        # Slice of accounts reserved for this archetype
        n_needed = archetype_account_needs[archetype_name]
        fraud_slice = accounts[fraud_account_cursor: fraud_account_cursor + n_needed]
        fraud_account_cursor += n_needed

        module = ARCHETYPE_MODULES[archetype_name]

        if archetype_name == "slow_bleed":
            txns, _ = module.generate(
                accounts=fraud_slice,
                n_fraud_txns=budget,
                start_date=start_date,
                end_date=end_date,
                difficulty=difficulty,
                threshold=threshold,
                ring_counter=ring_counter,
                rng=rng,
            )
        else:
            txns, _ = module.generate(
                accounts=fraud_slice,
                n_fraud_txns=budget,
                start_date=start_date,
                end_date=end_date,
                difficulty=difficulty,
                ring_counter=ring_counter,
                rng=rng,
            )

        # Trim is_fraud=True transactions to the per-archetype budget.
        # is_fraud=False background transactions are always kept.
        actual_fraud = [t for t in txns if t.get("is_fraud")]
        background   = [t for t in txns if not t.get("is_fraud")]
        if len(actual_fraud) > budget:
            keep_idx = set(rng.choice(len(actual_fraud), size=budget, replace=False).tolist())
            actual_fraud = [t for i, t in enumerate(actual_fraud) if i in keep_idx]
        fraud_txns.extend(actual_fraud + background)
        ring_counter += 1

    # --- Verify total is_fraud count and pad/trim globally if needed ---
    total_fraud_labeled = sum(1 for t in fraud_txns if t.get("is_fraud"))
    if total_fraud_labeled > n_fraud_target:
        # Rare edge case: trim excess from fraud-labeled txns globally
        fraud_only   = [t for t in fraud_txns if t.get("is_fraud")]
        background_all = [t for t in fraud_txns if not t.get("is_fraud")]
        keep_idx = set(rng.choice(len(fraud_only), size=n_fraud_target, replace=False).tolist())
        fraud_only = [t for i, t in enumerate(fraud_only) if i in keep_idx]
        fraud_txns = fraud_only + background_all

    # --- Generate clean transactions ---
    # Background history txns (is_fraud=False, from slow_bleed/geo_ghost) count
    # toward the total transaction budget so they don't inflate the dataset size.
    actual_fraud_count   = sum(1 for t in fraud_txns if t.get("is_fraud"))
    background_count     = sum(1 for t in fraud_txns if not t.get("is_fraud"))
    n_clean_actual = max(0, n_transactions - actual_fraud_count - background_count)
    clean_txns = generate_clean_transactions(
        accounts=accounts,
        n_clean=n_clean_actual,
        start_date=start_date,
        end_date=end_date,
        rng=rng,
    )

    all_txns = fraud_txns + clean_txns

    # --- Assemble and write ---
    result = assemble_and_write(
        all_txns=all_txns,
        accounts=accounts,
        seed=seed,
        output_dir=output_dir,
    )

    # Verify fraud rate is within ±1%
    actual_rate = result["summary"]["actual_fraud_rate"]
    if abs(actual_rate - fraud_rate) > 0.01:
        import warnings
        warnings.warn(
            f"Actual fraud rate {actual_rate:.4f} deviates from target {fraud_rate:.4f} "
            f"by more than 1%. Consider adjusting n_transactions or fraud_rate."
        )

    return result


# ---------------------------------------------------------------------------
# Fraud budget helpers
# ---------------------------------------------------------------------------

def _allocate_budgets(
    archetypes: List[str],
    total_budget: int,
    rng: np.random.Generator,
) -> Dict[str, int]:
    """Allocate fraud transaction budget across archetypes proportionally."""
    weights = np.array([ARCHETYPE_WEIGHTS[a] for a in archetypes], dtype=float)
    weights /= weights.sum()
    raw = (weights * total_budget).astype(int)
    remainder = total_budget - raw.sum()
    # Give remainder to the first archetype
    if remainder > 0 and len(raw) > 0:
        raw[0] += remainder
    return {a: int(b) for a, b in zip(archetypes, raw)}



# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

try:
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field

    app = FastAPI(
        title="Meridian Fraud Dataset Agent",
        description=(
            "Generates synthetic bank transaction datasets with embedded fraud patterns "
            "for testing graph-based fraud detection systems."
        ),
        version="1.0.0",
    )

    class GenerateRequest(BaseModel):
        n_accounts: int = Field(300, ge=50, le=10000)
        n_transactions: int = Field(5000, ge=100, le=500000)
        fraud_rate: float = Field(0.08, gt=0.0, lt=1.0)
        archetypes: List[str] = Field(default_factory=lambda: list(ALL_ARCHETYPES))
        difficulty: str = Field("medium", pattern="^(easy|medium|hard)$")
        threshold: float = Field(500.0, gt=0.0)
        seed: int = Field(42)
        output_dir: str = Field("./output")

    @app.get("/health")
    def health():
        return {"status": "ok", "agent": "meridian-data-agent"}

    @app.post("/generate")
    def generate_endpoint(req: GenerateRequest):
        try:
            result = generate_dataset(
                n_accounts=req.n_accounts,
                n_transactions=req.n_transactions,
                fraud_rate=req.fraud_rate,
                archetypes=req.archetypes,
                difficulty=req.difficulty,
                threshold=req.threshold,
                seed=req.seed,
                output_dir=req.output_dir,
            )
            return JSONResponse(content=result)
        except Exception as exc:
            return JSONResponse(status_code=422, content={"error": str(exc)})

except ImportError:
    app = None  # FastAPI not installed — CLI and function API still work


# ---------------------------------------------------------------------------
# CLI (Typer)
# ---------------------------------------------------------------------------

try:
    import typer

    cli = typer.Typer(
        name="meridian-data-agent",
        help="Generate synthetic bank fraud datasets for Meridian.",
        add_completion=False,
    )

    @cli.command()
    def main(
        n_accounts: int = typer.Option(300, "--n-accounts", help="Number of accounts"),
        n_transactions: int = typer.Option(5000, "--n-transactions", help="Total transactions"),
        fraud_rate: float = typer.Option(0.08, "--fraud-rate", help="Target fraud fraction"),
        archetypes: Optional[str] = typer.Option(
            None, "--archetypes",
            help="Comma- or space-separated archetypes to embed. "
                 "E.g. 'night_ring hop_chain' or 'night_ring,hop_chain'. "
                 "Defaults to all five.",
        ),
        difficulty: str = typer.Option("medium", "--difficulty", help="easy|medium|hard"),
        threshold: float = typer.Option(500.0, "--threshold", help="Alert threshold (USD)"),
        seed: int = typer.Option(42, "--seed", help="Random seed"),
        output_dir: str = typer.Option("./output", "--output-dir", help="Output directory"),
    ):
        """Generate a Meridian synthetic fraud dataset."""
        if archetypes:
            # Accept both comma-separated and space-separated (quoted string from CLI)
            arcs = [a.strip() for a in archetypes.replace(",", " ").split() if a.strip()]
        else:
            arcs = list(ALL_ARCHETYPES)

        typer.echo(f"Generating dataset: seed={seed}, difficulty={difficulty}, "
                   f"n_transactions={n_transactions}, fraud_rate={fraud_rate}")
        typer.echo(f"Archetypes: {arcs}")

        result = generate_dataset(
            n_accounts=n_accounts,
            n_transactions=n_transactions,
            fraud_rate=fraud_rate,
            archetypes=arcs,
            difficulty=difficulty,
            threshold=threshold,
            seed=seed,
            output_dir=output_dir,
        )

        summary = result["summary"]
        typer.echo("\n--- Generation Complete ---")
        typer.echo(f"  Transaction file : {result['txn_file']}")
        typer.echo(f"  Ground truth file: {result['gt_file']}")
        typer.echo(f"  Total transactions : {summary['total_transactions']}")
        typer.echo(f"  Fraud transactions : {summary['fraud_transactions']} "
                   f"({summary['actual_fraud_rate']:.1%})")
        typer.echo(f"  Clean transactions : {summary['clean_transactions']}")
        typer.echo(f"  Fraud rings        : {summary['fraud_rings_embedded']}")
        typer.echo(f"  Archetype breakdown: {summary['archetype_counts']}")

    if __name__ == "__main__":
        cli()

except ImportError:
    # Typer not installed — fall back to argparse
    if __name__ == "__main__":
        import argparse
        parser = argparse.ArgumentParser(description="Meridian Fraud Dataset Agent")
        parser.add_argument("--n-accounts", type=int, default=300)
        parser.add_argument("--n-transactions", type=int, default=5000)
        parser.add_argument("--fraud-rate", type=float, default=0.08)
        parser.add_argument("--archetypes", nargs="+", default=None)
        parser.add_argument("--difficulty", default="medium")
        parser.add_argument("--threshold", type=float, default=500.0)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--output-dir", default="./output")
        args = parser.parse_args()

        result = generate_dataset(
            n_accounts=args.n_accounts,
            n_transactions=args.n_transactions,
            fraud_rate=args.fraud_rate,
            archetypes=args.archetypes,
            difficulty=args.difficulty,
            threshold=args.threshold,
            seed=args.seed,
            output_dir=args.output_dir,
        )
        print(result)
