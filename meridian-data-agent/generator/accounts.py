"""
Account pool generation for Meridian fraud dataset.

Produces a list of account dicts with realistic demographic distributions.
Clean accounts get unique device_ids and US-state ip_regions.
Fraud-ring slots are reserved by the caller and mutated by archetype generators.
"""

from __future__ import annotations

import datetime
from typing import List, Dict, Any

import numpy as np

US_STATES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
    "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
    "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
    "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
]

ACCOUNT_TYPES = ["checking", "savings", "business"]
ACCOUNT_TYPE_WEIGHTS = [0.50, 0.30, 0.20]

KYC_TIERS = ["basic", "enhanced", "premium"]
KYC_TIER_WEIGHTS = [0.60, 0.30, 0.10]


def generate_account_pool(
    n_accounts: int,
    end_date: datetime.date,
    rng: np.random.Generator,
) -> List[Dict[str, Any]]:
    """
    Generate a pool of n_accounts synthetic bank accounts.

    Each account contains:
        account_id, account_open_date, account_type, kyc_tier,
        device_id, ip_region, avg_30d_baseline (log-normal draw for clean txn seeding)

    account_open_date is spread across 60–540 days before end_date so that
    clean accounts have a wide, realistic distribution and never cluster
    in the narrow windows reserved for fraud archetypes.
    """
    accounts: List[Dict[str, Any]] = []

    account_types = rng.choice(
        ACCOUNT_TYPES, size=n_accounts, p=ACCOUNT_TYPE_WEIGHTS
    )
    kyc_tiers = rng.choice(
        KYC_TIERS, size=n_accounts, p=KYC_TIER_WEIGHTS
    )

    # Spread open dates across 60–540 days back from end_date.
    # Using a right-skewed distribution so more accounts are "established"
    # and fewer are brand-new (realistic for a community bank).
    days_back = rng.integers(60, 541, size=n_accounts)

    # Baseline avg transaction amounts by account type (log-normal parameters)
    baseline_means = {"checking": 180.0, "savings": 120.0, "business": 420.0}
    baseline_sigmas = {"checking": 0.6, "savings": 0.5, "business": 0.7}

    used_device_ids: set = set()

    for i in range(n_accounts):
        acct_type = account_types[i]
        open_date = end_date - datetime.timedelta(days=int(days_back[i]))

        # Generate a unique device id for each clean account
        device_id = _unique_device_id(i, used_device_ids, rng)
        used_device_ids.add(device_id)

        mu = np.log(baseline_means[acct_type]) - 0.5 * baseline_sigmas[acct_type] ** 2
        avg_baseline = float(rng.lognormal(mu, baseline_sigmas[acct_type]))

        state = rng.choice(US_STATES)

        accounts.append(
            {
                "account_id": f"AC-{i + 1:04d}",
                "account_open_date": open_date.strftime("%m/%d/%Y"),
                "account_type": acct_type,
                "kyc_tier": kyc_tiers[i],
                "device_id": device_id,
                "ip_region": state,
                "avg_30d_baseline": round(avg_baseline, 2),
                # fraud archetype fields — set by archetype generators
                "is_fraud_account": False,
                "fraud_archetype": None,
                "ring_id": None,
            }
        )

    return accounts


def _unique_device_id(
    index: int,
    used: set,
    rng: np.random.Generator,
) -> str:
    """Return a DV-NNNNN device id that is not already in `used`."""
    candidate = f"DV-{rng.integers(10000, 99999):05d}"
    # Resolve rare collisions deterministically
    while candidate in used:
        candidate = f"DV-{(int(candidate[3:]) + index + 1) % 90000 + 10000:05d}"
    return candidate


def build_account_index(accounts: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Return a dict keyed by account_id for O(1) lookup."""
    return {a["account_id"]: a for a in accounts}
