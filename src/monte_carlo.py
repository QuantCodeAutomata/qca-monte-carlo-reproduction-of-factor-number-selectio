"""
Monte Carlo simulation engine for Bai and Ng (2002) factor-number selection.

Runs 1000 replications per (scenario, N, T) design cell and computes
mean selected factor counts for all 12 criteria.

Custom implementation — Context7 found no library equivalent for this MC design.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.bai_ng_criteria import CRITERION_NAMES, compute_all_criteria, select_k
from src.data_generation import (
    MAIN_TABLE_SIZES,
    SCENARIO_PARAMS,
    generate_panel,
    preprocess_panel,
)

logger = logging.getLogger(__name__)


@dataclass
class MCResult:
    """Container for Monte Carlo results for a single design cell."""

    scenario: str
    T: int
    N: int
    r: int
    theta: float
    kmax: int
    n_replications: int
    # Mean selected k for each criterion
    mean_k: dict[str, float] = field(default_factory=dict)
    # All selected k values per replication: criterion → array of length n_replications
    all_k: dict[str, np.ndarray] = field(default_factory=dict)
    # Fraction of replications selecting exactly r
    pct_correct: dict[str, float] = field(default_factory=dict)
    seed: int = 0


def run_single_replication(
    T: int,
    N: int,
    r: int,
    theta: float,
    scenario: str,
    kmax: int,
    rng: np.random.Generator,
) -> dict[str, int]:
    """
    Run a single Monte Carlo replication.

    Parameters
    ----------
    T, N : int
        Panel dimensions.
    r : int
        True number of factors.
    theta : float
        Idiosyncratic variance scaling.
    scenario : str
        DGP scenario name.
    kmax : int
        Maximum number of factors to consider.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    dict mapping criterion name → selected k_hat.
    """
    # Generate raw panel
    X_raw = generate_panel(T, N, r, theta, scenario, rng)

    # Preprocess: demean + unit-variance standardization
    X = preprocess_panel(X_raw, standardize=True)

    # Compute all criteria
    criteria = compute_all_criteria(X, kmax=kmax)

    # Select k for each criterion
    selected = {}
    for name in CRITERION_NAMES:
        selected[name] = select_k(criteria[name])

    return selected


def run_monte_carlo(
    scenario_key: str,
    panel_sizes: Optional[list[tuple[int, int]]] = None,
    n_replications: int = 1000,
    kmax: int = 8,
    base_seed: int = 42,
) -> list[MCResult]:
    """
    Run Monte Carlo experiment for a given scenario across all panel sizes.

    Parameters
    ----------
    scenario_key : str
        Key into SCENARIO_PARAMS (e.g., 'baseline_r5').
    panel_sizes : list of (T, N) tuples, optional
        Panel size configurations. Defaults to MAIN_TABLE_SIZES.
    n_replications : int
        Number of Monte Carlo replications per design cell.
    kmax : int
        Maximum number of factors to consider.
    base_seed : int
        Base random seed for reproducibility.

    Returns
    -------
    list of MCResult objects, one per (T, N) configuration.
    """
    if panel_sizes is None:
        panel_sizes = MAIN_TABLE_SIZES

    params = SCENARIO_PARAMS[scenario_key]
    r = params["r"]
    theta = params["theta"]
    scenario = params["scenario"]

    results = []

    for T, N in panel_sizes:
        logger.info(
            "Running MC: scenario=%s, T=%d, N=%d, r=%d, theta=%.1f",
            scenario_key, T, N, r, theta,
        )

        # Deterministic seed per design cell
        cell_seed = base_seed + hash((scenario_key, T, N)) % (2 ** 31)
        rng = np.random.default_rng(cell_seed)

        # Storage for selected k per replication
        all_k: dict[str, list[int]] = {name: [] for name in CRITERION_NAMES}

        for rep in range(n_replications):
            selected = run_single_replication(T, N, r, theta, scenario, kmax, rng)
            for name in CRITERION_NAMES:
                all_k[name].append(selected[name])

        # Compute summary statistics
        mean_k = {}
        pct_correct = {}
        all_k_arrays = {}
        for name in CRITERION_NAMES:
            arr = np.array(all_k[name])
            all_k_arrays[name] = arr
            mean_k[name] = float(np.mean(arr))
            pct_correct[name] = float(np.mean(arr == r))

        result = MCResult(
            scenario=scenario_key,
            T=T,
            N=N,
            r=r,
            theta=theta,
            kmax=kmax,
            n_replications=n_replications,
            mean_k=mean_k,
            all_k=all_k_arrays,
            pct_correct=pct_correct,
            seed=cell_seed,
        )
        results.append(result)

    return results


def results_to_dataframe(results: list[MCResult]) -> pd.DataFrame:
    """
    Convert list of MCResult objects to a summary DataFrame.

    Parameters
    ----------
    results : list of MCResult

    Returns
    -------
    pd.DataFrame with columns: scenario, T, N, r, theta, kmax, seed,
        and one column per criterion showing mean selected k.
    """
    rows = []
    for res in results:
        row = {
            "scenario": res.scenario,
            "T": res.T,
            "N": res.N,
            "r": res.r,
            "theta": res.theta,
            "kmax": res.kmax,
            "seed": res.seed,
            "n_replications": res.n_replications,
        }
        for name in CRITERION_NAMES:
            row[name] = round(res.mean_k[name], 3)
        rows.append(row)

    return pd.DataFrame(rows)


def run_all_scenarios(
    panel_sizes: Optional[list[tuple[int, int]]] = None,
    n_replications: int = 1000,
    kmax: int = 8,
    base_seed: int = 42,
) -> dict[str, list[MCResult]]:
    """
    Run all 8 Monte Carlo scenarios (Tables I–VIII).

    Parameters
    ----------
    panel_sizes : list of (T, N) tuples, optional
    n_replications : int
    kmax : int
    base_seed : int

    Returns
    -------
    dict mapping scenario_key → list of MCResult.
    """
    scenario_keys = list(SCENARIO_PARAMS.keys())
    all_results = {}

    for key in scenario_keys:
        logger.info("=== Starting scenario: %s ===", key)
        results = run_monte_carlo(
            scenario_key=key,
            panel_sizes=panel_sizes,
            n_replications=n_replications,
            kmax=kmax,
            base_seed=base_seed,
        )
        all_results[key] = results

    return all_results


# Table mapping: scenario_key → table number and description
TABLE_MAP: dict[str, tuple[int, str]] = {
    "baseline_r1": (1, "Table I: Baseline r=1, theta=1"),
    "baseline_r3": (2, "Table II: Baseline r=3, theta=3"),
    "baseline_r5": (3, "Table III: Baseline r=5, theta=5"),
    "heteroskedastic": (4, "Table IV: Heteroskedastic r=5, theta=5"),
    "large_variance": (5, "Table V: Larger variance r=5, theta=10"),
    "serial": (6, "Table VI: Serial dependence r=5, theta=5, rho=0.5"),
    "cross_sectional": (7, "Table VII: Cross-sectional dependence r=5, theta=5, beta=0.20"),
    "combined": (8, "Table VIII: Combined dependence r=5, theta=5, rho=0.5, beta=0.20"),
}
