"""
Integration tests for the Monte Carlo simulation engine.

Tests verify:
- Single replication runs correctly
- Results have correct structure
- Mean selected k is close to true r for large panels
- Reproducibility with fixed seeds
- DataFrame conversion works
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.bai_ng_criteria import CRITERION_NAMES
from src.monte_carlo import (
    MCResult,
    TABLE_MAP,
    results_to_dataframe,
    run_monte_carlo,
    run_single_replication,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


# ─── Tests: run_single_replication ───────────────────────────────────────────

class TestRunSingleReplication:
    """Tests for single Monte Carlo replication."""

    def test_returns_all_criteria(self, rng: np.random.Generator) -> None:
        """Single replication returns all 12 criteria."""
        selected = run_single_replication(
            T=50, N=30, r=3, theta=3.0, scenario="baseline", kmax=8, rng=rng
        )
        for name in CRITERION_NAMES:
            assert name in selected, f"Missing criterion: {name}"

    def test_selected_k_in_range(self, rng: np.random.Generator) -> None:
        """Selected k is in [0, kmax] for all criteria."""
        kmax = 8
        selected = run_single_replication(
            T=50, N=30, r=3, theta=3.0, scenario="baseline", kmax=kmax, rng=rng
        )
        for name, k in selected.items():
            assert 0 <= k <= kmax, f"{name}: k={k} out of range [0, {kmax}]"

    def test_all_scenarios_run(self, rng: np.random.Generator) -> None:
        """All scenarios complete without errors."""
        scenarios = [
            "baseline", "heteroskedastic", "large_variance",
            "serial", "cross_sectional", "combined",
        ]
        for scenario in scenarios:
            selected = run_single_replication(
                T=40, N=30, r=3, theta=3.0, scenario=scenario, kmax=5, rng=rng
            )
            assert len(selected) == len(CRITERION_NAMES)

    def test_reproducibility(self) -> None:
        """Same seed produces same results."""
        rng1 = np.random.default_rng(999)
        rng2 = np.random.default_rng(999)
        s1 = run_single_replication(30, 20, 2, 2.0, "baseline", 5, rng1)
        s2 = run_single_replication(30, 20, 2, 2.0, "baseline", 5, rng2)
        assert s1 == s2


# ─── Tests: run_monte_carlo ───────────────────────────────────────────────────

class TestRunMonteCarlo:
    """Tests for the Monte Carlo runner."""

    def test_returns_correct_number_of_results(self) -> None:
        """Returns one MCResult per panel size."""
        panel_sizes = [(50, 30), (100, 60)]
        results = run_monte_carlo(
            scenario_key="baseline_r3",
            panel_sizes=panel_sizes,
            n_replications=10,
            kmax=5,
            base_seed=42,
        )
        assert len(results) == len(panel_sizes)

    def test_result_metadata(self) -> None:
        """MCResult has correct metadata."""
        panel_sizes = [(50, 30)]
        results = run_monte_carlo(
            scenario_key="baseline_r3",
            panel_sizes=panel_sizes,
            n_replications=5,
            kmax=5,
            base_seed=42,
        )
        res = results[0]
        assert res.T == 50
        assert res.N == 30
        assert res.r == 3
        assert res.theta == 3.0
        assert res.n_replications == 5
        assert res.kmax == 5

    def test_mean_k_in_range(self) -> None:
        """Mean selected k is in [0, kmax] for all criteria."""
        panel_sizes = [(50, 30)]
        results = run_monte_carlo(
            scenario_key="baseline_r3",
            panel_sizes=panel_sizes,
            n_replications=10,
            kmax=8,
            base_seed=42,
        )
        res = results[0]
        for name in CRITERION_NAMES:
            assert 0 <= res.mean_k[name] <= 8, (
                f"{name}: mean_k={res.mean_k[name]} out of range"
            )

    def test_all_k_arrays_length(self) -> None:
        """all_k arrays have length n_replications."""
        n_rep = 15
        panel_sizes = [(40, 25)]
        results = run_monte_carlo(
            scenario_key="baseline_r1",
            panel_sizes=panel_sizes,
            n_replications=n_rep,
            kmax=5,
            base_seed=42,
        )
        res = results[0]
        for name in CRITERION_NAMES:
            assert len(res.all_k[name]) == n_rep

    def test_pct_correct_between_0_and_1(self) -> None:
        """Percentage correct is between 0 and 1."""
        panel_sizes = [(50, 30)]
        results = run_monte_carlo(
            scenario_key="baseline_r3",
            panel_sizes=panel_sizes,
            n_replications=20,
            kmax=8,
            base_seed=42,
        )
        res = results[0]
        for name in CRITERION_NAMES:
            assert 0.0 <= res.pct_correct[name] <= 1.0

    def test_large_panel_ic_selects_r(self) -> None:
        """For large panels, IC_p1 and IC_p2 should select true r most of the time."""
        panel_sizes = [(500, 200)]
        results = run_monte_carlo(
            scenario_key="baseline_r3",
            panel_sizes=panel_sizes,
            n_replications=50,
            kmax=8,
            base_seed=42,
        )
        res = results[0]
        # IC_p1 and IC_p2 should select r=3 in most replications
        assert res.pct_correct["IC_p1"] > 0.7, (
            f"IC_p1 correct rate {res.pct_correct['IC_p1']:.2f} too low"
        )
        assert res.pct_correct["IC_p2"] > 0.7, (
            f"IC_p2 correct rate {res.pct_correct['IC_p2']:.2f} too low"
        )

    def test_deterministic_with_same_seed(self) -> None:
        """Same base_seed produces identical results."""
        panel_sizes = [(30, 20)]
        r1 = run_monte_carlo(
            "baseline_r1", panel_sizes, n_replications=5, kmax=4, base_seed=100
        )
        r2 = run_monte_carlo(
            "baseline_r1", panel_sizes, n_replications=5, kmax=4, base_seed=100
        )
        for name in CRITERION_NAMES:
            np.testing.assert_array_equal(r1[0].all_k[name], r2[0].all_k[name])


# ─── Tests: results_to_dataframe ─────────────────────────────────────────────

class TestResultsToDataframe:
    """Tests for DataFrame conversion."""

    def test_returns_dataframe(self) -> None:
        """Returns a pandas DataFrame."""
        panel_sizes = [(50, 30), (100, 60)]
        results = run_monte_carlo(
            "baseline_r3", panel_sizes, n_replications=5, kmax=5, base_seed=42
        )
        df = results_to_dataframe(results)
        assert isinstance(df, pd.DataFrame)

    def test_correct_columns(self) -> None:
        """DataFrame has all required columns."""
        panel_sizes = [(50, 30)]
        results = run_monte_carlo(
            "baseline_r3", panel_sizes, n_replications=5, kmax=5, base_seed=42
        )
        df = results_to_dataframe(results)
        required_cols = ["scenario", "T", "N", "r", "theta", "kmax"] + CRITERION_NAMES
        for col in required_cols:
            assert col in df.columns, f"Missing column: {col}"

    def test_correct_number_of_rows(self) -> None:
        """DataFrame has one row per design cell."""
        panel_sizes = [(50, 30), (100, 60), (200, 100)]
        results = run_monte_carlo(
            "baseline_r3", panel_sizes, n_replications=5, kmax=5, base_seed=42
        )
        df = results_to_dataframe(results)
        assert len(df) == len(panel_sizes)


# ─── Tests: TABLE_MAP ─────────────────────────────────────────────────────────

class TestTableMap:
    """Tests for table mapping."""

    def test_all_scenarios_in_table_map(self) -> None:
        """All 8 scenarios have table entries."""
        from src.data_generation import SCENARIO_PARAMS
        for key in SCENARIO_PARAMS:
            assert key in TABLE_MAP, f"Missing table entry for: {key}"

    def test_table_numbers_unique(self) -> None:
        """Table numbers are unique."""
        table_nums = [v[0] for v in TABLE_MAP.values()]
        assert len(table_nums) == len(set(table_nums))

    def test_table_numbers_range(self) -> None:
        """Table numbers are 1–8."""
        table_nums = sorted(v[0] for v in TABLE_MAP.values())
        assert table_nums == list(range(1, 9))


# ─── Tests: Methodology Adherence ────────────────────────────────────────────

class TestMethodologyAdherence:
    """Tests verifying adherence to Bai-Ng (2002) methodology."""

    def test_preprocessing_demeaned(self) -> None:
        """Preprocessed data has zero column means."""
        from src.data_generation import generate_panel, preprocess_panel
        rng = np.random.default_rng(42)
        X_raw = generate_panel(50, 30, r=3, theta=3.0, scenario="baseline", rng=rng)
        X = preprocess_panel(X_raw, standardize=True)
        col_means = X.mean(axis=0)
        np.testing.assert_allclose(col_means, 0.0, atol=1e-12)

    def test_preprocessing_unit_variance(self) -> None:
        """Preprocessed data has unit column variance."""
        from src.data_generation import generate_panel, preprocess_panel
        rng = np.random.default_rng(42)
        X_raw = generate_panel(50, 30, r=3, theta=3.0, scenario="baseline", rng=rng)
        X = preprocess_panel(X_raw, standardize=True)
        col_stds = X.std(axis=0, ddof=1)
        np.testing.assert_allclose(col_stds, 1.0, atol=1e-10)

    def test_kmax_8_in_mc(self) -> None:
        """Monte Carlo uses kmax=8 by default."""
        panel_sizes = [(30, 20)]
        results = run_monte_carlo(
            "baseline_r1", panel_sizes, n_replications=3, kmax=8, base_seed=42
        )
        assert results[0].kmax == 8

    def test_sigma2_is_v_kmax(self) -> None:
        """sigma_hat^2 = V(kmax) is used in PC criteria."""
        from src.bai_ng_criteria import compute_all_criteria
        rng = np.random.default_rng(42)
        X = rng.standard_normal((50, 30))
        X -= X.mean(axis=0)
        X /= X.std(axis=0, ddof=1)
        kmax = 5
        result = compute_all_criteria(X, kmax=kmax)
        V = result["V"]
        sigma2 = V[kmax]
        T, N = X.shape
        # PC_p1(1) = V(1) + 1 * sigma2 * (N+T)/(NT) * ln(NT/(N+T))
        pen = (N + T) / (N * T) * np.log(N * T / (N + T))
        expected = V[1] + sigma2 * pen
        np.testing.assert_allclose(result["PC_p1"][1], expected, rtol=1e-10)
