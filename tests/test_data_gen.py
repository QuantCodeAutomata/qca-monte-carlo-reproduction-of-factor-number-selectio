"""
Tests for data generation module.

Verifies DGP correctness, preprocessing, and scenario-specific properties.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data_generation import (
    PANEL_SIZES,
    SCENARIO_PARAMS,
    generate_baseline_errors,
    generate_heteroskedastic_errors,
    generate_panel,
    generate_serial_errors,
    preprocess_panel,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(2002)


# ─── Tests: generate_baseline_errors ─────────────────────────────────────────

class TestBaselineErrors:
    """Tests for baseline homoskedastic error generation."""

    def test_shape(self, rng: np.random.Generator) -> None:
        """Output shape is T × N."""
        e = generate_baseline_errors(50, 30, rng)
        assert e.shape == (50, 30)

    def test_approximately_standard_normal(self, rng: np.random.Generator) -> None:
        """Errors are approximately N(0,1)."""
        e = generate_baseline_errors(1000, 100, rng)
        assert abs(e.mean()) < 0.05
        assert abs(e.std() - 1.0) < 0.05

    def test_reproducibility(self) -> None:
        """Same seed produces same errors."""
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        e1 = generate_baseline_errors(20, 10, rng1)
        e2 = generate_baseline_errors(20, 10, rng2)
        np.testing.assert_array_equal(e1, e2)


# ─── Tests: generate_heteroskedastic_errors ───────────────────────────────────

class TestHeteroskedasticErrors:
    """Tests for heteroskedastic error generation."""

    def test_shape(self, rng: np.random.Generator) -> None:
        """Output shape is T × N."""
        e = generate_heteroskedastic_errors(50, 30, rng)
        assert e.shape == (50, 30)

    def test_even_rows_higher_variance(self, rng: np.random.Generator) -> None:
        """Even time periods (0-based: 1,3,5,...) have higher variance."""
        T, N = 1000, 100
        e = generate_heteroskedastic_errors(T, N, rng)
        # Odd rows (0-based: 0,2,4,...) = paper's odd t → variance ~1
        odd_var = np.var(e[0::2, :])
        # Even rows (0-based: 1,3,5,...) = paper's even t → variance ~2
        even_var = np.var(e[1::2, :])
        assert even_var > odd_var * 1.5, (
            f"Even variance {even_var:.3f} should be > odd variance {odd_var:.3f}"
        )

    def test_odd_rows_unit_variance(self, rng: np.random.Generator) -> None:
        """Odd time periods (paper's odd t) have variance ~1."""
        T, N = 2000, 200
        e = generate_heteroskedastic_errors(T, N, rng)
        odd_var = np.var(e[0::2, :])  # 0-based even = paper's odd
        assert abs(odd_var - 1.0) < 0.1, f"Odd variance {odd_var:.3f} ≠ 1"

    def test_even_rows_variance_two(self, rng: np.random.Generator) -> None:
        """Even time periods (paper's even t) have variance ~2."""
        T, N = 2000, 200
        e = generate_heteroskedastic_errors(T, N, rng)
        even_var = np.var(e[1::2, :])  # 0-based odd = paper's even
        assert abs(even_var - 2.0) < 0.2, f"Even variance {even_var:.3f} ≠ 2"


# ─── Tests: generate_serial_errors ───────────────────────────────────────────

class TestSerialErrors:
    """Tests for serial and cross-sectional dependence errors."""

    def test_shape(self, rng: np.random.Generator) -> None:
        """Output shape is T × N."""
        e = generate_serial_errors(50, 30, rng, rho=0.5)
        assert e.shape == (50, 30)

    def test_no_dependence_is_white_noise(self, rng: np.random.Generator) -> None:
        """With rho=0, beta=0, J=0, errors are white noise."""
        T, N = 500, 100
        e = generate_serial_errors(T, N, rng, rho=0.0, beta=0.0, J=0)
        assert abs(e.mean()) < 0.1
        assert abs(e.std() - 1.0) < 0.1

    def test_serial_correlation_present(self, rng: np.random.Generator) -> None:
        """With rho=0.5, lag-1 autocorrelation should be ~0.5."""
        T, N = 2000, 50
        e = generate_serial_errors(T, N, rng, rho=0.5, beta=0.0, J=0)
        # Compute average lag-1 autocorrelation across series
        autocorrs = []
        for i in range(min(N, 20)):
            series = e[:, i]
            corr = np.corrcoef(series[:-1], series[1:])[0, 1]
            autocorrs.append(corr)
        avg_autocorr = np.mean(autocorrs)
        assert abs(avg_autocorr - 0.5) < 0.15, (
            f"Expected autocorr ~0.5, got {avg_autocorr:.3f}"
        )

    def test_cross_sectional_dependence(self, rng: np.random.Generator) -> None:
        """With beta=0.2, J=5, adjacent series should be correlated."""
        T, N = 500, 100
        e = generate_serial_errors(T, N, rng, rho=0.0, beta=0.20, J=5)
        # Adjacent series should have positive correlation
        cross_corrs = []
        for i in range(10, 90):
            corr = np.corrcoef(e[:, i], e[:, i + 1])[0, 1]
            cross_corrs.append(corr)
        avg_cross = np.mean(cross_corrs)
        assert avg_cross > 0.05, (
            f"Expected positive cross-sectional correlation, got {avg_cross:.3f}"
        )

    def test_boundary_truncation(self, rng: np.random.Generator) -> None:
        """Cross-sectional sum is truncated at boundaries (no index errors)."""
        # Should not raise any errors
        e = generate_serial_errors(20, 10, rng, rho=0.0, beta=0.20, J=5)
        assert e.shape == (20, 10)
        assert not np.any(np.isnan(e))
        assert not np.any(np.isinf(e))


# ─── Tests: generate_panel ────────────────────────────────────────────────────

class TestGeneratePanel:
    """Tests for full panel generation."""

    def test_shape(self, rng: np.random.Generator) -> None:
        """Output shape is T × N."""
        X = generate_panel(50, 30, r=3, theta=3.0, scenario="baseline", rng=rng)
        assert X.shape == (50, 30)

    def test_all_scenarios_run(self, rng: np.random.Generator) -> None:
        """All scenarios generate panels without errors."""
        scenarios = [
            "baseline", "heteroskedastic", "large_variance",
            "serial", "cross_sectional", "combined",
        ]
        for scenario in scenarios:
            X = generate_panel(30, 20, r=3, theta=3.0, scenario=scenario, rng=rng)
            assert X.shape == (30, 20), f"Wrong shape for {scenario}"
            assert not np.any(np.isnan(X)), f"NaN in {scenario}"

    def test_invalid_scenario_raises(self, rng: np.random.Generator) -> None:
        """Invalid scenario name raises ValueError."""
        with pytest.raises(ValueError, match="Unknown scenario"):
            generate_panel(20, 10, r=2, theta=2.0, scenario="invalid", rng=rng)

    def test_theta_scaling(self, rng: np.random.Generator) -> None:
        """Higher theta increases idiosyncratic variance."""
        rng1 = np.random.default_rng(100)
        rng2 = np.random.default_rng(100)
        X_low = generate_panel(200, 100, r=1, theta=1.0, scenario="baseline", rng=rng1)
        X_high = generate_panel(200, 100, r=1, theta=10.0, scenario="baseline", rng=rng2)
        # Higher theta → higher total variance
        assert np.var(X_high) > np.var(X_low)

    def test_factor_structure(self, rng: np.random.Generator) -> None:
        """Panel has factor structure: first r eigenvalues dominate."""
        T, N, r = 200, 100, 3
        X = generate_panel(T, N, r=r, theta=0.1, scenario="baseline", rng=rng)
        # With very low noise, first r eigenvalues should dominate
        M = X @ X.T
        eigenvalues = np.sort(np.linalg.eigvalsh(M))[::-1]
        # Ratio of r-th to (r+1)-th eigenvalue should be large
        ratio = eigenvalues[r - 1] / eigenvalues[r]
        assert ratio > 5, f"Eigenvalue ratio {ratio:.2f} too small"


# ─── Tests: preprocess_panel ──────────────────────────────────────────────────

class TestPreprocessPanel:
    """Tests for panel preprocessing."""

    def test_demeaning(self, rng: np.random.Generator) -> None:
        """Each column has zero mean after preprocessing."""
        X = rng.standard_normal((50, 30)) + 5.0  # Add non-zero mean
        X_proc = preprocess_panel(X, standardize=False)
        col_means = X_proc.mean(axis=0)
        np.testing.assert_allclose(col_means, 0.0, atol=1e-12)

    def test_unit_variance(self, rng: np.random.Generator) -> None:
        """Each column has unit variance after standardization."""
        X = rng.standard_normal((50, 30)) * 5.0
        X_proc = preprocess_panel(X, standardize=True)
        col_stds = X_proc.std(axis=0, ddof=1)
        np.testing.assert_allclose(col_stds, 1.0, atol=1e-10)

    def test_no_standardize(self, rng: np.random.Generator) -> None:
        """Without standardization, only demeaning is applied."""
        X = rng.standard_normal((50, 30)) * 3.0
        X_proc = preprocess_panel(X, standardize=False)
        col_means = X_proc.mean(axis=0)
        np.testing.assert_allclose(col_means, 0.0, atol=1e-12)
        # Variance should NOT be 1 (it's ~9 for std=3)
        col_vars = X_proc.var(axis=0)
        assert np.mean(col_vars) > 2.0

    def test_shape_preserved(self, rng: np.random.Generator) -> None:
        """Shape is preserved after preprocessing."""
        X = rng.standard_normal((100, 50))
        X_proc = preprocess_panel(X, standardize=True)
        assert X_proc.shape == X.shape

    def test_constant_series_handled(self) -> None:
        """Constant series (zero variance) doesn't cause division by zero."""
        X = np.ones((20, 5))
        X[:, 2] = 0.0  # Constant series
        X_proc = preprocess_panel(X, standardize=True)
        assert not np.any(np.isnan(X_proc))
        assert not np.any(np.isinf(X_proc))


# ─── Tests: Scenario Parameters ───────────────────────────────────────────────

class TestScenarioParams:
    """Tests for scenario parameter definitions."""

    def test_all_scenarios_defined(self) -> None:
        """All 8 scenarios are defined in SCENARIO_PARAMS."""
        expected = [
            "baseline_r1", "baseline_r3", "baseline_r5",
            "heteroskedastic", "large_variance",
            "serial", "cross_sectional", "combined",
        ]
        for key in expected:
            assert key in SCENARIO_PARAMS, f"Missing scenario: {key}"

    def test_baseline_r1_params(self) -> None:
        """Baseline r=1 has correct parameters."""
        p = SCENARIO_PARAMS["baseline_r1"]
        assert p["r"] == 1
        assert p["theta"] == 1

    def test_baseline_r5_params(self) -> None:
        """Baseline r=5 has correct parameters."""
        p = SCENARIO_PARAMS["baseline_r5"]
        assert p["r"] == 5
        assert p["theta"] == 5

    def test_large_variance_theta(self) -> None:
        """Large variance scenario has theta=10."""
        p = SCENARIO_PARAMS["large_variance"]
        assert p["theta"] == 10
        assert p["r"] == 5

    def test_panel_sizes_list(self) -> None:
        """Panel sizes list is non-empty and contains valid tuples."""
        assert len(PANEL_SIZES) > 0
        for T, N in PANEL_SIZES:
            assert T > 0 and N > 0
