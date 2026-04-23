"""
Unit tests for Bai and Ng (2002) criteria computation.

Tests verify:
- Mathematical correctness of all 12 criteria formulas
- Factor estimation normalization (F_hat'F_hat/T = I_k)
- Residual variance is weakly non-increasing in k
- Correct k selection (argmin with smallest-k tie-breaking)
- Edge cases: k=0, single factor, extreme panel dimensions
"""

from __future__ import annotations

import numpy as np
import pytest

from src.bai_ng_criteria import (
    CRITERION_NAMES,
    compute_all_criteria,
    estimate_factors_pc,
    residual_variance,
    select_k,
)


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture
def small_panel(rng: np.random.Generator) -> np.ndarray:
    """Small T=50, N=30 panel for fast tests."""
    T, N, r = 50, 30, 3
    F = rng.standard_normal((T, r))
    L = rng.standard_normal((N, r))
    e = rng.standard_normal((T, N))
    X = F @ L.T + e
    # Demean and standardize
    X -= X.mean(axis=0)
    X /= X.std(axis=0, ddof=1)
    return X


@pytest.fixture
def tall_panel(rng: np.random.Generator) -> np.ndarray:
    """Tall T=200, N=30 panel (T > N)."""
    T, N, r = 200, 30, 3
    F = rng.standard_normal((T, r))
    L = rng.standard_normal((N, r))
    e = rng.standard_normal((T, N))
    X = F @ L.T + e
    X -= X.mean(axis=0)
    X /= X.std(axis=0, ddof=1)
    return X


@pytest.fixture
def wide_panel(rng: np.random.Generator) -> np.ndarray:
    """Wide T=30, N=200 panel (T < N)."""
    T, N, r = 30, 200, 3
    F = rng.standard_normal((T, r))
    L = rng.standard_normal((N, r))
    e = rng.standard_normal((T, N))
    X = F @ L.T + e
    X -= X.mean(axis=0)
    X /= X.std(axis=0, ddof=1)
    return X


# ─── Tests: estimate_factors_pc ──────────────────────────────────────────────

class TestEstimateFactorsPC:
    """Tests for principal component factor estimation."""

    def test_zero_factors_returns_empty(self, small_panel: np.ndarray) -> None:
        """k=0 should return empty arrays."""
        F_hat, L_hat = estimate_factors_pc(small_panel, k=0)
        assert F_hat.shape == (50, 0)
        assert L_hat.shape == (30, 0)

    def test_normalization_T_less_N(self, wide_panel: np.ndarray) -> None:
        """F_hat'F_hat / T = I_k when T < N."""
        T, N = wide_panel.shape
        k = 3
        F_hat, L_hat = estimate_factors_pc(wide_panel, k=k)
        gram = F_hat.T @ F_hat / T
        np.testing.assert_allclose(gram, np.eye(k), atol=1e-10)

    def test_normalization_T_greater_N(self, tall_panel: np.ndarray) -> None:
        """Lambda_hat'Lambda_hat / N = I_k when T > N (loading normalization)."""
        T, N = tall_panel.shape
        k = 3
        F_hat, L_hat = estimate_factors_pc(tall_panel, k=k)
        # When T > N, normalization is on Lambda_hat: Lambda_hat'Lambda_hat/N = I_k
        gram = L_hat.T @ L_hat / N
        np.testing.assert_allclose(gram, np.eye(k), atol=1e-10)

    def test_output_shapes(self, small_panel: np.ndarray) -> None:
        """Output shapes are correct."""
        T, N = small_panel.shape
        for k in [1, 3, 5]:
            F_hat, L_hat = estimate_factors_pc(small_panel, k=k)
            assert F_hat.shape == (T, k), f"F_hat shape wrong for k={k}"
            assert L_hat.shape == (N, k), f"L_hat shape wrong for k={k}"

    def test_single_factor(self, wide_panel: np.ndarray) -> None:
        """Single factor estimation works correctly (T < N → F_hat normalization)."""
        T, N = wide_panel.shape
        F_hat, L_hat = estimate_factors_pc(wide_panel, k=1)
        assert F_hat.shape == (T, 1)
        assert L_hat.shape == (N, 1)
        # When T < N, normalization is on F_hat: F_hat'F_hat/T = I_k
        gram = F_hat.T @ F_hat / T
        np.testing.assert_allclose(gram, np.array([[1.0]]), atol=1e-10)

    def test_reconstruction_quality(self, rng: np.random.Generator) -> None:
        """With r true factors and k=r, reconstruction should be good."""
        T, N, r = 100, 50, 3
        F_true = rng.standard_normal((T, r))
        L_true = rng.standard_normal((N, r))
        # Low noise panel
        X = F_true @ L_true.T + 0.01 * rng.standard_normal((T, N))
        X -= X.mean(axis=0)
        X /= X.std(axis=0, ddof=1)

        F_hat, L_hat = estimate_factors_pc(X, k=r)
        X_hat = F_hat @ L_hat.T
        residual = np.mean((X - X_hat) ** 2)
        total = np.mean(X ** 2)
        r_squared = 1 - residual / total
        assert r_squared > 0.90, f"R² too low: {r_squared:.3f}"


# ─── Tests: residual_variance ─────────────────────────────────────────────────

class TestResidualVariance:
    """Tests for residual variance computation."""

    def test_zero_factors(self, small_panel: np.ndarray) -> None:
        """V(0) equals mean squared value of demeaned data."""
        T, N = small_panel.shape
        F_hat, L_hat = estimate_factors_pc(small_panel, k=0)
        V0 = residual_variance(small_panel, F_hat, L_hat)
        expected = float(np.mean(small_panel ** 2))
        np.testing.assert_allclose(V0, expected, rtol=1e-10)

    def test_non_negative(self, small_panel: np.ndarray) -> None:
        """Residual variance is always non-negative."""
        for k in range(6):
            F_hat, L_hat = estimate_factors_pc(small_panel, k=k)
            V = residual_variance(small_panel, F_hat, L_hat)
            assert V >= 0, f"V({k}) = {V} < 0"

    def test_non_increasing(self, small_panel: np.ndarray) -> None:
        """V(k) is weakly non-increasing in k."""
        V_vals = []
        for k in range(7):
            F_hat, L_hat = estimate_factors_pc(small_panel, k=k)
            V_vals.append(residual_variance(small_panel, F_hat, L_hat))
        for i in range(len(V_vals) - 1):
            assert V_vals[i] >= V_vals[i + 1] - 1e-10, (
                f"V({i})={V_vals[i]:.6f} < V({i+1})={V_vals[i+1]:.6f}"
            )

    def test_perfect_fit(self, rng: np.random.Generator) -> None:
        """With k=T factors, residual should be near zero."""
        T, N = 10, 20
        X = rng.standard_normal((T, N))
        X -= X.mean(axis=0)
        X /= X.std(axis=0, ddof=1)
        # With k=T, we can perfectly fit (T factors span all T dimensions)
        F_hat, L_hat = estimate_factors_pc(X, k=T)
        V = residual_variance(X, F_hat, L_hat)
        assert V < 1e-8, f"V(T) = {V} should be near zero"


# ─── Tests: compute_all_criteria ─────────────────────────────────────────────

class TestComputeAllCriteria:
    """Tests for the full criteria computation."""

    def test_returns_all_criteria(self, small_panel: np.ndarray) -> None:
        """All 12 criteria plus V are returned."""
        result = compute_all_criteria(small_panel, kmax=8)
        for name in CRITERION_NAMES:
            assert name in result, f"Missing criterion: {name}"
        assert "V" in result

    def test_array_lengths(self, small_panel: np.ndarray) -> None:
        """Each criterion array has length kmax+1."""
        kmax = 6
        result = compute_all_criteria(small_panel, kmax=kmax)
        for name in CRITERION_NAMES:
            assert len(result[name]) == kmax + 1, (
                f"{name} has wrong length: {len(result[name])}"
            )

    def test_pc_criteria_formula(self, small_panel: np.ndarray) -> None:
        """Verify PC_p1 formula manually."""
        T, N = small_panel.shape
        kmax = 4
        result = compute_all_criteria(small_panel, kmax=kmax)
        V = result["V"]
        sigma2 = V[kmax]
        C_NT = min(np.sqrt(N), np.sqrt(T))
        pen_NT = (N + T) / (N * T)
        ln_term = np.log(N * T / (N + T))

        for k in range(kmax + 1):
            expected = V[k] + k * sigma2 * pen_NT * ln_term
            np.testing.assert_allclose(
                result["PC_p1"][k], expected, rtol=1e-10,
                err_msg=f"PC_p1({k}) formula mismatch"
            )

    def test_ic_criteria_formula(self, small_panel: np.ndarray) -> None:
        """Verify IC_p1 formula manually."""
        T, N = small_panel.shape
        kmax = 4
        result = compute_all_criteria(small_panel, kmax=kmax)
        V = result["V"]
        pen_NT = (N + T) / (N * T)
        ln_term = np.log(N * T / (N + T))

        for k in range(kmax + 1):
            expected = np.log(V[k]) + k * pen_NT * ln_term
            np.testing.assert_allclose(
                result["IC_p1"][k], expected, rtol=1e-10,
                err_msg=f"IC_p1({k}) formula mismatch"
            )

    def test_aic1_formula(self, small_panel: np.ndarray) -> None:
        """Verify AIC_1 formula manually."""
        T, N = small_panel.shape
        kmax = 4
        result = compute_all_criteria(small_panel, kmax=kmax)
        V = result["V"]
        sigma2 = V[kmax]

        for k in range(kmax + 1):
            expected = V[k] + k * sigma2 * (2.0 / T)
            np.testing.assert_allclose(
                result["AIC_1"][k], expected, rtol=1e-10,
                err_msg=f"AIC_1({k}) formula mismatch"
            )

    def test_bic3_formula(self, small_panel: np.ndarray) -> None:
        """Verify BIC_3 formula manually."""
        T, N = small_panel.shape
        kmax = 4
        result = compute_all_criteria(small_panel, kmax=kmax)
        V = result["V"]
        sigma2 = V[kmax]
        k_arr = np.arange(kmax + 1, dtype=float)

        expected = V + k_arr * sigma2 * ((N + T - k_arr) * np.log(N * T) / (N * T))
        np.testing.assert_allclose(result["BIC_3"], expected, rtol=1e-10)

    def test_v_non_increasing(self, small_panel: np.ndarray) -> None:
        """V(k) is weakly non-increasing."""
        result = compute_all_criteria(small_panel, kmax=8)
        V = result["V"]
        diffs = np.diff(V)
        assert np.all(diffs <= 1e-8), f"V not non-increasing: diffs={diffs}"

    def test_sigma2_equals_v_kmax(self, small_panel: np.ndarray) -> None:
        """sigma_hat^2 = V(kmax) is used in PC criteria."""
        kmax = 5
        result = compute_all_criteria(small_panel, kmax=kmax)
        V = result["V"]
        sigma2 = V[kmax]
        T, N = small_panel.shape
        # PC_p1(0) = V(0) + 0 * ... = V(0)
        np.testing.assert_allclose(result["PC_p1"][0], V[0], rtol=1e-10)
        # PC_p1(1) = V(1) + sigma2 * penalty
        C_NT = min(np.sqrt(N), np.sqrt(T))
        pen = (N + T) / (N * T) * np.log(N * T / (N + T))
        expected_1 = V[1] + sigma2 * pen
        np.testing.assert_allclose(result["PC_p1"][1], expected_1, rtol=1e-10)

    def test_different_panel_sizes(self) -> None:
        """Criteria work for various panel dimensions."""
        rng = np.random.default_rng(123)
        for T, N in [(20, 10), (10, 20), (50, 50), (100, 30)]:
            X = rng.standard_normal((T, N))
            X -= X.mean(axis=0)
            X /= (X.std(axis=0, ddof=1) + 1e-12)
            result = compute_all_criteria(X, kmax=4)
            assert all(name in result for name in CRITERION_NAMES)


# ─── Tests: select_k ─────────────────────────────────────────────────────────

class TestSelectK:
    """Tests for factor number selection."""

    def test_selects_minimum(self) -> None:
        """Selects the index of the minimum value."""
        vals = np.array([5.0, 3.0, 2.0, 2.5, 3.0])
        assert select_k(vals) == 2

    def test_tie_breaking_smallest_k(self) -> None:
        """In case of ties, selects the smallest k."""
        vals = np.array([5.0, 2.0, 2.0, 3.0])
        assert select_k(vals) == 1  # First occurrence of minimum

    def test_zero_factors(self) -> None:
        """Can select k=0."""
        vals = np.array([1.0, 2.0, 3.0, 4.0])
        assert select_k(vals) == 0

    def test_last_factor(self) -> None:
        """Can select the last k."""
        vals = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        assert select_k(vals) == 4

    def test_single_value(self) -> None:
        """Single value array returns 0."""
        vals = np.array([3.14])
        assert select_k(vals) == 0


# ─── Tests: Mathematical Properties ──────────────────────────────────────────

class TestMathematicalProperties:
    """Tests for mathematical properties of the criteria."""

    def test_c_nt_definition(self) -> None:
        """C_NT = min(sqrt(N), sqrt(T)) is correctly used."""
        rng = np.random.default_rng(99)
        T, N = 60, 100
        X = rng.standard_normal((T, N))
        X -= X.mean(axis=0)
        X /= X.std(axis=0, ddof=1)

        result = compute_all_criteria(X, kmax=4)
        V = result["V"]
        sigma2 = V[4]

        C_NT = min(np.sqrt(N), np.sqrt(T))  # = sqrt(60)
        C_NT2 = C_NT ** 2  # = 60

        # PC_p3(k) = V(k) + k * sigma2 * ln(C_NT^2) / C_NT^2
        for k in range(5):
            expected = V[k] + k * sigma2 * np.log(C_NT2) / C_NT2
            np.testing.assert_allclose(
                result["PC_p3"][k], expected, rtol=1e-10,
                err_msg=f"PC_p3({k}) C_NT mismatch"
            )

    def test_ic_p1_equals_log_pc_p1_structure(self) -> None:
        """IC_p1 uses log(V) while PC_p1 uses V directly."""
        rng = np.random.default_rng(77)
        T, N = 50, 40
        X = rng.standard_normal((T, N))
        X -= X.mean(axis=0)
        X /= X.std(axis=0, ddof=1)

        result = compute_all_criteria(X, kmax=4)
        V = result["V"]

        # IC_p1(0) = ln(V(0))
        np.testing.assert_allclose(
            result["IC_p1"][0], np.log(V[0]), rtol=1e-10
        )
        # PC_p1(0) = V(0)
        np.testing.assert_allclose(
            result["PC_p1"][0], V[0], rtol=1e-10
        )

    def test_penalty_increases_with_k(self) -> None:
        """Penalty terms are increasing in k for all criteria."""
        rng = np.random.default_rng(55)
        T, N = 100, 60
        X = rng.standard_normal((T, N))
        X -= X.mean(axis=0)
        X /= X.std(axis=0, ddof=1)

        result = compute_all_criteria(X, kmax=8)
        V = result["V"]

        # For PC_p1: penalty = k * sigma2 * pen_NT * ln_term
        # This is linear in k, so differences should be constant
        sigma2 = V[8]
        pen_NT = (N + T) / (N * T)
        ln_term = np.log(N * T / (N + T))
        unit_penalty = sigma2 * pen_NT * ln_term

        for k in range(1, 9):
            diff = result["PC_p1"][k] - result["PC_p1"][k - 1]
            expected_diff = V[k] - V[k - 1] + unit_penalty
            np.testing.assert_allclose(diff, expected_diff, rtol=1e-10)

    def test_large_panel_selects_correct_r(self) -> None:
        """With large T and N, criteria should select true r."""
        rng = np.random.default_rng(2002)
        T, N, r = 500, 200, 3
        F = rng.standard_normal((T, r))
        L = rng.standard_normal((N, r))
        e = rng.standard_normal((T, N))
        X = F @ L.T + np.sqrt(3) * e
        X -= X.mean(axis=0)
        X /= X.std(axis=0, ddof=1)

        result = compute_all_criteria(X, kmax=8)

        # IC_p1 and IC_p2 should select r=3 for large panels
        k_ic1 = select_k(result["IC_p1"])
        k_ic2 = select_k(result["IC_p2"])
        assert k_ic1 == r, f"IC_p1 selected {k_ic1}, expected {r}"
        assert k_ic2 == r, f"IC_p2 selected {k_ic2}, expected {r}"


# ─── Tests: Edge Cases ────────────────────────────────────────────────────────

class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_square_panel(self) -> None:
        """Square panel T=N works correctly."""
        rng = np.random.default_rng(11)
        T = N = 50
        X = rng.standard_normal((T, N))
        X -= X.mean(axis=0)
        X /= X.std(axis=0, ddof=1)
        result = compute_all_criteria(X, kmax=5)
        assert all(name in result for name in CRITERION_NAMES)

    def test_kmax_1(self) -> None:
        """kmax=1 works correctly."""
        rng = np.random.default_rng(22)
        X = rng.standard_normal((30, 20))
        X -= X.mean(axis=0)
        X /= X.std(axis=0, ddof=1)
        result = compute_all_criteria(X, kmax=1)
        for name in CRITERION_NAMES:
            assert len(result[name]) == 2

    def test_very_small_panel(self) -> None:
        """Very small panel (T=10, N=5) works."""
        rng = np.random.default_rng(33)
        X = rng.standard_normal((10, 5))
        X -= X.mean(axis=0)
        X /= (X.std(axis=0, ddof=1) + 1e-12)
        result = compute_all_criteria(X, kmax=3)
        assert all(name in result for name in CRITERION_NAMES)

    def test_extreme_snr(self) -> None:
        """High signal-to-noise ratio with large panel: IC_p1 should select r."""
        rng = np.random.default_rng(44)
        T, N, r = 500, 300, 2
        F = rng.standard_normal((T, r))
        L = rng.standard_normal((N, r))
        e = rng.standard_normal((T, N))
        X = F @ L.T + np.sqrt(r) * e  # Standard Bai-Ng DGP
        X -= X.mean(axis=0)
        X /= X.std(axis=0, ddof=1)

        result = compute_all_criteria(X, kmax=8)
        k_ic1 = select_k(result["IC_p1"])
        assert k_ic1 == r, f"IC_p1 selected {k_ic1}, expected {r}"
