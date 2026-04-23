"""
Data-generating processes (DGPs) for Bai and Ng (2002) Monte Carlo experiments.

Implements all six simulation scenarios:
  1. Baseline homoskedastic Gaussian
  2. Heteroskedastic (time-varying variance)
  3. Larger idiosyncratic variance (theta = 2r)
  4. Serial dependence (AR(1) errors)
  5. Cross-sectional dependence (spatial-type errors)
  6. Combined serial + cross-sectional dependence

Custom implementation — Context7 found no library equivalent for Bai-Ng DGPs.
"""

from __future__ import annotations

import numpy as np


def generate_baseline_errors(
    T: int,
    N: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate baseline homoskedastic Gaussian idiosyncratic errors.

    e_it ~ N(0, 1) independently.

    Parameters
    ----------
    T : int
        Number of time periods.
    N : int
        Number of cross-sectional units.
    rng : np.random.Generator
        Random number generator for reproducibility.

    Returns
    -------
    np.ndarray
        T × N error matrix.
    """
    return rng.standard_normal((T, N))


def generate_heteroskedastic_errors(
    T: int,
    N: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate time-varying heteroskedastic errors.

    For odd t: e_it = e_it^1
    For even t: e_it = e_it^1 + e_it^2
    where e_it^1, e_it^2 ~ N(0,1) independently.

    Parameters
    ----------
    T : int
        Number of time periods.
    N : int
        Number of cross-sectional units.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray
        T × N error matrix.
    """
    e1 = rng.standard_normal((T, N))
    e2 = rng.standard_normal((T, N))
    errors = e1.copy()
    # Even time indices (0-based: 1, 3, 5, ... correspond to t=2,4,6,...)
    # Paper uses 1-based indexing: odd t → e1, even t → e1 + e2
    # In 0-based: t=0 is t=1 (odd), t=1 is t=2 (even), etc.
    even_mask = np.zeros(T, dtype=bool)
    even_mask[1::2] = True  # 0-based indices 1,3,5,... = paper's even t
    errors[even_mask, :] = e1[even_mask, :] + e2[even_mask, :]
    return errors


def generate_serial_errors(
    T: int,
    N: int,
    rng: np.random.Generator,
    rho: float = 0.5,
    beta: float = 0.0,
    J: int = 0,
) -> np.ndarray:
    """
    Generate errors with serial and/or cross-sectional dependence.

    General formula:
        e_it = rho * e_i,t-1 + v_it + sum_{j=-J, j!=0}^{J} beta * v_{i-j, t}

    For serial-only (beta=0, J=0): e_it = rho * e_i,t-1 + v_it (AR(1))
    For cross-sectional-only (rho=0): e_it = v_it + sum_{j} beta * v_{i-j,t}
    For combined: both components active.

    Initialization: stationary initialization for AR(1) component.
    For invalid cross-sectional indices, the sum is truncated to valid indices.

    Parameters
    ----------
    T : int
        Number of time periods.
    N : int
        Number of cross-sectional units.
    rng : np.random.Generator
        Random number generator.
    rho : float
        AR(1) coefficient (serial dependence).
    beta : float
        Spatial coefficient (cross-sectional dependence).
    J : int
        Number of neighbors on each side for cross-sectional dependence.

    Returns
    -------
    np.ndarray
        T × N error matrix.
    """
    # Generate innovations v_it ~ N(0,1)
    v = rng.standard_normal((T, N))

    # Compute cross-sectionally contaminated innovations w_it
    # w_it = v_it + sum_{j=-J, j!=0}^{J} beta * v_{i-j, t}
    if J > 0 and beta != 0.0:
        w = v.copy()
        for j in range(1, J + 1):
            # Positive neighbor: i+j (shift left in column index)
            w[:, :N - j] += beta * v[:, j:]
            # Negative neighbor: i-j (shift right in column index)
            w[:, j:] += beta * v[:, :N - j]
    else:
        w = v.copy()

    # Build AR(1) errors
    errors = np.zeros((T, N))
    if rho != 0.0:
        # Stationary initialization: e_i0 ~ N(0, 1/(1-rho^2))
        init_std = 1.0 / np.sqrt(1.0 - rho ** 2)
        errors[0, :] = rng.standard_normal(N) * init_std
        for t in range(1, T):
            errors[t, :] = rho * errors[t - 1, :] + w[t, :]
        # Replace t=0 with proper first observation
        errors[0, :] = w[0, :]  # Use w[0] as the first shock (after init)
        # Re-run with proper initialization
        e0 = rng.standard_normal(N) * init_std
        errors[0, :] = rho * e0 + w[0, :]
        for t in range(1, T):
            errors[t, :] = rho * errors[t - 1, :] + w[t, :]
    else:
        errors = w.copy()

    return errors


def generate_panel(
    T: int,
    N: int,
    r: int,
    theta: float,
    scenario: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate a T × N panel X according to the factor model:
        X_it = sum_{j=1}^r lambda_ij * F_tj + sqrt(theta) * e_it

    Parameters
    ----------
    T : int
        Number of time periods.
    N : int
        Number of cross-sectional units.
    r : int
        True number of factors.
    theta : float
        Idiosyncratic variance scaling parameter.
    scenario : str
        One of: 'baseline', 'heteroskedastic', 'large_variance',
                'serial', 'cross_sectional', 'combined'.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray
        T × N raw panel data matrix.
    """
    # Generate factors F^0: T × r, iid N(0,1)
    F0 = rng.standard_normal((T, r))

    # Generate loadings Lambda^0: N × r, iid N(0,1)
    Lambda0 = rng.standard_normal((N, r))

    # Generate idiosyncratic errors
    if scenario == "baseline":
        e = generate_baseline_errors(T, N, rng)
    elif scenario == "heteroskedastic":
        e = generate_heteroskedastic_errors(T, N, rng)
    elif scenario == "large_variance":
        # Same as baseline but theta = 2r (handled via theta parameter)
        e = generate_baseline_errors(T, N, rng)
    elif scenario == "serial":
        e = generate_serial_errors(T, N, rng, rho=0.5, beta=0.0, J=0)
    elif scenario == "cross_sectional":
        J = max(int(N / 20), 10)
        e = generate_serial_errors(T, N, rng, rho=0.0, beta=0.20, J=J)
    elif scenario == "combined":
        J = max(int(N / 20), 10)
        e = generate_serial_errors(T, N, rng, rho=0.5, beta=0.20, J=J)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    # Construct panel: X = F0 @ Lambda0' + sqrt(theta) * e
    X = F0 @ Lambda0.T + np.sqrt(theta) * e  # T × N
    return X


def preprocess_panel(X: np.ndarray, standardize: bool = True) -> np.ndarray:
    """
    Preprocess panel data: demean each series over time and optionally
    standardize to unit variance.

    Parameters
    ----------
    X : np.ndarray
        T × N raw panel data matrix.
    standardize : bool
        If True, standardize each series to unit variance (divisor T-1).
        Set to False for empirical application (demean only).

    Returns
    -------
    np.ndarray
        T × N preprocessed panel data matrix.
    """
    T, N = X.shape
    # Demean each column (series) over time
    X_demeaned = X - X.mean(axis=0, keepdims=True)

    if standardize:
        # Standardize to unit variance using divisor T-1 (sample std)
        std = X_demeaned.std(axis=0, ddof=1, keepdims=True)
        # Avoid division by zero for constant series
        std = np.where(std < 1e-12, 1.0, std)
        X_processed = X_demeaned / std
    else:
        X_processed = X_demeaned

    return X_processed


# Scenario metadata for documentation
SCENARIO_PARAMS: dict[str, dict] = {
    "baseline_r1": {"r": 1, "theta": 1, "scenario": "baseline"},
    "baseline_r3": {"r": 3, "theta": 3, "scenario": "baseline"},
    "baseline_r5": {"r": 5, "theta": 5, "scenario": "baseline"},
    "heteroskedastic": {"r": 5, "theta": 5, "scenario": "heteroskedastic"},
    "large_variance": {"r": 5, "theta": 10, "scenario": "large_variance"},
    "serial": {"r": 5, "theta": 5, "scenario": "serial", "rho": 0.5, "beta": 0.0},
    "cross_sectional": {"r": 5, "theta": 5, "scenario": "cross_sectional", "rho": 0.0, "beta": 0.20},
    "combined": {"r": 5, "theta": 5, "scenario": "combined", "rho": 0.5, "beta": 0.20},
}

# Panel size configurations from the paper
PANEL_SIZES: list[tuple[int, int]] = [
    (100, 40), (100, 60), (200, 60), (500, 60), (1000, 60), (2000, 60),
    (100, 100), (200, 100), (500, 100), (1000, 100), (2000, 100),
    (40, 100), (60, 100), (60, 200), (60, 500), (60, 1000), (60, 2000),
    (4000, 60), (4000, 100), (8000, 60), (8000, 100),
    (60, 4000), (100, 4000), (60, 8000), (100, 8000),
    (10, 50), (10, 100), (20, 100), (100, 10), (100, 20),
]

# Subset of panel sizes used in the main tables (Tables I–VIII)
# These are the configurations that appear in the paper's tables
MAIN_TABLE_SIZES: list[tuple[int, int]] = [
    (100, 40), (100, 60), (200, 60), (500, 60), (1000, 60),
    (40, 100), (60, 100), (60, 200), (60, 500), (60, 1000),
    (100, 100), (200, 100), (500, 100), (1000, 100),
]
