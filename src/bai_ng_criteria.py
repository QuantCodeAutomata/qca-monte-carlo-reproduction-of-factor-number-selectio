"""
Bai and Ng (2002) factor-number selection criteria.

Implements PC_p1, PC_p2, PC_p3, IC_p1, IC_p2, IC_p3 (proposed criteria)
and AIC_1, BIC_1, AIC_2, BIC_2, AIC_3, BIC_3 (benchmark criteria).

Custom implementation — Context7 found no library equivalent for Bai-Ng (2002) criteria.
Reference: Bai, J. and Ng, S. (2002). "Determining the Number of Factors in
Approximate Factor Models." Econometrica, 70(1), 191–221.
"""

from __future__ import annotations

import numpy as np


def estimate_factors_pc(
    X: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate k latent factors by principal components.

    Uses the smaller eigenproblem for efficiency:
    - If T < N: compute top-k eigenvectors of XX' (T×T), set F_hat = sqrt(T) * eigvecs
    - If T >= N: compute top-k eigenvectors of X'X (N×N), set Lambda_hat = sqrt(N) * eigvecs,
      then recover F_hat = X @ Lambda_hat / N

    Parameters
    ----------
    X : np.ndarray
        T × N data matrix (already demeaned/standardized).
    k : int
        Number of factors to estimate. If k == 0, returns empty arrays.

    Returns
    -------
    F_hat : np.ndarray
        T × k estimated factor matrix, normalized so F_hat'F_hat / T = I_k.
    Lambda_hat : np.ndarray
        N × k estimated loading matrix.
    """
    T, N = X.shape

    if k == 0:
        return np.empty((T, 0)), np.empty((N, 0))

    if T <= N:
        # Smaller eigenproblem: T × T matrix XX'
        M = X @ X.T  # T × T
        eigenvalues, eigenvectors = np.linalg.eigh(M)
        # eigh returns ascending order; reverse to descending
        idx = np.argsort(eigenvalues)[::-1]
        eigenvectors = eigenvectors[:, idx[:k]]  # T × k
        # Normalize: F_hat'F_hat / T = I_k
        F_hat = np.sqrt(T) * eigenvectors  # T × k
        # Recover loadings: Lambda_hat = X' F_hat / T
        Lambda_hat = X.T @ F_hat / T  # N × k
    else:
        # Smaller eigenproblem: N × N matrix X'X
        M = X.T @ X  # N × N
        eigenvalues, eigenvectors = np.linalg.eigh(M)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvectors = eigenvectors[:, idx[:k]]  # N × k
        # Normalize: Lambda_hat'Lambda_hat / N = I_k
        Lambda_hat = np.sqrt(N) * eigenvectors  # N × k
        # Recover factors: F_hat = X @ Lambda_hat / N
        F_hat = X @ Lambda_hat / N  # T × k

    return F_hat, Lambda_hat


def residual_variance(
    X: np.ndarray,
    F_hat: np.ndarray,
    Lambda_hat: np.ndarray,
) -> float:
    """
    Compute residual variance V(k) = (1/(NT)) * ||X - F_hat @ Lambda_hat'||_F^2.

    Parameters
    ----------
    X : np.ndarray
        T × N data matrix.
    F_hat : np.ndarray
        T × k factor matrix.
    Lambda_hat : np.ndarray
        N × k loading matrix.

    Returns
    -------
    float
        Residual variance V(k).
    """
    T, N = X.shape
    if F_hat.shape[1] == 0:
        # Zero-factor model: residual is X itself
        return float(np.mean(X ** 2))
    residuals = X - F_hat @ Lambda_hat.T
    return float(np.mean(residuals ** 2))


def compute_all_criteria(
    X: np.ndarray,
    kmax: int = 8,
) -> dict[str, np.ndarray]:
    """
    Compute all Bai-Ng (2002) criteria for k = 0, ..., kmax.

    Parameters
    ----------
    X : np.ndarray
        T × N data matrix (already preprocessed: demeaned + standardized).
    kmax : int
        Maximum number of factors to consider.

    Returns
    -------
    dict mapping criterion name → array of length (kmax+1) with criterion values.
    Keys: 'PC_p1', 'PC_p2', 'PC_p3', 'IC_p1', 'IC_p2', 'IC_p3',
          'AIC_1', 'BIC_1', 'AIC_2', 'BIC_2', 'AIC_3', 'BIC_3'
    """
    T, N = X.shape
    assert T >= 1 and N >= 1, "Data matrix must be non-empty."
    assert kmax >= 1, "kmax must be at least 1."

    # C_NT = min(sqrt(N), sqrt(T))
    C_NT = min(np.sqrt(N), np.sqrt(T))
    C_NT2 = C_NT ** 2  # = min(N, T)

    # Precompute V(k) for k = 0, ..., kmax
    V = np.zeros(kmax + 1)
    for k in range(kmax + 1):
        F_hat, Lambda_hat = estimate_factors_pc(X, k)
        V[k] = residual_variance(X, F_hat, Lambda_hat)

    # Validate V is weakly non-increasing
    # (numerical noise may cause tiny violations; we do not enforce strictly)
    assert np.all(np.diff(V) <= 1e-10 + 1e-6 * np.abs(V[:-1])), (
        "V(k) should be weakly non-increasing in k."
    )

    # sigma_hat^2 = V(kmax) — practical estimator for PC criteria
    sigma2 = V[kmax]

    k_arr = np.arange(kmax + 1, dtype=float)

    # Penalty terms
    pen_NT = (N + T) / (N * T)  # (N+T)/(NT)
    ln_NT_over_NpT = np.log(N * T / (N + T))  # ln(NT/(N+T))
    ln_C2 = np.log(C_NT2)  # ln(C_NT^2)

    # --- Proposed criteria (Bai & Ng 2002, equations 9–14) ---
    # PC_p1(k) = V(k) + k * sigma^2 * (N+T)/(NT) * ln(NT/(N+T))
    PC_p1 = V + k_arr * sigma2 * pen_NT * ln_NT_over_NpT

    # PC_p2(k) = V(k) + k * sigma^2 * (N+T)/(NT) * ln(C_NT^2)
    PC_p2 = V + k_arr * sigma2 * pen_NT * ln_C2

    # PC_p3(k) = V(k) + k * sigma^2 * ln(C_NT^2) / C_NT^2
    PC_p3 = V + k_arr * sigma2 * ln_C2 / C_NT2

    # IC_p1(k) = ln(V(k)) + k * (N+T)/(NT) * ln(NT/(N+T))
    IC_p1 = np.log(V) + k_arr * pen_NT * ln_NT_over_NpT

    # IC_p2(k) = ln(V(k)) + k * (N+T)/(NT) * ln(C_NT^2)
    IC_p2 = np.log(V) + k_arr * pen_NT * ln_C2

    # IC_p3(k) = ln(V(k)) + k * ln(C_NT^2) / C_NT^2
    IC_p3 = np.log(V) + k_arr * ln_C2 / C_NT2

    # --- Benchmark AIC/BIC-style criteria ---
    # AIC_1(k) = V(k) + k * sigma^2 * 2/T
    AIC_1 = V + k_arr * sigma2 * (2.0 / T)

    # BIC_1(k) = V(k) + k * sigma^2 * ln(T)/T
    BIC_1 = V + k_arr * sigma2 * (np.log(T) / T)

    # AIC_2(k) = V(k) + k * sigma^2 * 2/N
    AIC_2 = V + k_arr * sigma2 * (2.0 / N)

    # BIC_2(k) = V(k) + k * sigma^2 * ln(N)/N
    BIC_2 = V + k_arr * sigma2 * (np.log(N) / N)

    # AIC_3(k) = V(k) + k * sigma^2 * 2*(N+T-k)/(NT)
    AIC_3 = V + k_arr * sigma2 * (2.0 * (N + T - k_arr) / (N * T))

    # BIC_3(k) = V(k) + k * sigma^2 * (N+T-k)*ln(NT)/(NT)
    BIC_3 = V + k_arr * sigma2 * ((N + T - k_arr) * np.log(N * T) / (N * T))

    return {
        "V": V,
        "PC_p1": PC_p1,
        "PC_p2": PC_p2,
        "PC_p3": PC_p3,
        "IC_p1": IC_p1,
        "IC_p2": IC_p2,
        "IC_p3": IC_p3,
        "AIC_1": AIC_1,
        "BIC_1": BIC_1,
        "AIC_2": AIC_2,
        "BIC_2": BIC_2,
        "AIC_3": AIC_3,
        "BIC_3": BIC_3,
    }


def select_k(criterion_values: np.ndarray) -> int:
    """
    Select the number of factors as the minimizer of a criterion.

    In case of ties, choose the smallest k (as specified in the paper).

    Parameters
    ----------
    criterion_values : np.ndarray
        Array of criterion values for k = 0, 1, ..., kmax.

    Returns
    -------
    int
        Selected number of factors k_hat.
    """
    return int(np.argmin(criterion_values))


CRITERION_NAMES = [
    "PC_p1", "PC_p2", "PC_p3",
    "IC_p1", "IC_p2", "IC_p3",
    "AIC_1", "BIC_1",
    "AIC_2", "BIC_2",
    "AIC_3", "BIC_3",
]
