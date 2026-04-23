# Repository: qca-monte-carlo-reproduction-of-factor-number-selectio

## Purpose
Reproduction of Bai and Ng (2002) "Determining the Number of Factors in Approximate Factor Models"
- Monte Carlo experiments (exp_1): Tables I–VIII
- Empirical application (exp_2): U.S. monthly stock returns 1994–1998

## Structure
```
src/
  bai_ng_criteria.py   # Core criteria computation (PC_p1..3, IC_p1..3, AIC/BIC benchmarks)
  data_generation.py   # DGP for all 6 simulation scenarios
  monte_carlo.py       # Monte Carlo engine (1000 replications per cell)
  empirical.py         # Empirical application with CRSP-like data
  visualization.py     # Table/plot generation
tests/
  test_criteria.py     # Unit tests for criteria formulas
  test_data_gen.py     # Tests for DGP correctness
  test_monte_carlo.py  # Integration tests for MC engine
results/
  RESULTS.md           # Summary metrics and findings
  tables/              # CSV tables I–VIII
  figures/             # PNG plots
main.py                # Experiment runner
```

## Key Implementation Notes
- numpy.linalg.eigh used for symmetric matrices (XX' or X'X)
- Eigenvalues sorted descending; top-k eigenvectors used
- T<N: eigenvectors of XX' → F_hat = sqrt(T) * eigvecs
- T>N: eigenvectors of X'X → Lambda_hat = sqrt(N) * eigvecs, F_hat = X @ Lambda_hat / N
- kmax=8 for Monte Carlo, kmax=15 for empirical
- sigma_hat^2 = V(kmax) for PC criteria
- C_NT = min(sqrt(N), sqrt(T))
- Preprocessing: demean + unit-variance standardization (Monte Carlo); demean only (empirical)
- 1000 replications per design cell; deterministic seeds
- Custom implementation — Context7 found no library equivalent for Bai-Ng criteria

## Libraries Used
- numpy: eigendecomposition, random number generation
- scipy.linalg: alternative linear algebra
- pandas: data organization and table output
- matplotlib/seaborn: visualization
- pytest: testing
- massive: financial data retrieval (empirical application)
