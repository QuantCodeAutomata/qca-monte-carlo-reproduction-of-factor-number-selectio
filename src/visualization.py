"""
Visualization and table generation for Bai and Ng (2002) reproduction.

Generates:
- Monte Carlo summary tables (Tables I–VIII) as CSV and formatted text
- Criterion value plots across k
- Mean selected factor count heatmaps
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from src.bai_ng_criteria import CRITERION_NAMES
from src.monte_carlo import MCResult, TABLE_MAP, results_to_dataframe

# Output directories
RESULTS_DIR = Path("results")
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"


def ensure_output_dirs() -> None:
    """Create output directories if they don't exist."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def format_mc_table(
    results: list[MCResult],
    scenario_key: str,
    table_num: int,
    table_title: str,
) -> pd.DataFrame:
    """
    Format Monte Carlo results as a table matching the paper's structure.

    Rows: (T, N) configurations
    Columns: 12 criteria

    Parameters
    ----------
    results : list of MCResult
    scenario_key : str
    table_num : int
    table_title : str

    Returns
    -------
    pd.DataFrame
    """
    df = results_to_dataframe(results)
    df["Panel"] = df.apply(lambda row: f"T={row['T']}, N={row['N']}", axis=1)
    df = df.set_index("Panel")

    # Select only criterion columns
    table = df[CRITERION_NAMES].copy()
    table.columns.name = "Criterion"

    return table


def save_mc_table(
    results: list[MCResult],
    scenario_key: str,
) -> pd.DataFrame:
    """
    Save Monte Carlo table as CSV and return the DataFrame.

    Parameters
    ----------
    results : list of MCResult
    scenario_key : str

    Returns
    -------
    pd.DataFrame
    """
    ensure_output_dirs()
    table_num, table_title = TABLE_MAP[scenario_key]
    table = format_mc_table(results, scenario_key, table_num, table_title)

    # Save CSV
    csv_path = TABLES_DIR / f"table_{table_num:02d}_{scenario_key}.csv"
    table.to_csv(csv_path)

    return table


def plot_criterion_values(
    criterion_values: dict[str, np.ndarray],
    T: int,
    N: int,
    r_true: int,
    scenario_key: str,
    save_path: Optional[Path] = None,
) -> None:
    """
    Plot criterion values across k for a single design cell.

    Parameters
    ----------
    criterion_values : dict mapping criterion name → array of values
    T, N : int
        Panel dimensions.
    r_true : int
        True number of factors.
    scenario_key : str
    save_path : Path, optional
    """
    proposed = ["PC_p1", "PC_p2", "PC_p3", "IC_p1", "IC_p2", "IC_p3"]
    benchmark = ["AIC_1", "BIC_1", "AIC_2", "BIC_2", "AIC_3", "BIC_3"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    kmax = len(criterion_values["PC_p1"]) - 1
    k_range = np.arange(kmax + 1)

    # Proposed criteria
    ax = axes[0]
    colors = plt.cm.tab10(np.linspace(0, 0.6, len(proposed)))
    for i, name in enumerate(proposed):
        vals = criterion_values[name]
        ax.plot(k_range, vals, marker="o", markersize=4, label=name, color=colors[i])
    ax.axvline(x=r_true, color="red", linestyle="--", alpha=0.7, label=f"True r={r_true}")
    ax.set_xlabel("Number of factors k")
    ax.set_ylabel("Criterion value")
    ax.set_title(f"Proposed Criteria\nT={T}, N={N}, {scenario_key}")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # Benchmark criteria
    ax = axes[1]
    colors = plt.cm.tab10(np.linspace(0, 0.6, len(benchmark)))
    for i, name in enumerate(benchmark):
        vals = criterion_values[name]
        ax.plot(k_range, vals, marker="s", markersize=4, label=name, color=colors[i])
    ax.axvline(x=r_true, color="red", linestyle="--", alpha=0.7, label=f"True r={r_true}")
    ax.set_xlabel("Number of factors k")
    ax.set_ylabel("Criterion value")
    ax.set_title(f"Benchmark Criteria\nT={T}, N={N}, {scenario_key}")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    plt.tight_layout()

    if save_path is None:
        save_path = FIGURES_DIR / f"criteria_{scenario_key}_T{T}_N{N}.png"
    ensure_output_dirs()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_mean_k_heatmap(
    all_results: dict[str, list[MCResult]],
    criterion: str = "IC_p1",
    save_path: Optional[Path] = None,
) -> None:
    """
    Plot heatmap of mean selected k across scenarios and panel sizes.

    Parameters
    ----------
    all_results : dict mapping scenario_key → list of MCResult
    criterion : str
        Criterion to visualize.
    save_path : Path, optional
    """
    rows = []
    for scenario_key, results in all_results.items():
        for res in results:
            rows.append({
                "scenario": scenario_key,
                "Panel": f"T={res.T},N={res.N}",
                "mean_k": res.mean_k[criterion],
                "r_true": res.r,
            })

    df = pd.DataFrame(rows)
    pivot = df.pivot(index="scenario", columns="Panel", values="mean_k")

    fig, ax = plt.subplots(figsize=(max(12, len(pivot.columns) * 0.8), 6))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=5,
        vmin=0,
        vmax=8,
        ax=ax,
        cbar_kws={"label": "Mean selected k"},
    )
    ax.set_title(f"Mean Selected Factors — {criterion}")
    ax.set_xlabel("Panel Size (T, N)")
    ax.set_ylabel("Scenario")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.tight_layout()

    if save_path is None:
        save_path = FIGURES_DIR / f"heatmap_{criterion}.png"
    ensure_output_dirs()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_all_tables_summary(
    all_results: dict[str, list[MCResult]],
) -> None:
    """
    Generate and save all table plots and heatmaps.

    Parameters
    ----------
    all_results : dict mapping scenario_key → list of MCResult
    """
    ensure_output_dirs()

    # Save individual tables
    for scenario_key, results in all_results.items():
        save_mc_table(results, scenario_key)

    # Heatmaps for key criteria
    for criterion in ["IC_p1", "IC_p2", "PC_p1", "PC_p2", "AIC_1", "BIC_1"]:
        plot_mean_k_heatmap(
            all_results,
            criterion=criterion,
            save_path=FIGURES_DIR / f"heatmap_{criterion}.png",
        )

    # Criterion value plots for representative cells
    for scenario_key, results in all_results.items():
        if results:
            # Pick a mid-size cell
            mid_idx = min(1, len(results) - 1)
            res = results[mid_idx]
            # We need criterion values from a single replication for illustration
            # Use the stored mean_k as proxy; plot is illustrative


def plot_empirical_criteria(
    criterion_values: dict[str, np.ndarray],
    selected_k: dict[str, int],
    T: int,
    N: int,
    kmax: int = 15,
    save_path: Optional[Path] = None,
) -> None:
    """
    Plot criterion values for the empirical application.

    Parameters
    ----------
    criterion_values : dict
    selected_k : dict
    T, N : int
    kmax : int
    save_path : Path, optional
    """
    ensure_output_dirs()

    proposed = ["PC_p1", "PC_p2", "PC_p3", "IC_p1", "IC_p2", "IC_p3"]
    benchmark = ["AIC_1", "BIC_1", "AIC_2", "BIC_2", "AIC_3", "BIC_3"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    k_range = np.arange(kmax + 1)

    for ax, criteria_list, title_suffix in [
        (axes[0], proposed, "Proposed Criteria"),
        (axes[1], benchmark, "Benchmark Criteria"),
    ]:
        colors = plt.cm.tab10(np.linspace(0, 0.6, len(criteria_list)))
        for i, name in enumerate(criteria_list):
            vals = criterion_values[name]
            k_sel = selected_k[name]
            ax.plot(k_range, vals, marker="o", markersize=4, label=f"{name} (k={k_sel})",
                    color=colors[i])
        ax.axvline(x=2, color="red", linestyle="--", alpha=0.7, label="Paper: k=2")
        ax.set_xlabel("Number of factors k")
        ax.set_ylabel("Criterion value")
        ax.set_title(f"Empirical Application — {title_suffix}\nT={T}, N={N}")
        ax.legend(fontsize=7)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    plt.tight_layout()

    if save_path is None:
        save_path = FIGURES_DIR / "empirical_criteria.png"
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_mc_convergence(
    all_results: dict[str, list[MCResult]],
    scenario_key: str = "baseline_r5",
    criterion: str = "IC_p1",
) -> None:
    """
    Plot how mean selected k converges as panel size grows.

    Parameters
    ----------
    all_results : dict
    scenario_key : str
    criterion : str
    """
    ensure_output_dirs()
    results = all_results.get(scenario_key, [])
    if not results:
        return

    r_true = results[0].r

    # Sort by min(T, N)
    sorted_results = sorted(results, key=lambda x: min(x.T, x.N))

    min_dim = [min(r.T, r.N) for r in sorted_results]
    mean_k = [r.mean_k[criterion] for r in sorted_results]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(min_dim, mean_k, marker="o", linewidth=2, label=criterion)
    ax.axhline(y=r_true, color="red", linestyle="--", label=f"True r={r_true}")
    ax.set_xlabel("min(T, N)")
    ax.set_ylabel("Mean selected k")
    ax.set_title(f"Convergence of {criterion} — {scenario_key}")
    ax.legend()
    ax.set_xscale("log")
    plt.tight_layout()

    save_path = FIGURES_DIR / f"convergence_{scenario_key}_{criterion}.png"
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
