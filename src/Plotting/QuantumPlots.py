import os
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


color_map = {
    "ClassicalSimulatedAnnealing": "#F8634A",
    "ClassicalLocalSearch": "#33C1F2",
    "DirectGTSPQAOASolver": "#DC4BDC",
    "ClusterDynProgSolver": "#FFB83D",
    "DirectGTSPQuboSolver": "#23A849",
    "ClassicalGLNS": "#013220",
    "Tommy_QAOA": "#87CEBF",

}


# ============================================================
# COST PLOT
# ============================================================
def plot_normalized_costs(filename: str, location: Path):
    """
    Simple line plot of normalized cost (cost / lower bound).

    - One line per solver
    - Solver-specific marker shape
    - If a solver failed/invalid on an instance, mark it with a big red X at that x-position
    - Add a short solver label next to each red X so you know who failed where
    - Global instance order is sorted by lower bound
    """

    path = location / filename
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")

    df = pd.read_csv(path)

    # If normalized_cost is missing, compute if possible
    if "normalized_cost" not in df.columns:
        if "cost" in df.columns and "lower_bound" in df.columns:
            df["normalized_cost"] = df["cost"] / df["lower_bound"]
        else:
            raise ValueError("Missing 'normalized_cost' (and cannot compute it).")

    # --------------------------------------------------
    # Global instance order
    # --------------------------------------------------
    instance_order = (
        df[["instance", "lower_bound"]]
        .drop_duplicates()
        .sort_values("lower_bound")
        .reset_index(drop=True)
    )

    instances = instance_order["instance"].tolist()
    instance_to_x = {inst: idx for idx, inst in enumerate(instances)}

    solvers = sorted(df["solver"].unique())
    n_instances = len(instances)
    x = np.arange(n_instances)

    # --------------------------------------------------
    # Allocate arrays per solver
    # --------------------------------------------------
    Y = {solver: np.full(n_instances, np.nan) for solver in solvers}
    failed = {solver: np.zeros(n_instances, dtype=bool) for solver in solvers}

    for _, row in df.iterrows():
        inst = row.get("instance")
        solver = row.get("solver")

        if inst not in instance_to_x:
            continue
        if solver not in Y:
            continue

        xi = instance_to_x[inst]

        is_valid = bool(row.get("valid", False))
        val = row.get("normalized_cost", np.nan)

        if is_valid and not pd.isna(val):
            Y[solver][xi] = float(val)
        else:
            failed[solver][xi] = True

    # --------------------------------------------------
    # Marker map (distinct per solver)
    # --------------------------------------------------
    marker_cycle = ["o", "s", "^", "D", "P", "X", "v", "<", ">", "*", "h", "8"]
    marker_map = {solver: marker_cycle[i % len(marker_cycle)] for i, solver in enumerate(solvers)}

    # --------------------------------------------------
    # Short solver tags for failure labels
    # (fallback: first 8 chars)
    # --------------------------------------------------
    solver_tag = {
        "ClassicalSimulatedAnnealing": "CSA",
        "ClassicalLocalSearch": "CLS",
        "DirectGTSPQAOASolver": "QAOA",
        "ClusterDynProgSolver": "DP",
        "DirectGTSPQuboSolver": "QUBO",
        "Tommy_QAOA": "TQ",
    }
    def tag(s: str) -> str:
        return solver_tag.get(s, s[:8])

    # --------------------------------------------------
    # Plot
    # --------------------------------------------------
    plt.figure(figsize=(11.5, 4.8))
    ax = plt.gca()

    # y-range based on valid values
    all_valid_vals = []
    for solver in solvers:
        vals = Y[solver]
        vals = vals[~np.isnan(vals)]
        if len(vals) > 0:
            all_valid_vals.append(vals)

    if len(all_valid_vals) > 0:
        all_valid_vals = np.concatenate(all_valid_vals)
        y_min = max(0.0, np.min(all_valid_vals) * 0.98)
        y_max = np.max(all_valid_vals) * 1.05
    else:
        y_min, y_max = 0.9, 1.5

    # Put failure X slightly above the visible range
    fail_y = y_max + (y_max - y_min) * 0.04

    # Reference line at 1.0
    ax.axhline(1.0, linestyle=":", linewidth=1.2, alpha=0.8)

    # Plot lines
    for solver in solvers:
        color = color_map.get(solver, "#888888")
        marker = marker_map[solver]

        ax.plot(
            x,
            Y[solver],
            color=color,
            linewidth=2.0,
            marker=marker,
            markersize=6.5,
            markeredgecolor="black",
            markeredgewidth=0.8,
            label=solver,
            alpha=0.95,
            zorder=5,
        )

    # Plot failures + labels (with slight vertical stacking to avoid overlap)
    # If multiple solvers fail on the same instance, we stack their labels upward.
    fail_stack_counter = {}  # x_index -> how many labels already placed

    for solver in solvers:
        fail_idx = np.where(failed[solver])[0]
        if len(fail_idx) == 0:
            continue

        # red X
        ax.scatter(
            fail_idx,
            np.full(len(fail_idx), fail_y),
            marker="x",
            s=80,
            linewidths=2.2,
            color="red",
            zorder=20,
        )

        # text labels next to each X
        for xi in fail_idx:
            k = fail_stack_counter.get(xi, 0)
            fail_stack_counter[xi] = k + 1

            # stack labels slightly upward
            y_text = fail_y + k * (y_max - y_min) * 0.02

            ax.text(
                xi + 0.15,          # small right offset
                y_text,
                tag(solver),
                color="red",
                fontsize=8,
                fontweight="bold",
                verticalalignment="center",
                zorder=25,
            )

    ax.set_xlabel("Instance index (sorted by lower bound)")
    ax.set_ylabel("Cost / Lower Bound")
    ax.set_title("GTSP Solver Comparison — Normalized Cost")
    ax.grid(True, alpha=0.25)

    ax.set_ylim(y_min, fail_y + (y_max - y_min) * 0.12)

    ax.legend(
        title="Solver",
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        frameon=True,
    )

    plt.tight_layout()
    os.makedirs(location, exist_ok=True)
    plt.savefig(location / "normalized_costs.svg", bbox_inches="tight")
    # plt.show()


# ============================================================
# TIME PLOT (AVERAGED BAR PLOT)
# ============================================================
def plot_runtime(filename: str, location: Path):
    """
    Bar plot of AVERAGE runtime per solver.
    Classical and quantum time are shown as stacked bars.

    Averaging is done over valid runs only.
    """

    path = location / filename
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")

    df = pd.read_csv(path)
    df = df[df["valid"] == True]

    solvers = sorted(df["solver"].unique())

    avg_classical = []
    avg_quantum = []

    for solver in solvers:
        sdf = df[df["solver"] == solver]

        classical_mean = sdf["classical_time"].dropna().mean() if "classical_time" in sdf.columns else np.nan
        quantum_mean = sdf["quantum_time"].dropna().mean() if "quantum_time" in sdf.columns else np.nan

        avg_classical.append(0.0 if np.isnan(classical_mean) else classical_mean)
        avg_quantum.append(0.0 if np.isnan(quantum_mean) else quantum_mean)

    x = np.arange(len(solvers))

    plt.figure(figsize=(9, 4))

    colors = [color_map.get(s, "#888888") for s in solvers]

    plt.bar(
        x,
        avg_classical,
        label="Classical time",
        color=colors,
        edgecolor="black",
        linewidth=0.6,
    )

    plt.bar(
        x,
        avg_quantum,
        bottom=avg_classical,
        label="Quantum time",
        color=colors,
        edgecolor="black",
        linewidth=0.6,
        hatch="///",
        alpha=1.0,
    )

    plt.xticks(x, solvers, rotation=30, ha="right")
    plt.ylabel("Average runtime (seconds)")
    plt.title("GTSP Solver Comparison — Average Runtime")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    os.makedirs(location, exist_ok=True)
    plt.savefig(location / "total_runtime.svg")
    # plt.show()


def plot_normalized_costs_by_dimension_boxplot(filename: str, location: Path):
    """
    Reads a CSV file with TSP solver results and plots boxplots of normalized_cost
    vs. dimension for each solver.
    """
    file_path = location / filename
    df = pd.read_csv(file_path)

    df = df.dropna(subset=['dimension', 'solver', 'normalized_cost'])
    df['dimension'] = df['dimension'].astype(int)

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(10, 6))
    ax = sns.boxplot(
        data=df,
        x='dimension',
        y='normalized_cost',
        hue='solver',
        palette=color_map,
    )

    ax.set_xlabel("Dimension (Integer)")
    ax.set_ylabel("Normalized Cost")
    ax.set_title("Normalized Cost by Dimension for Each Solver")
    plt.legend(title="Solver", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()

    os.makedirs(location, exist_ok=True)
    plt.savefig(location / "normalized_cost_by_dimension.svg")
    # plt.show()
