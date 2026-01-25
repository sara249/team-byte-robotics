import os
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


color_map = {
    "ClassicalSimulatedAnnealing": "#F8634A",
    "ClassicalLocalSearch": "#33C1F2",
    "DirectGTSPQAOASolver": "#DC4BDC",
    "ClusterDynProgSolver": "#FFB83D",
    "DirectGTSPQuboSolver": "#23A849",
    "Tommy_QAOA": "#87CEBF",
}


# ============================================================
# COST PLOT
# ============================================================
def plot_normalized_costs(filename: str, location: Path):
    """
    Line plot of normalized cost (cost / lower bound).
    Shared global instance order (sorted by lower bound).
    """

    path = location / filename
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")

    df = pd.read_csv(path)

    # --------------------------------------------------
    # Global instance order
    # --------------------------------------------------
    instance_order = (
        df[["instance", "lower_bound"]]
        .drop_duplicates()
        .sort_values("lower_bound")
        .reset_index(drop=True)
    )

    instance_to_x = {
        inst: idx for idx, inst in enumerate(instance_order["instance"])
    }

    n_instances = len(instance_order)
    solvers = sorted(df["solver"].unique())

    # --------------------------------------------------
    # Allocate curves
    # --------------------------------------------------
    curves = {
        solver: [math.nan] * n_instances for solver in solvers
    }

    for _, row in df.iterrows():
        if not row.get("valid", False):
            continue
        if pd.isna(row.get("normalized_cost")):
            continue

        x = instance_to_x[row["instance"]]
        curves[row["solver"]][x] = row["normalized_cost"]

    # --------------------------------------------------
    # Plot
    # --------------------------------------------------
    plt.figure(figsize=(9, 4))

    for solver, y in curves.items():
        linestyle = "--" if "Classical" in solver else "-"
        marker = "s" if "Classical" in solver else "o"
        color = color_map.get(solver, None)  # Use color_map if available

        plt.plot(
            range(n_instances),
            y,
            linestyle=linestyle,
            marker=marker,
            label=solver,
            color=color,
        )

    plt.axhline(1.0, linestyle=":", linewidth=1)
    plt.xlabel("Instance index (sorted by lower bound)")
    plt.ylabel("Cost / Lower Bound")
    plt.title("GTSP Solver Comparison — Normalized Cost")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    os.makedirs(location, exist_ok=True)
    plt.savefig(location / "normalized_costs.svg")
    #plt.show()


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

        classical_mean = sdf["classical_time"].dropna().mean()
        quantum_mean = sdf["quantum_time"].dropna().mean()

        avg_classical.append(0.0 if np.isnan(classical_mean) else classical_mean)
        avg_quantum.append(0.0 if np.isnan(quantum_mean) else quantum_mean)

    x = np.arange(len(solvers))

    plt.figure(figsize=(9, 4))

    # Use color_map for each solver
    colors = [color_map.get(solver, None) for solver in solvers]

    plt.bar(
        x,
        avg_classical,
        label="Classical time",
        color=colors,
    )

    plt.bar(
        x,
        avg_quantum,
        bottom=avg_classical,
        label="Quantum time",
        color=colors,
        alpha=0.6  # slightly lighter for quantum part
    )

    plt.xticks(x, solvers, rotation=30, ha="right")
    plt.ylabel("Average runtime (seconds)")
    plt.title("GTSP Solver Comparison — Average Runtime")
    plt.grid(axis="y")
    plt.legend()
    plt.tight_layout()

    os.makedirs(location, exist_ok=True)
    plt.savefig(location / "total_runtime.svg")
    #plt.show()


def plot_normalized_costs_by_dimension_boxplot(filename: str, location: Path):
    """
    Reads a CSV file with TSP solver results and plots boxplots of normalized_cost
    vs. dimension for each solver.

    Parameters:
    - filename: str, the CSV filename
    - location: Path, the directory where the CSV file is located
    """
    # Construct full file path
    file_path = location / filename

    # Read CSV
    df = pd.read_csv(file_path)

    # Drop rows that are completely empty or missing crucial columns
    df = df.dropna(subset=['dimension', 'solver', 'normalized_cost'])

    # Ensure dimension is integer
    df['dimension'] = df['dimension'].astype(int)

    # Set style
    sns.set_theme(style="whitegrid")

    # Create the boxplot
    plt.figure(figsize=(10, 6))
    ax = sns.boxplot(
        data=df,
        x='dimension',
        y='normalized_cost',
        hue='solver',
        palette=color_map,  # assign the color_map
    )

    # Improve readability
    ax.set_xlabel("Dimension (Integer)")
    ax.set_ylabel("Normalized Cost")
    ax.set_title("Normalized Cost by Dimension for Each Solver")
    plt.legend(title="Solver", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()

    os.makedirs(location, exist_ok=True)
    plt.savefig(location / "normalized_cost_by_dimension.svg")

    #plt.show()


