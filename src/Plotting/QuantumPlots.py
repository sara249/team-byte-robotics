import os
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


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

        plt.plot(
            range(n_instances),
            y,
            linestyle=linestyle,
            marker=marker,
            label=solver,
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

    plt.bar(
        x,
        avg_classical,
        label="Classical time",
    )

    plt.bar(
        x,
        avg_quantum,
        bottom=avg_classical,
        label="Quantum time",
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
