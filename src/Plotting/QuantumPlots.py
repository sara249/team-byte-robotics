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
import matplotlib.ticker as mticker

sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

SOLVER_ORDER = [
    "ClassicalSimulatedAnnealing",
    "ClassicalLocalSearch",
    "DirectGTSPQAOASolver",
    #"ClusterDynProgSolver",
    #"DirectGTSPQuboSolver",
    #"Tommy_QAOA"
]

COLOR_MAP = {
    "ClassicalSimulatedAnnealing": "#F8634A",
    "ClassicalLocalSearch": "#33C1F2",
    "DirectGTSPQAOASolver": "#DC4BDC",
    "ClusterDynProgSolver": "#FFB83D",
    "ClassicalGLNS": "#23A849",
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
        color = COLOR_MAP.get(solver, None)  # Use color_map if available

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
    colors = [COLOR_MAP.get(solver, None) for solver in solvers]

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
        palette=COLOR_MAP,  # assign the color_map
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


# -----------------------------
# Figure 1 — Box plot
# -----------------------------
def plot_normalized_cost_boxplot(csv_name, data_dir):
    df = pd.read_csv(os.path.join(data_dir, csv_name))
    solver_order = [s for s in SOLVER_ORDER if s in df["solver"].unique()]

    plt.figure(figsize=(6, 4))
    sns.boxplot(
        data=df,
        x="solver",
        y="normalized_cost",
        hue="solver",
        order=solver_order,
        palette=COLOR_MAP,
        legend=False
    )
    sns.stripplot(
        data=df,
        x="solver",
        y="normalized_cost",
        hue="solver",
        order=solver_order,
        color="black",
        alpha=0.4,
        jitter=True
    )

    plt.ylabel("Normalized Cost")
    plt.xlabel("")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(
        os.path.join(data_dir, "fig1_normalized_cost_boxplot.svg"),
        format="svg"
    )
    plt.close()


# -----------------------------
# Figure 2 — Scaling behavior
# -----------------------------
def plot_scaling_behavior(csv_name, data_dir):
    df = pd.read_csv(os.path.join(data_dir, csv_name))
    solver_order = [s for s in SOLVER_ORDER if s in df["solver"].unique()]

    plt.figure(figsize=(6, 4))
    ax = sns.lineplot(
        data=df,
        x="dimension",
        y="normalized_cost",
        hue="solver",
        hue_order=solver_order,
        palette=COLOR_MAP,
        errorbar="sd",
        marker="o"
    )


    # Force x-axis ticks to be integers
    ax.xaxis.set_major_locator(mticker.MultipleLocator(2))

    plt.xlabel("Problem Dimension")
    plt.ylabel("Mean Normalized Cost")
    plt.tight_layout()
    plt.savefig(
        os.path.join(data_dir, "fig2_dimension_vs_normalized_cost.svg"),
        format="svg"
    )
    plt.close()


def plot_classical_vs_quantum_time(csv_name, data_dir):

    # Load your CSV data
    df = pd.read_csv(os.path.join(data_dir, csv_name))

    # Melt to long format
    df_long = df.melt(
        id_vars=['solver'], 
        value_vars=['classical_time', 'quantum_time'], 
        var_name='time_type', 
        value_name='time'
    )

    # Filter out zeros
    df_long = df_long[df_long['time'] != 0]

    # Plot barplot: bars colored by solver
    plt.figure(figsize=(10,6))
    sns.barplot(
        data=df_long,
        x='solver',
        y='time',
        hue = 'solver',
        ci='sd',
        palette=COLOR_MAP
    )

    plt.yscale('log')  # optional if times vary a lot
    plt.ylabel("Time (s)")
    plt.title("Solver Times (Classical vs Quantum)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


    # Save as SVG
    plt.savefig(os.path.join(data_dir, "fig3_classical_vs_quantum_time.svg"), format="svg")
    plt.close()



# -----------------------------
# Figure 5 — Bar chart
# -----------------------------
def plot_normalized_cost_bar_chart(csv_name, data_dir):
    df = pd.read_csv(os.path.join(data_dir, csv_name))
    solver_order = [s for s in SOLVER_ORDER if s in df["solver"].unique()]

    stats = (
        df.groupby("solver")["normalized_cost"]
        .agg(["mean", "std"])
        .reindex(solver_order)
        .reset_index()
    )

    plt.figure(figsize=(6, 4))
    plt.bar(
        stats["solver"],
        stats["mean"],
        yerr=stats["std"],
        capsize=5,
        color=[COLOR_MAP[s] for s in stats["solver"]],
        edgecolor="black",
        linewidth=0.8
    )

    plt.ylabel("Mean Normalized Cost")
    plt.xlabel("")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(
        os.path.join(data_dir, "fig4_bar_mean_normalized_cost.svg"),
        format="svg"
    )
    plt.close()




