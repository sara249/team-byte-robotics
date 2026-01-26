import os
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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
        color = COLOR_MAP.get(solver, "#888888")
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

    # Use color_map for each solver
    colors = [COLOR_MAP.get(solver, None) for solver in solvers]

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
        palette=COLOR_MAP,  # assign the color_map
    )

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




