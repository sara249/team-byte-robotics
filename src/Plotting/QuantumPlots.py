import os
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

SOLVER_ORDER = {
    "ClassicalGLNS": "CGLNS (No Preproc)",
    "ClassicalGLNS_NN2C": "CGLNS (NN2C)",
    "GLNS_NN2C": "GLNS_NN2C",
    "DirectGTSPQuboSolver": "Q-GTSP",
    "QAOAGTSPSolver": "C-QAOA",
}
SOLVER_LABEL_ORDER = [SOLVER_ORDER[s] for s in SOLVER_ORDER]

COLOR_MAP = {
    "ClassicalGLNS": "#FF3B3B",        # bright red
    "ClassicalGLNS_NN2C": "#F1C40F",  # yellow
    "DirectGTSPQuboSolver": "#2ECC71", # nice green
    "QAOAGTSPSolver": "#1F77FF",       # nice blue
    "GLNS_NN2C": "#9B59B6",           # purple
}

SOLVER_WHITELIST = list(SOLVER_ORDER.keys())

def solver_label(solver: str) -> str:
    return SOLVER_ORDER.get(solver, solver)

def plot_normalized_costs(filename: str, location: Path, output_name = None):
    path = location / filename
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")

    df = pd.read_csv(path)
    df = df[df["solver"].isin(SOLVER_WHITELIST)]

    if "normalized_cost" not in df.columns:
        if "cost" in df.columns and "lower_bound" in df.columns:
            df["normalized_cost"] = df["cost"] / df["lower_bound"]
        else:
            raise ValueError("Missing 'normalized_cost' (and cannot compute it).")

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

    print(f"[plot_normalized_costs] Plotted solvers: {solvers}")
    x = np.arange(n_instances)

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

    marker_cycle = ["o", "s", "^", "D", "P", "X", "v", "<", ">", "*", "h", "8"]
    marker_map = {solver: marker_cycle[i % len(marker_cycle)] for i, solver in enumerate(solvers)}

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

    plt.figure(figsize=(11.5, 4.8))
    ax = plt.gca()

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

    fail_y = y_max + (y_max - y_min) * 0.04
    ax.axhline(1.0, linestyle=":", linewidth=1.2, alpha=0.8)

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
            label=solver_label(solver),
            alpha=0.95,
            zorder=5,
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
    #plt.savefig(location / "normalized_costs.svg", bbox_inches="tight")
    folder_name = os.path.join(location, f"normalized_cost_vs_instance_index")
    os.makedirs(folder_name, exist_ok=True)
    plot_filename = f"fig7_normalized_costs" + (output_name if output_name else "") + ".png"
    plt.savefig(os.path.join(folder_name, plot_filename), dpi=400)
    plt.close()


def plot_runtime(filename: str, location: Path, output_name = None):
    path = location / filename
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")

    df = pd.read_csv(path)
    df = df[df["valid"] == True]
    df = df[df["solver"].isin(SOLVER_WHITELIST)]

    solvers = sorted(df["solver"].unique())
    print(f"[plot_runtime] Plotted solvers: {solvers}")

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
    colors = [COLOR_MAP.get(solver, "black") for solver in solvers]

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

    plt.xticks(
    x,
    [solver_label(s) for s in solvers],
    rotation=30,
    ha="right"
    )

    plt.ylabel("Average runtime (seconds)")
    plt.title("GTSP Solver Comparison — Average Runtime")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    os.makedirs(location, exist_ok=True)
    #plt.savefig(location / "total_runtime.svg", bbox_inches="tight")
    folder_name = os.path.join(location, f"time_plots")
    os.makedirs(folder_name, exist_ok=True)
    plot_filename = f"fig6total_runtime" + (output_name if output_name else "") + ".png"
    plt.savefig(os.path.join(folder_name, plot_filename), dpi=400)
    plt.close()


def plot_normalized_costs_by_dimension_boxplot(filename: str, location: Path, output_name=None):
    file_path = location / filename
    df = pd.read_csv(file_path)
    df = df[df["solver"].isin(SOLVER_WHITELIST)]

    df = df.dropna(subset=['dimension', 'solver', 'normalized_cost'])
    df['dimension'] = df['dimension'].astype(int)

    solvers = df['solver'].unique()
    print(f"[plot_normalized_costs_by_dimension_boxplot] Plotted solvers: {solvers}")

    # Map solver names to display labels
    df['solver_label'] = df['solver'].map(SOLVER_ORDER)

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    ax = sns.boxplot(
        data=df,
        x='dimension',
        y='normalized_cost',
        hue='solver_label', 
        hue_order=SOLVER_LABEL_ORDER,
        palette={SOLVER_ORDER[k]: v for k, v in COLOR_MAP.items()},
    )

    ax.set_xlabel("Dimension")
    ax.set_ylabel("Normalized Cost")
    ax.set_title("Normalized Cost by Dimension for Each Solver")
    plt.legend(title="Solver", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()

    os.makedirs(location, exist_ok=True)
    folder_name = os.path.join(location, "boxplots_normalized_cost_by_dimension")
    os.makedirs(folder_name, exist_ok=True)
    plot_filename = f"fig5_normalized_cost_by_dimension" + (output_name if output_name else "") + ".png"
    plt.savefig(os.path.join(folder_name, plot_filename), dpi=400)
    plt.close()

def plot_normalized_cost_boxplot(csv_name, data_dir, output_name=None):
    df = pd.read_csv(os.path.join(data_dir, csv_name))
    df = df[df["solver"].isin(SOLVER_WHITELIST)]

    df["solver_label"] = df["solver"].map(SOLVER_ORDER)

    solver_order = [s for s in SOLVER_ORDER if s in df["solver"].unique()]
    print(f"[plot_normalized_cost_boxplot] Plotted solvers: {solver_order}")
    label_order = [SOLVER_ORDER[s] for s in solver_order]

    plt.figure(figsize=(6, 4))
    sns.boxplot(
        data=df,
        x="solver_label", 
        y="normalized_cost",
        order=label_order,
        palette={SOLVER_ORDER[k]: v for k, v in COLOR_MAP.items()},
        hue="solver_label",
        hue_order=SOLVER_LABEL_ORDER,
        dodge=False,
        showfliers=False 
    )

    sns.stripplot(
        data=df,
        x="solver_label",
        y="normalized_cost",
        order=label_order,
        color="black",
        alpha=0.4,
        jitter=True
    )

    plt.ylabel("Normalized Cost")
    plt.xlabel("")
    plt.xticks(rotation=45)
    plt.tight_layout()

    folder_name = os.path.join(data_dir, "normalized_cost_box")
    os.makedirs(folder_name, exist_ok=True)
    filename = f"fig1_normalized_cost_boxplot" + (output_name if output_name else "") + ".png"
    plt.savefig(os.path.join(folder_name, filename), dpi=400)
    plt.close()

def plot_scaling_behavior(csv_name, data_dir, output_name=None):
    df = pd.read_csv(os.path.join(data_dir, csv_name))
    df = df[df["solver"].isin(SOLVER_WHITELIST)]

    solver_order = [s for s in SOLVER_ORDER if s in df["solver"].unique()]
    print(f"[plot_scaling_behavior] Plotted solvers: {solver_order}")

    df["solver_label"] = df["solver"].map(SOLVER_ORDER)

    label_order = [SOLVER_ORDER[s] for s in solver_order]
    label_palette = {SOLVER_ORDER[k]: v for k, v in COLOR_MAP.items()}

    plt.figure(figsize=(10, 4))
    ax = sns.lineplot(
        data=df,
        x="dimension",
        y="normalized_cost",
        hue="solver_label",
        hue_order=SOLVER_LABEL_ORDER,
        palette=label_palette,
        errorbar="sd",
        marker="o",
    )

    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    #ax.set_xlim(0, 300)
    #ax.set_yscale("log")
    plt.xlabel("Problem Dimension")
    plt.ylabel("Mean Normalized Cost")
    plt.xticks(rotation=45)

    ax.legend(
        title="Solver",
        bbox_to_anchor=(1.02, 1),
        loc='upper left',
        borderaxespad=0,
        frameon=True
    )

    plt.tight_layout()
    plt.xticks(rotation=45)

    folder_name = os.path.join(data_dir, "scaling_behavior")
    os.makedirs(folder_name, exist_ok=True)
    filename = f"fig2_dimension_vs_normalized_cost" + (output_name if output_name else "") + ".png"
    plt.savefig(os.path.join(folder_name, filename), dpi=400)
    plt.close()

def plot_classical_vs_quantum_time(csv_name, data_dir, output_name=None):
    df = pd.read_csv(os.path.join(data_dir, csv_name))
    df = df[df["solver"].isin(SOLVER_WHITELIST)]

    solvers = df["solver"].unique()
    print(f"[plot_classical_vs_quantum_time] Plotted solvers: {solvers}")

    df_long = df.melt(
        id_vars=["solver"],
        value_vars=["classical_time", "quantum_time"],
        var_name="time_type",
        value_name="time",
    )
    df_long = df_long[df_long["time"] > 0]

    df_long["solver_label"] = df_long["solver"].map(SOLVER_ORDER)

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=df_long,
        x="solver_label",
        y="time",
        order=SOLVER_LABEL_ORDER,
        errorbar="sd",
        palette={SOLVER_ORDER[k]: v for k, v in COLOR_MAP.items()},
    )

    plt.yscale("log")
    plt.ylabel("Time (s)")
    plt.xlabel("")
    plt.title("Solver Times (Classical vs Quantum)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    #plt.savefig(os.path.join(data_dir, "fig3_classical_vs_quantum_time.svg"), format="svg")
    folder_name = os.path.join(data_dir, f"time_plots")
    os.makedirs(folder_name, exist_ok=True)
    filename = f"fig3_classical_vs_quantum_time" + (output_name if output_name else "") + ".png"
    plt.savefig(os.path.join(folder_name, filename), dpi=400)
    plt.close()

def plot_normalized_cost_bar_chart(csv_name, data_dir, output_name = None):
    df = pd.read_csv(os.path.join(data_dir, csv_name))
    df = df[df["solver"].isin(SOLVER_WHITELIST)]
    solver_order = [s for s in SOLVER_ORDER if s in df["solver"].unique()]
    print(f"[plot_normalized_cost_bar_chart] Plotted solvers: {solver_order}")

    stats = (
        df.groupby("solver")["normalized_cost"]
        .agg(["mean", "std"])
        .reindex(solver_order)
        .reset_index()
    )
    stats["solver_label"] = stats["solver"].map(SOLVER_ORDER)


    plt.figure(figsize=(6, 4))
    plt.bar(
        stats["solver_label"],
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
    #plt.savefig(os.path.join(data_dir, "fig4_bar_mean_normalized_cost.svg"), format="svg")
    folder_name = os.path.join(data_dir, f"bar_mean_normalized_cost")
    os.makedirs(folder_name, exist_ok=True)
    filename = f"fig4_bar_mean_normalized_cost" + (output_name if output_name else "") + ".png"
    plt.savefig(os.path.join(folder_name, filename), dpi=400)
    plt.close()

if __name__ == "__main__":
    RESULTS_DIR = Path(__file__).parent.parent.parent / "results" / "MERGEPLOTS"
    CSV_NAME = "QuantumPipelineResults.csv"
    OUTPUT_SUFFIX = "_glns_comparison"

    print(f"Generating plots for GLNS preprocessing comparison...")
    print(f"Results directory: {RESULTS_DIR}")
    print(f"CSV file: {CSV_NAME}")

    plot_normalized_cost_boxplot(CSV_NAME, RESULTS_DIR, OUTPUT_SUFFIX)
    plot_normalized_costs_by_dimension_boxplot(CSV_NAME, RESULTS_DIR, OUTPUT_SUFFIX)
    plot_scaling_behavior(CSV_NAME, RESULTS_DIR, OUTPUT_SUFFIX)
    plot_normalized_cost_bar_chart(CSV_NAME, RESULTS_DIR, OUTPUT_SUFFIX)
    plot_normalized_costs(CSV_NAME, RESULTS_DIR, OUTPUT_SUFFIX)
    plot_runtime(CSV_NAME, RESULTS_DIR, OUTPUT_SUFFIX)

    print(f"\nAll plots saved to: {RESULTS_DIR}")
