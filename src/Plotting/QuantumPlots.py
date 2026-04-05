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

REFERENCE_SOLVERS = ["ClassicalGurobiSolver", "ClassicalRandomSearch"]

def solver_label(solver: str) -> str:
    if solver == "ClassicalGurobiSolver":
        return "Gurobi (Optimal)"
    if solver == "ClassicalRandomSearch":
        return "Random Search"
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


def plot_normalized_costs_by_dimension_boxplot(filename: str, location: Path, output_name=None, metric="normalized_cost", raar_df=None):
    file_path = location / filename
    df = pd.read_csv(file_path)
    df = df[df["solver"].isin(SOLVER_WHITELIST)]

    if metric == "raar" and (raar_df is None or len(raar_df) == 0):
        print("[plot_normalized_costs_by_dimension_boxplot] No RAAR data to plot.")
        return

    plot_df = raar_df if metric == "raar" else df

    plot_df = plot_df.dropna(subset=['dimension', 'solver', metric])
    plot_df['dimension'] = plot_df['dimension'].astype(int)

    solvers = plot_df['solver'].unique()
    print(f"[plot_normalized_costs_by_dimension_boxplot] Plotted solvers: {solvers}")

    # Map solver names to display labels
    plot_df['solver_label'] = plot_df['solver'].map(SOLVER_ORDER)

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    ax = sns.boxplot(
        data=plot_df,
        x='dimension',
        y=metric,
        hue='solver_label', 
        hue_order=SOLVER_LABEL_ORDER,
        palette={SOLVER_ORDER[k]: v for k, v in COLOR_MAP.items()},
    )

    ax.set_xlabel("Dimension")
    ax.set_ylabel("RAAR" if metric == "raar" else "Normalized Cost")
    ax.set_title("RAAR by Dimension" if metric == "raar" else "Normalized Cost by Dimension for Each Solver")
    plt.legend(title="Solver", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()

    os.makedirs(location, exist_ok=True)
    folder_name = os.path.join(location, "boxplots_normalized_cost_by_dimension")
    os.makedirs(folder_name, exist_ok=True)
    plot_filename = f"fig5_normalized_cost_by_dimension" + (output_name if output_name else "") + ".png"
    plt.savefig(os.path.join(folder_name, plot_filename), dpi=400)
    plt.close()

def plot_normalized_cost_boxplot(csv_name, data_dir, output_name=None, metric="normalized_cost", raar_df=None):
    df = pd.read_csv(os.path.join(data_dir, csv_name))
    df = df[df["solver"].isin(SOLVER_WHITELIST)]

    df["solver_label"] = df["solver"].map(SOLVER_ORDER)

    if metric == "raar" and (raar_df is None or len(raar_df) == 0):
        print("[plot_normalized_cost_boxplot] No RAAR data to plot.")
        return

    solver_order = [s for s in SOLVER_ORDER if s in df["solver"].unique()]
    print(f"[plot_normalized_cost_boxplot] Plotted solvers: {solver_order}")
    label_order = [SOLVER_ORDER[s] for s in solver_order]

    plot_df = raar_df if metric == "raar" else df

    if "solver_label" not in plot_df.columns:
        plot_df = plot_df.copy()
        plot_df["solver_label"] = plot_df["solver"].map(SOLVER_ORDER)

    plt.figure(figsize=(6, 4))
    sns.boxplot(
        data=plot_df,
        x="solver_label", 
        y=metric,
        order=label_order,
        palette={SOLVER_ORDER[k]: v for k, v in COLOR_MAP.items()},
        hue="solver_label",
        hue_order=SOLVER_LABEL_ORDER,
        dodge=False,
        showfliers=False 
    )

    sns.stripplot(
        data=plot_df,
        x="solver_label" if metric == "raar" else "solver_label",
        y=metric,
        order=label_order,
        color="black",
        alpha=0.4,
        jitter=True
    )

    plt.ylabel("RAAR" if metric == "raar" else "Normalized Cost")
    plt.xlabel("")
    plt.xticks(rotation=45)
    plt.tight_layout()

    folder_name = os.path.join(data_dir, "normalized_cost_box")
    os.makedirs(folder_name, exist_ok=True)
    filename = f"fig1_normalized_cost_boxplot" + (output_name if output_name else "") + ".png"
    plt.savefig(os.path.join(folder_name, filename), dpi=400)
    plt.close()

def plot_scaling_behavior(csv_name, data_dir, output_name=None, metric="normalized_cost", raar_df=None):
    df = pd.read_csv(os.path.join(data_dir, csv_name))
    df = df[df["solver"].isin(SOLVER_WHITELIST)]

    if metric == "raar" and (raar_df is None or len(raar_df) == 0):
        print("[plot_scaling_behavior] No RAAR data to plot.")
        return

    solver_order = [s for s in SOLVER_ORDER if s in df["solver"].unique()]
    print(f"[plot_scaling_behavior] Plotted solvers: {solver_order}")

    plot_df = raar_df if metric == "raar" else df

    plot_df = plot_df.copy()
    plot_df["solver_label"] = plot_df["solver"].map(SOLVER_ORDER)

    label_order = [SOLVER_ORDER[s] for s in solver_order]
    label_palette = {SOLVER_ORDER[k]: v for k, v in COLOR_MAP.items()}

    plt.figure(figsize=(10, 4))
    ax = sns.lineplot(
        data=plot_df,
        x="dimension",
        y=metric,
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
    plt.ylabel("Mean RAAR" if metric == "raar" else "Mean Normalized Cost")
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

def plot_normalized_cost_bar_chart(csv_name, data_dir, output_name = None, metric="normalized_cost", raar_df=None):
    df = pd.read_csv(os.path.join(data_dir, csv_name))
    df = df[df["solver"].isin(SOLVER_WHITELIST)]

    if metric == "raar" and (raar_df is None or len(raar_df) == 0):
        print("[plot_normalized_cost_bar_chart] No RAAR data to plot.")
        return

    plot_df = raar_df if metric == "raar" else df

    solver_order = [s for s in SOLVER_ORDER if s in plot_df["solver"].unique()]
    print(f"[plot_normalized_cost_bar_chart] Plotted solvers: {solver_order}")

    stats = (
        plot_df.groupby("solver")[metric]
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

    plt.ylabel("Mean RAAR" if metric == "raar" else "Mean Normalized Cost")
    plt.xlabel("")
    plt.xticks(rotation=45)
    plt.tight_layout()
    #plt.savefig(os.path.join(data_dir, "fig4_bar_mean_normalized_cost.svg"), format="svg")
    folder_name = os.path.join(data_dir, f"bar_mean_normalized_cost")
    os.makedirs(folder_name, exist_ok=True)
    filename = f"fig4_bar_mean_normalized_cost" + (output_name if output_name else "") + ".png"
    plt.savefig(os.path.join(folder_name, filename), dpi=400)
    plt.close()




def compute_raar(df: pd.DataFrame, solver: str, gurobi_costs: dict, random_costs: dict) -> pd.Series:
    raar_values = []
    for _, row in df[df["solver"] == solver].iterrows():
        inst = row["instance"]
        solver_cost = row["cost"]
        
        if inst not in gurobi_costs or inst not in random_costs:
            raar_values.append(np.nan)
            continue
        if pd.isna(solver_cost) or pd.isna(gurobi_costs[inst]) or pd.isna(random_costs[inst]):
            raar_values.append(np.nan)
            continue
            
        gurobi_cost = gurobi_costs[inst]
        random_cost = random_costs[inst]
        
        if random_cost == gurobi_cost:
            raar_values.append(np.nan)
            continue
            
        raar = (random_cost - solver_cost) / (random_cost - gurobi_cost)
        raar_values.append(raar)
    
    return pd.Series(raar_values, index=df[df["solver"] == solver].index)


def plot_raar_comparison(filename: str, location: Path, output_name: str = None):
    path = location / filename
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")
    
    df = pd.read_csv(path)
    
    gurobi_df = df[df["solver"] == "ClassicalGurobiSolver"][["instance", "cost"]].dropna()
    gurobi_costs = dict(zip(gurobi_df["instance"], gurobi_df["cost"]))
    
    random_df = df[df["solver"] == "ClassicalRandomSearch"][["instance", "cost"]].dropna()
    random_costs = dict(zip(random_df["instance"], random_df["cost"]))
    
    common_instances = set(gurobi_costs.keys()) & set(random_costs.keys())
    
    evaluation_solvers = [s for s in df["solver"].unique() 
                         if s not in ["ClassicalGurobiSolver", "ClassicalRandomSearch"]
                         and s in SOLVER_WHITELIST]
    
    raar_data = []
    for solver in evaluation_solvers:
        solver_df = df[df["solver"] == solver]
        for inst in common_instances:
            inst_rows = solver_df[solver_df["instance"] == inst]
            if len(inst_rows) == 0:
                continue
            row = inst_rows.iloc[0]
            solver_cost = row["cost"]
            
            if pd.isna(solver_cost):
                continue
                
            gurobi_cost = gurobi_costs[inst]
            random_cost = random_costs[inst]
            
            if random_cost == gurobi_cost:
                continue
            
            raar = (random_cost - solver_cost) / (random_cost - gurobi_cost)
            
            raar_data.append({
                "instance": inst,
                "solver": solver,
                "raar": raar,
                "dimension": row.get("dimension", np.nan)
            })
    
    raar_df = pd.DataFrame(raar_data)
    
    if len(raar_df) == 0:
        print("No valid RAAR data to plot.")
        return
    
    raar_df["solver_label"] = raar_df["solver"].map(SOLVER_ORDER)
    
    plt.figure(figsize=(8, 5))
    ax = sns.boxplot(
        data=raar_df,
        x="solver_label",
        y="raar",
        order=[SOLVER_ORDER[s] for s in evaluation_solvers if SOLVER_ORDER.get(s)],
        palette={SOLVER_ORDER.get(s, s): COLOR_MAP.get(s, "#888888") for s in evaluation_solvers},
        showfliers=True
    )
    
    ax.axhline(1.0, color="green", linestyle="--", alpha=0.7, label="Optimal (Gurobi)")
    ax.axhline(0.0, color="red", linestyle="--", alpha=0.7, label="Random baseline")
    
    ax.set_ylabel("Random Adjusted Approximation Ratio (RAAR)")
    ax.set_xlabel("")
    ax.set_title("Solver Performance: RAAR Comparison\n(1.0 = Optimal, 0.0 = Random)")
    plt.xticks(rotation=30, ha="right")
    ax.legend(loc="upper right")
    
    plt.tight_layout()
    
    folder_name = os.path.join(location, "raar_comparison")
    os.makedirs(folder_name, exist_ok=True)
    plot_filename = f"raar_boxplot" + (output_name if output_name else "") + ".png"
    plt.savefig(os.path.join(folder_name, plot_filename), dpi=400)
    plt.close()
    
    stats_df = raar_df.groupby("solver")["raar"].agg(["mean", "std", "min", "max", "count"])
    stats_df = stats_df.reindex(evaluation_solvers)
    print(f"\n[plot_raar_comparison] RAAR Statistics:")
    print(stats_df.to_string())
    
    return raar_df


def plot_raar_by_dimension(filename: str, location: Path, output_name: str = None):
    path = location / filename
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")
    
    df = pd.read_csv(path)
    
    gurobi_df = df[df["solver"] == "ClassicalGurobiSolver"][["instance", "cost"]].dropna()
    gurobi_costs = dict(zip(gurobi_df["instance"], gurobi_df["cost"]))
    
    random_df = df[df["solver"] == "ClassicalRandomSearch"][["instance", "cost"]].dropna()
    random_costs = dict(zip(random_df["instance"], random_df["cost"]))
    
    common_instances = set(gurobi_costs.keys()) & set(random_costs.keys())
    
    evaluation_solvers = [s for s in df["solver"].unique() 
                         if s not in ["ClassicalGurobiSolver", "ClassicalRandomSearch"]
                         and s in SOLVER_WHITELIST]
    
    raar_data = []
    for solver in evaluation_solvers:
        solver_df = df[df["solver"] == solver]
        for inst in common_instances:
            inst_rows = solver_df[solver_df["instance"] == inst]
            if len(inst_rows) == 0:
                continue
            row = inst_rows.iloc[0]
            solver_cost = row["cost"]
            
            if pd.isna(solver_cost):
                continue
                
            gurobi_cost = gurobi_costs[inst]
            random_cost = random_costs[inst]
            
            if random_cost == gurobi_cost:
                continue
            
            raar = (random_cost - solver_cost) / (random_cost - gurobi_cost)
            dim = row.get("dimension", np.nan)
            
            raar_data.append({
                "instance": inst,
                "solver": solver,
                "raar": raar,
                "dimension": int(dim) if not pd.isna(dim) else np.nan
            })
    
    raar_df = pd.DataFrame(raar_data)
    
    if len(raar_df) == 0 or "dimension" not in raar_df.columns:
        print("No valid RAAR data to plot.")
        return
    
    raar_df = raar_df.dropna(subset=["dimension"])
    
    if len(raar_df) == 0:
        print("No valid RAAR data to plot.")
        return
    
    raar_df["solver_label"] = raar_df["solver"].map(SOLVER_ORDER)
    
    plt.figure(figsize=(10, 5))
    ax = sns.lineplot(
        data=raar_df,
        x="dimension",
        y="raar",
        hue="solver_label",
        hue_order=[SOLVER_ORDER[s] for s in evaluation_solvers if SOLVER_ORDER.get(s)],
        palette={SOLVER_ORDER.get(s, s): COLOR_MAP.get(s, "#888888") for s in evaluation_solvers},
        errorbar="sd",
        marker="o",
        markersize=6
    )
    
    ax.axhline(1.0, color="green", linestyle="--", alpha=0.5, label="Optimal (Gurobi)")
    ax.axhline(0.0, color="red", linestyle="--", alpha=0.5, label="Random baseline")
    
    ax.set_ylabel("Mean RAAR")
    ax.set_xlabel("Problem Dimension")
    ax.set_title("RAAR Scaling with Problem Size\n(1.0 = Optimal, 0.0 = Random)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    
    ax.legend(
        title="Solver",
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        frameon=True
    )
    
    plt.tight_layout()
    
    folder_name = os.path.join(location, "raar_comparison")
    os.makedirs(folder_name, exist_ok=True)
    plot_filename = f"raar_by_dimension" + (output_name if output_name else "") + ".png"
    plt.savefig(os.path.join(folder_name, plot_filename), dpi=400)
    plt.close()
    
    print(f"[plot_raar_by_dimension] Plotted solvers: {evaluation_solvers}")


def plot_raar_violin(filename: str, location: Path, output_name: str = None):
    path = location / filename
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")
    
    df = pd.read_csv(path)
    
    gurobi_df = df[df["solver"] == "ClassicalGurobiSolver"][["instance", "cost"]].dropna()
    gurobi_costs = dict(zip(gurobi_df["instance"], gurobi_df["cost"]))
    
    random_df = df[df["solver"] == "ClassicalRandomSearch"][["instance", "cost"]].dropna()
    random_costs = dict(zip(random_df["instance"], random_df["cost"]))
    
    common_instances = set(gurobi_costs.keys()) & set(random_costs.keys())
    
    evaluation_solvers = [s for s in df["solver"].unique() 
                         if s not in ["ClassicalGurobiSolver", "ClassicalRandomSearch"]
                         and s in SOLVER_WHITELIST]
    
    raar_data = []
    for solver in evaluation_solvers:
        solver_df = df[df["solver"] == solver]
        for inst in common_instances:
            inst_rows = solver_df[solver_df["instance"] == inst]
            if len(inst_rows) == 0:
                continue
            row = inst_rows.iloc[0]
            solver_cost = row["cost"]
            
            if pd.isna(solver_cost):
                continue
                
            gurobi_cost = gurobi_costs[inst]
            random_cost = random_costs[inst]
            
            if random_cost == gurobi_cost:
                continue
            
            raar = (random_cost - solver_cost) / (random_cost - gurobi_cost)
            
            raar_data.append({
                "solver": solver,
                "raar": raar
            })
    
    raar_df = pd.DataFrame(raar_data)
    
    if len(raar_df) == 0:
        print("No valid RAAR data to plot.")
        return
    
    raar_df["solver_label"] = raar_df["solver"].map(SOLVER_ORDER)
    
    plt.figure(figsize=(8, 6))
    ax = sns.violinplot(
        data=raar_df,
        x="solver_label",
        y="raar",
        order=[SOLVER_ORDER[s] for s in evaluation_solvers if SOLVER_ORDER.get(s)],
        palette={SOLVER_ORDER.get(s, s): COLOR_MAP.get(s, "#888888") for s in evaluation_solvers},
        inner="box",
        cut=0
    )
    
    sns.stripplot(
        data=raar_df,
        x="solver_label",
        y="raar",
        order=[SOLVER_ORDER[s] for s in evaluation_solvers if SOLVER_ORDER.get(s)],
        color="black",
        alpha=0.4,
        jitter=True,
        size=4
    )
    
    ax.axhline(1.0, color="green", linestyle="--", alpha=0.7, label="Optimal (Gurobi)")
    ax.axhline(0.0, color="red", linestyle="--", alpha=0.7, label="Random baseline")
    
    ax.set_ylabel("Random Adjusted Approximation Ratio (RAAR)")
    ax.set_xlabel("")
    ax.set_title("RAAR Distribution (Violin Plot)\n(1.0 = Optimal, 0.0 = Random)")
    plt.xticks(rotation=30, ha="right")
    ax.legend(loc="upper right")
    
    plt.tight_layout()
    
    folder_name = os.path.join(location, "raar_comparison")
    os.makedirs(folder_name, exist_ok=True)
    plot_filename = f"raar_violin" + (output_name if output_name else "") + ".png"
    plt.savefig(os.path.join(folder_name, plot_filename), dpi=400)
    plt.close()
    
    print(f"[plot_raar_violin] RAAR Statistics:")
    print(raar_df.groupby("solver_label")["raar"].describe().round(3).to_string())


def plot_raar_vs_instance_index(filename: str, location: Path, output_name: str = None, raar_df: pd.DataFrame = None):
    path = location / filename
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")
    
    if raar_df is None or len(raar_df) == 0:
        print("No RAAR data provided for plotting.")
        return
    
    df = pd.read_csv(path)
    
    instance_order = (
        df[["instance", "dimension"]]
        .drop_duplicates()
        .sort_values("dimension")
        .reset_index(drop=True)
    )
    
    instances = instance_order["instance"].tolist()
    instance_to_x = {inst: idx for idx, inst in enumerate(instances)}
    
    raar_df = raar_df.copy()
    raar_df["x"] = raar_df["instance"].map(instance_to_x)
    raar_df = raar_df.dropna(subset=["x"])
    
    solvers = sorted(raar_df["solver"].unique())
    n_instances = len(instances)
    
    print(f"[plot_raar_vs_instance_index] Plotted solvers: {solvers}")
    x = np.arange(n_instances)
    
    Y = {solver: np.full(n_instances, np.nan) for solver in solvers}
    
    for _, row in raar_df.iterrows():
        inst = row.get("instance")
        solver = row.get("solver")
        
        if inst not in instance_to_x:
            continue
        if solver not in Y:
            continue
        
        xi = instance_to_x[inst]
        val = row.get("raar", np.nan)
        
        if not pd.isna(val):
            Y[solver][xi] = float(val)
    
    marker_cycle = ["o", "s", "^", "D", "P", "X", "v", "<", ">", "*", "h", "8"]
    marker_map = {solver: marker_cycle[i % len(marker_cycle)] for i, solver in enumerate(solvers)}
    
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
        y_min = min(-0.5, np.min(all_valid_vals) * 0.98)
        y_max = max(1.5, np.max(all_valid_vals) * 1.05)
    else:
        y_min, y_max = -0.5, 1.5
    
    ax.axhline(1.0, linestyle="--", linewidth=1.2, alpha=0.7, color="green", label="Optimal")
    ax.axhline(0.0, linestyle="--", linewidth=1.2, alpha=0.7, color="red", label="Random")
    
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
    
    ax.set_xlabel("Instance index (sorted by dimension)")
    ax.set_ylabel("RAAR")
    ax.set_title("GTSP Solver Comparison — RAAR by Instance")
    ax.grid(True, alpha=0.25)
    ax.set_ylim(y_min, y_max)
    
    ax.legend(
        title="Solver",
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        frameon=True,
    )
    
    plt.tight_layout()
    os.makedirs(location, exist_ok=True)
    folder_name = os.path.join(location, f"raar_vs_instance_index")
    os.makedirs(folder_name, exist_ok=True)
    plot_filename = f"fig_raar_vs_instance" + (output_name if output_name else "") + ".png"
    plt.savefig(os.path.join(folder_name, plot_filename), dpi=400)
    plt.close()


def plot_raar_instance_dimension_scatter(filename: str, location: Path, output_name: str = None, raar_df: pd.DataFrame = None):
    path = location / filename
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")
    
    if raar_df is None or len(raar_df) == 0:
        print("No RAAR data provided for plotting.")
        return
    
    raar_df = raar_df.dropna(subset=["dimension", "raar"])
    
    if len(raar_df) == 0:
        print("No valid RAAR data to plot.")
        return
    
    raar_df = raar_df.copy()
    raar_df["solver_label"] = raar_df["solver"].map(SOLVER_ORDER)
    
    plt.figure(figsize=(10, 6))
    ax = sns.scatterplot(
        data=raar_df,
        x="dimension",
        y="raar",
        hue="solver_label",
        hue_order=[SOLVER_ORDER[s] for s in sorted(raar_df["solver"].unique()) if SOLVER_ORDER.get(s)],
        palette={SOLVER_ORDER.get(s, s): COLOR_MAP.get(s, "#888888") for s in raar_df["solver"].unique()},
        alpha=0.6,
        s=50,
        edgecolor="black",
        linewidth=0.3
    )
    
    ax.axhline(1.0, color="green", linestyle="--", alpha=0.7, label="Optimal (Gurobi)")
    ax.axhline(0.0, color="red", linestyle="--", alpha=0.7, label="Random baseline")
    
    ax.set_ylabel("RAAR")
    ax.set_xlabel("Instance Dimension")
    ax.set_title("Instance Dimension vs RAAR\n(1.0 = Optimal, 0.0 = Random)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    
    ax.legend(
        title="Solver",
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        frameon=True
    )
    
    plt.tight_layout()
    
    folder_name = os.path.join(location, "raar_comparison")
    os.makedirs(folder_name, exist_ok=True)
    plot_filename = f"raar_instance_dimension_scatter" + (output_name if output_name else "") + ".png"
    plt.savefig(os.path.join(folder_name, plot_filename), dpi=400)
    plt.close()
    
    print(f"[plot_raar_instance_dimension_scatter] Plotted solvers: {sorted(raar_df['solver'].unique())}")


if __name__ == "__main__":

    MERGED_DIR = Path(__file__).parent.parent.parent / "MERGED_PLOTS_NEW"

    for csv_file in MERGED_DIR.glob("merged_*.csv"):
        print(f"\n{'=' * 60}")
        print(f"Generating RAAR plots for: {csv_file.name}")
        print('=' * 60)

        output_suffix = "_" + csv_file.stem.replace("merged_", "")

        try:
            df = pd.read_csv(csv_file)

            gurobi_df = df[df["solver"] == "ClassicalGurobiSolver"][["instance", "cost"]].dropna()
            gurobi_costs = dict(zip(gurobi_df["instance"], gurobi_df["cost"]))

            random_df = df[df["solver"] == "ClassicalRandomSearch"][["instance", "cost"]].dropna()
            random_costs = dict(zip(random_df["instance"], random_df["cost"]))

            common_instances = set(gurobi_costs.keys()) & set(random_costs.keys())

            evaluation_solvers = [s for s in df["solver"].unique()
                                  if s not in ["ClassicalGurobiSolver", "ClassicalRandomSearch"]
                                  and s in SOLVER_WHITELIST]

            raar_data = []
            for solver in evaluation_solvers:
                solver_df = df[df["solver"] == solver]
                for inst in common_instances:
                    inst_rows = solver_df[solver_df["instance"] == inst]
                    if len(inst_rows) == 0:
                        continue
                    row = inst_rows.iloc[0]
                    solver_cost = row["cost"]

                    if pd.isna(solver_cost):
                        continue

                    gurobi_cost = gurobi_costs[inst]
                    random_cost = random_costs[inst]

                    if random_cost == gurobi_cost:
                        continue

                    raar = (random_cost - solver_cost) / (random_cost - gurobi_cost)

                    raar_data.append({
                        "instance": inst,
                        "solver": solver,
                        "raar": raar,
                        "dimension": row.get("dimension", np.nan)
                    })

            raar_df = pd.DataFrame(raar_data)

            plot_normalized_cost_boxplot(csv_file.name, MERGED_DIR, output_suffix, metric="raar", raar_df=raar_df)
            plot_scaling_behavior(csv_file.name, MERGED_DIR, output_suffix, metric="raar", raar_df=raar_df)
            plot_normalized_cost_bar_chart(csv_file.name, MERGED_DIR, output_suffix, metric="raar", raar_df=raar_df)
            plot_normalized_costs_by_dimension_boxplot(csv_file.name, MERGED_DIR, output_suffix, metric="raar",
                                                       raar_df=raar_df)
            plot_raar_vs_instance_index(csv_file.name, MERGED_DIR, output_suffix, raar_df=raar_df)

            plot_raar_comparison(csv_file.name, MERGED_DIR, output_suffix)
            plot_raar_by_dimension(csv_file.name, MERGED_DIR, output_suffix)
            plot_raar_violin(csv_file.name, MERGED_DIR, output_suffix)
            plot_raar_instance_dimension_scatter(csv_file.name, MERGED_DIR, output_suffix, raar_df=raar_df)
        except Exception as e:
            print(f"Error generating RAAR plots for {csv_file.name}: {e}")
            import traceback

            traceback.print_exc()