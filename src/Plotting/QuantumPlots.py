import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import MaxNLocator

sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

SOLVER_ORDER = {
    "ClassicalRandomSearch": "Random",
    "ClassicalGurobiSolver": "Gurobi",
    "DirectGTSPQAOASolver": "QAOA-GTSP",
    "DirectGTSPQuboSolver": "QUBO",
    "QAOAGTSPSolver": "QAOA",
    "CQAOASolver": "CQAOA",
    "ClassicalGLNS": "GLNS",
}
SOLVER_LABEL_ORDER = [SOLVER_ORDER[s] for s in SOLVER_ORDER]

COLOR_MAP = {
    "ClassicalRandomSearch": "#888888",
    "ClassicalGurobiSolver": "#2ECC71",
    "DirectGTSPQAOASolver": "#3498DB",
    "DirectGTSPQuboSolver": "#E74C3C",
    "QAOAGTSPSolver": "#9B59B6",
    "CQAOASolver": "#F39C12",
    "ClassicalGLNS": "#1ABC9C",
}

SOLVER_WHITELIST = list(SOLVER_ORDER.keys())


def solver_label(solver: str) -> str:
    return SOLVER_ORDER.get(solver, solver)


def _raar_from_df(df: pd.DataFrame):
    gurobi_costs = dict(zip(
        df[df["solver"] == "ClassicalGurobiSolver"]["instance"],
        df[df["solver"] == "ClassicalGurobiSolver"]["cost"]
    ))
    random_costs = dict(zip(
        df[df["solver"] == "ClassicalRandomSearch"]["instance"],
        df[df["solver"] == "ClassicalRandomSearch"]["cost"]
    ))
    common = set(gurobi_costs.keys()) & set(random_costs.keys())
    
    eval_solvers = [s for s in df["solver"].unique() 
                    if s not in ["ClassicalGurobiSolver", "ClassicalRandomSearch"] 
                    and s in SOLVER_WHITELIST]
    
    raar_data = []
    for solver in eval_solvers:
        for inst in common:
            sdf = df[(df["solver"] == solver) & (df["instance"] == inst)]
            if len(sdf) == 0:
                continue
            cost = sdf.iloc[0]["cost"]
            if pd.isna(cost):
                continue
            gc, rc = gurobi_costs[inst], random_costs[inst]
            if pd.isna(gc) or pd.isna(rc) or rc == gc:
                continue
            raar_data.append({
                "instance": inst,
                "solver": solver,
                "raar": (rc - cost) / (rc - gc),
                "dimension": sdf.iloc[0].get("dimension", np.nan)
            })
    return pd.DataFrame(raar_data)


def plot_all(csv_path: str, output_dir: Path):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    df = df[df["solver"].isin(SOLVER_WHITELIST)]
    
    raar_df = _raar_from_df(df)
    
    solvers = sorted(df["solver"].unique())
    print(f"[plot_all] Solvers: {solvers}")
    
    _plot_normalized_costs(df, output_dir, solvers)
    _plot_runtime(df, output_dir, solvers)
    _plot_boxplot(df, output_dir)
    _plot_scaling(df, output_dir)
    
    if len(raar_df) > 0:
        _plot_raar_boxplot(raar_df, output_dir, solvers)
        _plot_raar_scaling(raar_df, output_dir)


def _plot_normalized_costs(df: pd.DataFrame, output_dir: Path, solvers: list):
    if "normalized_cost" not in df.columns:
        if "cost" in df.columns and "lower_bound" in df.columns:
            df["normalized_cost"] = df["cost"] / df["lower_bound"]
        else:
            return
    
    df = df[df["valid"] == True]
    
    inst_order = df[["instance", "dimension"]].drop_duplicates().sort_values("dimension")["instance"].tolist()
    inst_to_idx = {i: idx for idx, i in enumerate(inst_order)}
    
    n = len(inst_order)
    Y = {s: np.full(n, np.nan) for s in solvers}
    
    for _, row in df.iterrows():
        if row["solver"] not in Y:
            continue
        idx = inst_to_idx.get(row["instance"])
        if idx is None:
            continue
        val = row.get("normalized_cost")
        if pd.notna(val):
            Y[row["solver"]][idx] = val
    
    plt.figure(figsize=(10, 5))
    for s in solvers:
        plt.plot(range(n), Y[s], label=solver_label(s), color=COLOR_MAP.get(s, "#888"), 
                 linewidth=2, marker="o", markersize=4)
    
    plt.axhline(1.0, color="gray", linestyle="--", alpha=0.7)
    plt.xlabel("Instance")
    plt.ylabel("Cost / Lower Bound")
    plt.title("Normalized Cost by Instance")
    plt.legend(bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    plt.savefig(output_dir / "normalized_costs.png", dpi=400)
    plt.close()


def _plot_runtime(df: pd.DataFrame, output_dir: Path, solvers: list):
    df = df[df["valid"] == True]
    
    stats = df.groupby("solver").agg({
        "classical_time": "mean",
        "quantum_time": "mean"
    }).reindex(solvers).fillna(0)
    
    plt.figure(figsize=(8, 4))
    x = np.arange(len(solvers))
    plt.bar(x, stats["classical_time"], label="Classical", color=[COLOR_MAP.get(s, "#888") for s in solvers])
    plt.bar(x, stats["quantum_time"], bottom=stats["classical_time"], label="Quantum", 
            color=[COLOR_MAP.get(s, "#888") for s in solvers], hatch="///", alpha=0.7)
    plt.xticks(x, [solver_label(s) for s in solvers], rotation=30, ha="right")
    plt.ylabel("Average time (s)")
    plt.title("Average Runtime")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "runtime.png", dpi=400)
    plt.close()


def _plot_boxplot(df: pd.DataFrame, output_dir: Path):
    if "normalized_cost" not in df.columns:
        if "cost" in df.columns and "lower_bound" in df.columns:
            df = df.copy()
            df["normalized_cost"] = df["cost"] / df["lower_bound"]
        else:
            return
    
    df = df[df["valid"] == True].copy()
    df["solver_label"] = df["solver"].map(SOLVER_ORDER)
    
    present_labels = df["solver_label"].unique()
    reverse_order = {v: k for k, v in SOLVER_ORDER.items()}
    label_palette = {k: COLOR_MAP[reverse_order[k]] for k in present_labels}
    
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=df, x="solver_label", y="normalized_cost", 
                order=present_labels, hue="solver_label", palette=label_palette, legend=False)
    plt.ylabel("Normalized Cost")
    plt.xlabel("")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "cost_boxplot.png", dpi=400)
    plt.close()


def _plot_raar_boxplot(raar_df: pd.DataFrame, output_dir: Path, solvers: list):
    raar_df = raar_df.copy()
    raar_df["solver_label"] = raar_df["solver"].map(SOLVER_ORDER)
    
    present_labels = raar_df["solver_label"].unique()
    reverse_order = {v: k for k, v in SOLVER_ORDER.items()}
    label_palette = {k: COLOR_MAP[reverse_order[k]] for k in present_labels}
    
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=raar_df, x="solver_label", y="raar", 
                order=present_labels, hue="solver_label", palette=label_palette, legend=False)
    plt.axhline(1.0, color="green", linestyle="--", alpha=0.7, label="Optimal")
    plt.axhline(0.0, color="red", linestyle="--", alpha=0.7, label="Random")
    plt.ylabel("RAAR")
    plt.xlabel("")
    plt.xticks(rotation=30, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "raar_boxplot.png", dpi=400)
    plt.close()


def _plot_scaling(df: pd.DataFrame, output_dir: Path):
    if "normalized_cost" not in df.columns:
        if "cost" in df.columns and "lower_bound" in df.columns:
            df = df.copy()
            df["normalized_cost"] = df["cost"] / df["lower_bound"]
        else:
            return
    
    df = df[df["valid"] == True].copy()
    df["solver_label"] = df["solver"].map(SOLVER_ORDER)
    
    present_labels = df["solver_label"].unique()
    reverse_order = {v: k for k, v in SOLVER_ORDER.items()}
    label_palette = {k: COLOR_MAP[reverse_order[k]] for k in present_labels}
    
    plt.figure(figsize=(8, 4))
    sns.lineplot(data=df, x="dimension", y="normalized_cost", hue="solver_label",
                 hue_order=present_labels, palette=label_palette, errorbar="sd", marker="o")
    plt.xlabel("Dimension")
    plt.ylabel("Mean Normalized Cost")
    plt.legend(bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    plt.savefig(output_dir / "scaling.png", dpi=400)
    plt.close()


def _plot_raar_scaling(raar_df: pd.DataFrame, output_dir: Path):
    raar_df = raar_df.copy()
    raar_df["solver_label"] = raar_df["solver"].map(SOLVER_ORDER)
    
    present_labels = raar_df["solver_label"].unique()
    reverse_order = {v: k for k, v in SOLVER_ORDER.items()}
    label_palette = {k: COLOR_MAP[reverse_order[k]] for k in present_labels}
    
    plt.figure(figsize=(8, 4))
    sns.lineplot(data=raar_df, x="dimension", y="raar", hue="solver_label",
                 hue_order=present_labels, palette=label_palette, errorbar="sd", marker="o")
    plt.axhline(1.0, color="green", linestyle="--", alpha=0.5)
    plt.axhline(0.0, color="red", linestyle="--", alpha=0.5)
    plt.xlabel("Dimension")
    plt.ylabel("Mean RAAR")
    plt.legend(bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    plt.savefig(output_dir / "raar_scaling.png", dpi=400)
    plt.close()


def _plot_raar_boxplot(raar_df: pd.DataFrame, output_dir: Path, solvers: list):
    raar_df = raar_df.copy()
    raar_df["solver_label"] = raar_df["solver"].map(SOLVER_ORDER)
    
    label_palette = {SOLVER_ORDER[s]: COLOR_MAP[s] for s in SOLVER_ORDER if s in raar_df["solver"].values}
    
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=raar_df, x="solver_label", y="raar", 
                order=SOLVER_LABEL_ORDER, hue="solver_label", palette=label_palette, legend=False)
    plt.axhline(1.0, color="green", linestyle="--", alpha=0.7, label="Optimal")
    plt.axhline(0.0, color="red", linestyle="--", alpha=0.7, label="Random")
    plt.ylabel("RAAR")
    plt.xlabel("")
    plt.xticks(rotation=30, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "raar_boxplot.png", dpi=400)
    plt.close()


def _plot_raar_scaling(raar_df: pd.DataFrame, output_dir: Path):
    raar_df = raar_df.copy()
    raar_df["solver_label"] = raar_df["solver"].map(SOLVER_ORDER)
    
    present_labels = raar_df["solver_label"].unique()
    reverse_order = {v: k for k, v in SOLVER_ORDER.items()}
    label_palette = {k: COLOR_MAP[reverse_order[k]] for k in present_labels}
    
    plt.figure(figsize=(8, 4))
    sns.lineplot(data=raar_df, x="dimension", y="raar", hue="solver_label",
                 hue_order=present_labels, palette=label_palette, errorbar="sd", marker="o")
    plt.axhline(1.0, color="green", linestyle="--", alpha=0.5)
    plt.axhline(0.0, color="red", linestyle="--", alpha=0.5)
    plt.xlabel("Dimension")
    plt.ylabel("Mean RAAR")
    plt.legend(bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    plt.savefig(output_dir / "raar_scaling.png", dpi=400)
    plt.close()


if __name__ == "__main__":
    csv_path = Path(__file__).parent.parent.parent / "results" / "all_experiments.csv"
    output_dir = Path(__file__).parent.parent.parent / "PLOTS_SIMPLE"
    plot_all(str(csv_path), output_dir)
    print(f"Plots saved to {output_dir}")