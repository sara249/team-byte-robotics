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

SOLVERS_TO_PLOT = ["QAOAGTSPSolver", "DirectGTSPQuboSolver", "ClassicalGLNS"]
SOLVER_LABELS = {
    "QAOAGTSPSolver": "C-QAOA",
    "DirectGTSPQuboSolver": "Q-GTSP",
    "ClassicalGLNS": "GLNS",
}

#print("SOLVER_ORDER keys:", SOLVER_ORDER.keys())


def solver_label(solver: str) -> str:
    return SOLVER_ORDER.get(solver, solver)


def _raar_from_df_by_group(df: pd.DataFrame, experiment_group: str):
    group_df = df[df["experiment_group"] == experiment_group]
    gurobi_costs = dict(zip(
        group_df[group_df["solver"] == "ClassicalGurobiSolver"]["instance"],
        group_df[group_df["solver"] == "ClassicalGurobiSolver"]["cost"]
    ))
    random_costs = dict(zip(
        group_df[group_df["solver"] == "ClassicalRandomSearch"]["instance"],
        group_df[group_df["solver"] == "ClassicalRandomSearch"]["cost"]
    ))
    common = set(gurobi_costs.keys()) & set(random_costs.keys())
    
    eval_solvers = SOLVERS_TO_PLOT
    
    raar_data = []
    for solver in eval_solvers:
        for inst in common:
            sdf = group_df[(group_df["solver"] == solver) & (group_df["instance"] == inst)]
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
    
    print(f"DEBUG: After whitelist filter, df has {len(df)} rows")
    print(f"DEBUG: Unique solvers in df: {df['solver'].unique().tolist()}")
    
    experiment_groups = df["experiment_group"].unique()
    print(f"[plot_all] Experiment groups: {experiment_groups}")
    
    for group in experiment_groups:
        group_output_dir = output_dir / group
        os.makedirs(group_output_dir, exist_ok=True)
        
        group_df = df[df["experiment_group"] == group]
        print(f"DEBUG: For group '{group}', group_df has {len(group_df)} rows, solvers: {group_df['solver'].unique().tolist()}")
        
        raar_df = _raar_from_df_by_group(df, group)
        print(f"DEBUG: raar_df has {len(raar_df)} rows")
        print(f"DEBUG: raar_df solvers: {raar_df['solver'].unique().tolist() if len(raar_df) > 0 else 'empty'}")
        
        if len(raar_df) > 0:
            _plot_raar_boxplot(raar_df, group_output_dir, group)
            _plot_raar_scaling(raar_df, group_output_dir, group)
            _plot_raar_by_instance(raar_df, group_output_dir, group)


def _plot_raar_boxplot(raar_df: pd.DataFrame, output_dir: Path, group_name: str):
    raar_df = raar_df.copy()
    raar_df["solver_label"] = raar_df["solver"].map(SOLVER_LABELS)
    
    solver_order = ["C-QAOA", "Q-GTSP", "GLNS"]
    label_palette = {k: COLOR_MAP[k] for k in SOLVERS_TO_PLOT}
    label_palette = {solver_order[i]: list(label_palette.values())[i] for i in range(len(solver_order))}
    
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=raar_df, x="solver_label", y="raar", 
                order=solver_order, hue="solver_label", palette=label_palette, legend=False)
    plt.axhline(1.0, color="green", linestyle="--", alpha=0.7, label="Optimal")
    plt.axhline(0.0, color="red", linestyle="--", alpha=0.7, label="Random")
    plt.ylabel("RAAR")
    plt.xlabel("")
    plt.xticks(rotation=30, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "raar_boxplot.png", dpi=400)
    plt.close()


def _plot_raar_scaling(raar_df: pd.DataFrame, output_dir: Path, group_name: str):
    raar_df = raar_df.copy()
    raar_df["solver_label"] = raar_df["solver"].map(SOLVER_LABELS)
    
    solver_order = ["C-QAOA", "Q-GTSP", "GLNS"]
    label_palette = {k: COLOR_MAP[k] for k in SOLVERS_TO_PLOT}
    label_palette = {solver_order[i]: list(label_palette.values())[i] for i in range(len(solver_order))}
    
    plt.figure(figsize=(8, 4))
    sns.lineplot(data=raar_df, x="dimension", y="raar", hue="solver_label",
                 hue_order=solver_order, palette=label_palette, errorbar="sd", marker="o")
    plt.axhline(1.0, color="green", linestyle="--", alpha=0.5)
    plt.axhline(0.0, color="red", linestyle="--", alpha=0.5)
    plt.xlabel("Dimension")
    plt.ylabel("Mean RAAR")
    plt.legend(bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    plt.savefig(output_dir / "raar_scaling.png", dpi=400)
    plt.close()


def _plot_raar_by_instance(raar_df: pd.DataFrame, output_dir: Path, group_name: str):
    raar_df = raar_df.copy()
    raar_df["solver_label"] = raar_df["solver"].map(SOLVER_LABELS)
    
    inst_order = raar_df[["instance", "dimension"]].drop_duplicates().sort_values("dimension")["instance"].tolist()
    inst_to_idx = {i: idx for idx, i in enumerate(inst_order)}
    
    n = len(inst_order)
    solvers = SOLVERS_TO_PLOT
    Y = {s: np.full(n, np.nan) for s in solvers}
    
    for _, row in raar_df.iterrows():
        if row["solver"] not in Y:
            continue
        idx = inst_to_idx.get(row["instance"])
        if idx is None:
            continue
        val = row.get("raar")
        if pd.notna(val):
            Y[row["solver"]][idx] = val
    
    plt.figure(figsize=(10, 5))
    for s in solvers:
        plt.plot(range(n), Y[s], label=SOLVER_LABELS[s], color=COLOR_MAP.get(s, "#888"), 
                 linewidth=2, marker="o", markersize=4)
    
    plt.axhline(1.0, color="green", linestyle="--", alpha=0.5, label="Optimal")
    plt.axhline(0.0, color="red", linestyle="--", alpha=0.5, label="Random")
    plt.xlabel("Instance")
    plt.ylabel("RAAR")
    plt.title("RAAR by Instance")
    plt.legend(bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    plt.savefig(output_dir / "raar_by_instance.png", dpi=400)
    plt.close()


def plot_raar_quantum_solvers(csv_path: str, output_dir: Path):
    """Plot RAAR for DirectGTSPQuboSolver and QAOAGTSPSolver, one plot per experiment group.

    RAAR = (RandomCost - SolverCost) / (RandomCost - GuroboCost)
    X axis: instances sorted by dimension (ascending).
    Y axis: RAAR (0 = random, 1 = optimal).
    Saves one PNG per experiment group into output_dir.
    """
    df = pd.read_csv(csv_path)
    df = df[df["valid"].astype(str).str.lower() == "true"]

    label_palette = {
        SOLVER_LABELS["DirectGTSPQuboSolver"]: COLOR_MAP["DirectGTSPQuboSolver"],
        SOLVER_LABELS["QAOAGTSPSolver"]: COLOR_MAP["QAOAGTSPSolver"],
    }
    target_solvers = ["DirectGTSPQuboSolver", "QAOAGTSPSolver"]

    output_dir.mkdir(parents=True, exist_ok=True)

    for group in sorted(df["experiment_group"].unique()):
        group_df = df[df["experiment_group"] == group]

        # Average cost per (solver, instance, dimension) across repetitions within this group
        avg = (
            group_df.groupby(["solver", "instance", "dimension"])["cost"]
            .mean()
            .reset_index()
        )

        random_costs = (
            avg[avg["solver"] == "ClassicalRandomSearch"][["instance", "cost"]]
            .rename(columns={"cost": "random_cost"})
        )
        gurobi_costs = (
            avg[avg["solver"] == "ClassicalGurobiSolver"][["instance", "cost"]]
            .rename(columns={"cost": "gurobi_cost"})
        )

        pieces = []
        for solver in target_solvers:
            sdf = avg[avg["solver"] == solver][["instance", "dimension", "cost"]].copy()
            sdf = sdf.merge(random_costs, on="instance").merge(gurobi_costs, on="instance")
            sdf = sdf[sdf["random_cost"] != sdf["gurobi_cost"]]
            sdf["raar"] = (sdf["random_cost"] - sdf["cost"]) / (sdf["random_cost"] - sdf["gurobi_cost"])
            sdf["solver_label"] = SOLVER_LABELS.get(solver, solver)
            pieces.append(sdf)

        if not pieces or all(p.empty for p in pieces):
            print(f"[plot_raar_quantum_solvers] No data for group '{group}', skipping.")
            continue

        raar_df = pd.concat(pieces, ignore_index=True)

        inst_order = (
            raar_df[["instance", "dimension"]].drop_duplicates()
            .sort_values(["dimension", "instance"])["instance"]
            .tolist()
        )
        inst_idx = {inst: i for i, inst in enumerate(inst_order)}
        raar_df["x"] = raar_df["instance"].map(inst_idx)

        _, ax = plt.subplots(figsize=(max(10, len(inst_order) * 0.6), 5))

        sns.lineplot(
            data=raar_df, x="x", y="raar", hue="solver_label",
            hue_order=[SOLVER_LABELS["QAOAGTSPSolver"], SOLVER_LABELS["DirectGTSPQuboSolver"]],
            palette=label_palette, marker="o", markersize=7, linewidth=2, ax=ax,
        )

        ax.axhline(1.0, color="#2ECC71", linestyle="--", alpha=0.65, linewidth=1.4, label="Optimal (Gurobi)")
        ax.axhline(0.0, color="#888888", linestyle="--", alpha=0.65, linewidth=1.4, label="Random baseline")

        ax.set_xticks(range(len(inst_order)))
        ax.set_xticklabels(inst_order, rotation=45, ha="right", fontsize=8)
        ax.set_xlabel("Instance  (sorted by dimension →)")
        ax.set_ylabel("RAAR")
        ax.set_title(f"RAAR by Instance — {group}")

        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)

        plt.tight_layout()
        out_path = output_dir / f"raar_quantum_solvers_{group}.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"Saved RAAR plot to {out_path}")


if __name__ == "__main__":
    csv_path = Path(__file__).parent.parent.parent / "results" / "all_experiments.csv"
    output_dir = Path(__file__).parent.parent.parent / "PLOTS_SIMPLE"
    plot_all(str(csv_path), output_dir)
    print(f"Plots saved to {output_dir}")

    raar_output_dir = Path(__file__).parent.parent.parent / "plots" / "raar_quantum_solvers"
    plot_raar_quantum_solvers(str(csv_path), raar_output_dir)