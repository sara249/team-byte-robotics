import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_BASE_CSV = _REPO_ROOT / "results" / "all_experiments.csv"


def _inst_stem(name: str) -> str:
    return Path(name).stem


def _raar_samples_from_dist(dist: list, rc: float, gc: float) -> List[float]:
    """Expand a sample_distribution into one RAAR value per shot."""
    values = []
    for s in dist:
        raar = (rc - s["tour_cost"]) / (rc - gc)
        values.extend([raar] * int(s["count"]))
    return values


def _dist_from_cqaoa_json(json_path: Path) -> Optional[list]:
    data = json.loads(json_path.read_text())
    return data.get("best", {}).get("sample_distribution") or None


def _dist_from_qubo_dist_json(json_path: Path) -> Optional[list]:
    if not json_path.exists():
        return None
    data = json.loads(json_path.read_text())
    # new format: {"distribution": [...], "num_reads": ..., ...}
    # old format: flat list
    if isinstance(data, dict):
        return data.get("distribution") or None
    return data or None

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


def plot_distribution_raar(
    run_csv_path: str,
    raw_dist_dir: Path,
    output_dir: Path,
    experiment_group: str = "Preprocess_3_5_Nodes",
) -> None:
    """Plot distribution-based RAAR for CQAOA, QUBO, and GLNS as boxplots per instance.

    RAAR = (random_cost - solver_cost) / (random_cost - f*)
      - f*           : best known cost = min(Gurobi, all solver costs in run CSV)
      - random_cost  : mean of ClassicalRandomSearch reps
      - GLNS         : one RAAR value per rep (5 reps → box)
      - CQAOA/QUBO   : one RAAR value per shot in sample_distribution → box

    Baselines loaded from hardcoded results/all_experiments.csv.
    """
    raw_dist_dir = Path(raw_dist_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Baselines ---
    base_df = pd.read_csv(_BASE_CSV)
    base_df = base_df[base_df["experiment_group"] == experiment_group]
    base_df = base_df[base_df["valid"].astype(str).str.lower() == "true"]
    base_df["inst_stem"] = base_df["instance"].apply(_inst_stem)

    random_mean = (
        base_df[base_df["solver"] == "ClassicalRandomSearch"]
        .groupby("inst_stem")["cost"].mean()
    )
    gurobi_min = (
        base_df[base_df["solver"] == "ClassicalGurobiSolver"]
        .groupby("inst_stem")["cost"].min()
    )
    glns_costs_by_inst = (
        base_df[base_df["solver"] == "ClassicalGLNS"]
        .groupby("inst_stem")["cost"].apply(list)
    )

    # --- Run CSV: deduplicate (keep last per instance/solver/rep) ---
    run_df = pd.read_csv(run_csv_path)
    run_df = run_df[run_df["experiment_group"] == experiment_group]
    run_df = run_df[~run_df["solver"].str.contains("_NN2C", na=False)]
    run_df["inst_stem"] = run_df["instance"].apply(_inst_stem)
    run_df = run_df.drop_duplicates(subset=["inst_stem", "solver", "repetition"], keep="last")

    inst_clusters = (
        run_df[["inst_stem", "clusters"]].drop_duplicates()
        .set_index("inst_stem")["clusters"]
    )

    # f* = min(Gurobi, best cost across all run CSV solvers) per instance
    run_best = run_df[run_df["valid"].astype(str).str.lower() == "true"].groupby("inst_stem")["cost"].min()

    common = sorted(
        set(random_mean.index) & set(gurobi_min.index) & set(glns_costs_by_inst.index),
        key=lambda i: (inst_clusters.get(i, 0), i),
    )
    if not common:
        print(f"[plot_distribution_raar] No instances with all baselines for '{experiment_group}'")
        return

    # --- Build RAAR distributions per solver per instance ---
    glns_raar:  Dict[str, List[float]] = {}
    cqaoa_raar: Dict[str, List[float]] = {}
    qubo_raar:  Dict[str, List[float]] = {}

    for inst in common:
        rc = float(random_mean[inst])
        # f* is the best known cost across Gurobi AND any run solver
        gc = float(min(gurobi_min[inst], run_best.get(inst, gurobi_min[inst])))
        if rc == gc:
            continue

        # GLNS: one value per rep
        glns_raar[inst] = [(rc - c) / (rc - gc) for c in glns_costs_by_inst[inst]]

        # CQAOA: one value per shot, pooled across reps
        cqaoa_shots: List[float] = []
        for f in sorted(raw_dist_dir.glob(f"{inst}_CQAOASolver_rep*.cqaoa_result.json")):
            dist = _dist_from_cqaoa_json(f)
            if dist:
                cqaoa_shots.extend(_raar_samples_from_dist(dist, rc, gc))
        if cqaoa_shots:
            cqaoa_raar[inst] = cqaoa_shots

        # QUBO: one value per shot, pooled across reps
        qubo_shots: List[float] = []
        for f in sorted(raw_dist_dir.glob(f"{inst}_DirectGTSPQuboSolver_rep*.sample_distribution.json")):
            dist = _dist_from_qubo_dist_json(f)
            if dist:
                qubo_shots.extend(_raar_samples_from_dist(dist, rc, gc))
        if qubo_shots:
            qubo_raar[inst] = qubo_shots

    # --- Plot: three grouped boxplots per instance ---
    n = len(common)
    offsets = {"ClassicalGLNS": -0.25, "CQAOASolver": 0.0, "DirectGTSPQuboSolver": 0.25}
    width = 0.2

    fig, ax = plt.subplots(figsize=(max(10, n * 1.6), 5))

    def _draw_box(data_by_inst, solver_key, offset):
        positions = []
        data = []
        for i, inst in enumerate(common):
            vals = data_by_inst.get(inst)
            if vals:
                positions.append(i + offset)
                data.append(vals)
        if not data:
            return
        bp = ax.boxplot(
            data, positions=positions, widths=width, patch_artist=True,
            boxprops=dict(facecolor=COLOR_MAP[solver_key], alpha=0.75),
            medianprops=dict(color="black", linewidth=1.5),
            whiskerprops=dict(color=COLOR_MAP[solver_key]),
            capprops=dict(color=COLOR_MAP[solver_key]),
            flierprops=dict(marker="o", color=COLOR_MAP[solver_key], markersize=3, alpha=0.5),
            manage_ticks=False,
        )

    _draw_box(glns_raar,  "ClassicalGLNS",        offsets["ClassicalGLNS"])
    _draw_box(cqaoa_raar, "CQAOASolver",           offsets["CQAOASolver"])
    _draw_box(qubo_raar,  "DirectGTSPQuboSolver",  offsets["DirectGTSPQuboSolver"])

    ax.axhline(1.0, color="#2ECC71", linestyle="--", linewidth=1.4, alpha=0.65, label="Optimal (f*)")
    ax.axhline(0.0, color="#888888", linestyle="--", linewidth=1.4, alpha=0.65, label="Random baseline")

    # Dimension group separators
    prev_k = None
    for i, inst in enumerate(common):
        k = inst_clusters.get(inst, 0)
        if prev_k is not None and k != prev_k:
            ax.axvline(i - 0.5, color="gray", linestyle=":", linewidth=0.8, alpha=0.5)
        prev_k = k

    inst_labels = [f"{i}\n(K={inst_clusters.get(i, '?')})" for i in common]
    ax.set_xticks(np.arange(n))
    ax.set_xticklabels(inst_labels, rotation=30, ha="right", fontsize=8)
    ax.set_xlabel("Instance  (sorted by number of clusters K →)")
    ax.set_ylabel("RAAR")
    ax.set_title(f"Distribution-based RAAR — {experiment_group}")

    legend_handles = [
        mpatches.Patch(facecolor=COLOR_MAP["ClassicalGLNS"],       alpha=0.75, label=SOLVER_ORDER["ClassicalGLNS"]),
        mpatches.Patch(facecolor=COLOR_MAP["CQAOASolver"],          alpha=0.75, label=SOLVER_ORDER["CQAOASolver"]),
        mpatches.Patch(facecolor=COLOR_MAP["DirectGTSPQuboSolver"], alpha=0.75, label=SOLVER_ORDER["DirectGTSPQuboSolver"]),
    ]
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=legend_handles + handles, bbox_to_anchor=(1.02, 1),
              loc="upper left", frameon=True)

    plt.tight_layout()
    out_path = output_dir / f"raar_distribution_{experiment_group}.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    csv_path = Path(__file__).parent.parent.parent / "results" / "all_experiments.csv"
    output_dir = Path(__file__).parent.parent.parent / "PLOTS_SIMPLE"
    plot_all(str(csv_path), output_dir)
    print(f"Plots saved to {output_dir}")

    raar_output_dir = Path(__file__).parent.parent.parent / "plots" / "raar_quantum_solvers"
    plot_raar_quantum_solvers(str(csv_path), raar_output_dir)