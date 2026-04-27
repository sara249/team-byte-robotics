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
    "ClassicalRandomSearch_Best": "Random (Best)",
    "ClassicalRandomSearch_Average": "Random (Avg)",
    "ClassicalGurobiSolver": "Gurobi",
    "DirectGTSPQAOASolver": "QAOA-GTSP",
    "DirectGTSPQuboSolver": "Q-GTSP",
    "QAOAGTSPSolver": "QAOA",
    "CQAOASolver": "C-QAOA",
    "ClassicalGLNS": "CGLNS",
}
SOLVER_LABEL_ORDER = [SOLVER_ORDER[s] for s in SOLVER_ORDER]

COLOR_MAP = {
    "ClassicalRandomSearch_Best": "#888888",
    "ClassicalRandomSearch_Average": "#BBBBBB",
    "ClassicalGurobiSolver": "#2ECC71",
    "DirectGTSPQAOASolver": "#3498DB",
    "DirectGTSPQuboSolver": "#E74C3C",
    "QAOAGTSPSolver": "#9B59B6",
    "CQAOASolver": "#F39C12",
    "ClassicalGLNS": "#1ABC9C",
}

SOLVER_WHITELIST = list(SOLVER_ORDER.keys())

QUANTUM_SOLVERS = {"CQAOASolver", "DirectGTSPQuboSolver"}


def _group_has_quantum_data(df: pd.DataFrame, group: str) -> bool:
    solvers = set(df[df["experiment_group"] == group]["solver"].unique())
    return bool(solvers & QUANTUM_SOLVERS)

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
    "ClassicalGLNS": "CGLNS",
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
        group_df[group_df["solver"] == "ClassicalRandomSearch_Best"]["instance"],
        group_df[group_df["solver"] == "ClassicalRandomSearch_Best"]["cost"]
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
            avg[avg["solver"] == "ClassicalRandomSearch_Best"][["instance", "cost"]]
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


import json
import numpy as np
import pandas as pd
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from pathlib import Path
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# File loaders
# ---------------------------------------------------------------------------

def _dist_from_cqaoa_json(path) -> dict:
    """Load CQAOA result JSON.

    Returns a dict with keys:
        "distribution"  : list of {"tour_cost": float, "count": int}
        "feasible_rate" : float  (fraction of shots that were valid tours)
        "total_shots"   : int
    Returns an empty dict on failure.
    """
    try:
        with open(path) as f:
            data = json.load(f)
        best = data.get("best", {})
        return {
            "distribution":  best.get("sample_distribution", []),
            "feasible_rate": best.get("feasible_rate", 0.0),
            "total_shots":   best.get("total_shots", 0),
        }
    except Exception as e:
        print(f"[_dist_from_cqaoa_json] Failed to load {path}: {e}")
        return {}


def _dist_from_qubo_dist_json(path) -> list:
    """Load QUBO sample distribution JSON.

    Returns the raw "distribution" list of {"tour_cost": float, "count": int}.
    Returns an empty list on failure.
    """
    try:
        with open(path) as f:
            data = json.load(f)
        return data.get("distribution", [])
    except Exception as e:
        print(f"[_dist_from_qubo_dist_json] Failed to load {path}: {e}")
        return []


# ---------------------------------------------------------------------------
# Expected-cost helpers
# ---------------------------------------------------------------------------

def _expected_cost_from_dist(dist: list) -> Optional[float]:
    """Probability-weighted mean tour cost from a list of
    {"tour_cost": float, "count": int} dicts.

    Returns None if the list is empty or total count is zero.
    """
    if not dist:
        return None
    total = sum(d["count"] for d in dist)
    if total == 0:
        return None
    return sum(d["tour_cost"] * (d["count"] / total) for d in dist)


MIN_FEASIBLE_SHOTS = 30  # reps with fewer feasible shots are too noisy to include in RAAR


def _expected_feasible_cost_cqaoa(cqaoa_data: dict) -> Optional[float]:
    """Expected tour cost over feasible shots only for one CQAOA rep.

    Infeasible shots (those with no valid tour) are excluded from the
    average.  Returns None if no feasible solutions were found or if the
    feasible shot count is below MIN_FEASIBLE_SHOTS (too noisy to trust).
    """
    dist          = cqaoa_data.get("distribution", [])
    feasible_rate = cqaoa_data.get("feasible_rate", 0.0)
    if not dist or feasible_rate == 0.0:
        return None
    feasible_count = sum(d["count"] for d in dist)
    if feasible_count < MIN_FEASIBLE_SHOTS:
        print(f"[plot_distribution_raar] Skipping rep: only {feasible_count} feasible shots "
              f"(threshold={MIN_FEASIBLE_SHOTS}).")
        return None
    return _expected_cost_from_dist(dist)


# ---------------------------------------------------------------------------
# RAAR computation
# ---------------------------------------------------------------------------

def _raar(expected_cost: float, rc: float, gc: float) -> float:
    """Normalised approximation ratio.

        RAAR = (c_random - E[c]) / (c_random - c*)

    0 = random baseline quality, 1 = reference optimum quality.
    """
    return (rc - expected_cost) / (rc - gc)


# ---------------------------------------------------------------------------
# Instance-stem helper (adjust if your project defines this elsewhere)
# ---------------------------------------------------------------------------

def _inst_stem(instance_path: str) -> str:
    """Strip directory and suffix to get a bare instance name."""
    return Path(instance_path).stem


def plot_solver_quality(experiment_folder: Path, output_dir: Path) -> None:
    """One seaborn lineplot per experiment group showing mean normalized_cost vs dimension."""
    experiment_folder = Path(experiment_folder)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = experiment_folder / f"all_experiments_{experiment_folder.name}.csv"
    if not csv_path.exists():
        print(f"[plot_solver_quality] CSV not found: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    df = df[df["valid"].astype(str).str.lower() == "true"]
    df = df[df["normalized_cost"].notna()]

    for group in sorted(df["experiment_group"].unique()):
        if not _group_has_quantum_data(df, group):
            print(f"[plot_solver_quality] No quantum solver data for '{group}', skipping.")
            continue

        gdf = df[df["experiment_group"] == group]

        fig, ax = plt.subplots(figsize=(10, 5))
        sns.lineplot(
            data=gdf,
            x="dimension",
            y="normalized_cost",
            hue="solver",
            marker="o",
            errorbar="sd",
            ax=ax,
        )
        ax.set_xlabel("Dimension")
        ax.set_ylabel("Normalized Cost (cost / lower bound)")
        ax.set_title(f"Solver Quality — {group}")
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
        plt.tight_layout()
        out_path = output_dir / f"solver_quality_{group}.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"Saved: {out_path}")


def plot_raar_simple(experiment_folder: Path, output_dir: Path) -> None:
    """Per-experiment-group plot of RAAR per instance, ordered by dimension.

    RAAR = (random_avg - solver_cost) / (random_avg - gurobi_cost)
    where random_avg = ClassicalRandomSearch_Average, gurobi_cost = ClassicalGurobiSolver.
    RAAR=0 means as good as random; RAAR=1 means optimal.
    Only CQAOASolver and DirectGTSPQuboSolver are plotted.
    """
    experiment_folder = Path(experiment_folder)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = experiment_folder / f"all_experiments_{experiment_folder.name}.csv"
    if not csv_path.exists():
        print(f"[plot_raar_simple] CSV not found: {csv_path}")
        return

    # The two quantum/QUBO solvers we want to evaluate; all others are ignored.
    SOLVERS = ["CQAOASolver", "DirectGTSPQuboSolver", "ClassicalGLNS"]

    df = pd.read_csv(csv_path)
    # Drop rows where the solver returned an infeasible/invalid solution — those have no meaningful cost.
    df = df[df["valid"].astype(str).str.lower() == "true"]

    # Average cost across repetitions. The groupby keys are everything except `repetition`,
    # so pandas collapses all runs of the same (group, solver, instance) into one mean cost.
    # `dimension` is included as a key only to carry it into the result — it is 1-to-1 with
    # `instance` so grouping on it does not change which rows get averaged together.
    avg = df.groupby(["experiment_group", "solver", "instance", "dimension"])["cost"].mean().reset_index()

    # Pull out the random-search average cost per instance — this is the numerator anchor.
    # It represents how well purely random sampling does on average (the "floor" expectation).
    random_ref = (
        avg[avg["solver"] == "ClassicalRandomSearch_Average"][["experiment_group", "instance", "cost"]]
        .rename(columns={"cost": "random_cost"})
    )
    # Pull out Gurobi's optimal cost per instance — this is the denominator anchor (f*).
    # It represents the best possible solution, i.e. the "ceiling".
    gurobi_ref = (
        avg[avg["solver"] == "ClassicalGurobiSolver"][["experiment_group", "instance", "cost"]]
        .rename(columns={"cost": "gurobi_cost"})
    )

    # Keep only the two solvers of interest before merging to avoid computing RAAR for everything.
    solver_avg = avg[avg["solver"].isin(SOLVERS)]
    # Inner join: an instance only appears if ALL THREE costs (solver, random, gurobi) are present.
    # Instances where any reference solver failed or wasn't run are silently dropped here.
    merged = (
        solver_avg
        .merge(random_ref, on=["experiment_group", "instance"])
        .merge(gurobi_ref, on=["experiment_group", "instance"])
    )
    # Guard against division-by-zero: skip instances where random == gurobi (trivial problems).
    merged = merged[merged["random_cost"] != merged["gurobi_cost"]]

    # RAAR formula: (random_avg - solver_cost) / (random_avg - gurobi_cost)
    #   numerator > 0  → solver beat random  → RAAR > 0  (good)
    #   numerator = 0  → solver tied random  → RAAR = 0
    #   numerator < 0  → solver is WORSE than random → RAAR < 0  (this is why negatives appear)
    #   denominator is always > 0 because gurobi_cost < random_cost (optimal < random average)
    #   RAAR = 1 means solver_cost == gurobi_cost (found the optimal tour)
    merged["raar"] = (merged["random_cost"] - merged["cost"]) / (merged["random_cost"] - merged["gurobi_cost"])

    for group in sorted(merged["experiment_group"].unique()):
        # Slice to this experiment group and copy to avoid SettingWithCopyWarning on the Categorical below.
        gdf = merged[merged["experiment_group"] == group].copy()
        if gdf.empty:
            print(f"[plot_raar_simple] No data for '{group}', skipping.")
            continue

        print(f"\n--- RAAR data for '{group}' ---")
        print(gdf[["experiment_group", "instance", "dimension", "solver", "raar"]].sort_values(["dimension", "instance", "solver"]).to_string(index=False))
        print("---")

        # Build a sorted list of instance names so the x-axis runs from smallest to largest problem.
        # Ties in dimension are broken alphabetically to keep the order deterministic.
        instance_order = (
            gdf.drop_duplicates("instance")
            .sort_values(["dimension", "instance"])["instance"]
            .tolist()
        )
        # Convert to an ordered Categorical so matplotlib respects the dimension-based ordering
        # instead of sorting alphabetically or by insertion order.
        gdf["instance"] = pd.Categorical(gdf["instance"], categories=instance_order, ordered=True)
        gdf = gdf.sort_values("instance")

        # Numeric x positions give precise control over tick placement and avoid
        # matplotlib's categorical axis misaligning the first label.
        x_pos = {inst: i for i, inst in enumerate(instance_order)}
        dim_lookup = gdf.drop_duplicates("instance").set_index("instance")["dimension"]

        fig, ax = plt.subplots(figsize=(max(9, len(instance_order) * 0.85), 5))

        neg_raar_plotted = False

        for solver in SOLVERS:
            sdf = gdf[gdf["solver"] == solver].copy()
            if sdf.empty:
                continue
            label = SOLVER_ORDER.get(solver, solver)
            color = COLOR_MAP.get(solver)
            sdf["x"] = sdf["instance"].map(x_pos)

            pos = sdf[sdf["raar"] >= 0]
            neg = sdf[sdf["raar"] < 0]

            # Normal datapoints: RAAR >= 0
            if not pos.empty:
                ax.plot(
                    pos["x"], pos["raar"],
                    marker="o", markersize=6, linewidth=1.8,
                    label=label, color=color,
                )

            # Negative RAAR: an "x" pinned to y=0 in the same solver colour
            if not neg.empty:
                ax.scatter(
                    neg["x"], [0] * len(neg),
                    marker="x", s=90, linewidths=2.2,
                    color=color, zorder=5, label=None,
                )
                neg_raar_plotted = True

        ax.axhline(1.0, color="#2ECC71", linestyle="--", linewidth=1.2, alpha=0.8, label="Optimal (RAAR=1)")
        ax.axhline(0.0, color="#888888", linestyle="--", linewidth=1.2, alpha=0.8, label="Random (RAAR=0)")

        if neg_raar_plotted:
            ax.scatter([], [], marker="x", color="black", s=80, linewidths=2,
                       label="Negative RAAR (worse than random)")

        # Extend y-axis slightly beyond [0, 1] so the edge ticks are fully visible,
        # but only label the meaningful [0, 0.25, 0.5, 0.75, 1.0] positions.
        ax.set_ylim(-0.07, 1.07)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])

        # Two-line x-tick labels: instance name on top, (n=dim) below
        tick_labels = [
            f"{inst}\n(n={int(dim_lookup[inst])})" for inst in instance_order
        ]
        ax.set_xticks(range(len(instance_order)))
        ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=9)

        ax.set_xlim(-0.5, len(instance_order) - 0.5)
        ax.set_xlabel("Instance", labelpad=8)
        ax.set_ylabel("RAAR")
        _title_map = {
            "Subsample_3_20_Nodes": "RAAR - Subsample Medium",
            "Preprocess_3_20_Nodes": "RAAR - Preprocess Medium",
            "Subsample_3_5_Nodes": "RAAR - Subsample Small",
            "Preprocess_3_5_Nodes": "RAAR - Preprocess Small",
        }
        ax.set_title(_title_map.get(group, f"RAAR — {group}"), pad=10)
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, fontsize=9)
        sns.despine(ax=ax)
        plt.tight_layout()
        out_path = output_dir / f"raar_simple_{group}.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {out_path}")


def plot_approximation_ratio(experiment_folder: Path, output_dir: Path) -> None:
    """Grouped bar chart of approximation ratio per instance, ordered by dimension."""
    experiment_folder = Path(experiment_folder)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = experiment_folder / f"all_experiments_{experiment_folder.name}.csv"
    if not csv_path.exists():
        print(f"[plot_approximation_ratio] CSV not found: {csv_path}")
        return

    SOLVERS = ["CQAOASolver", "DirectGTSPQuboSolver", "ClassicalGLNS"]

    df = pd.read_csv(csv_path)
    df = df[df["valid"].astype(str).str.lower() == "true"]

    avg = df.groupby(["experiment_group", "solver", "instance", "dimension"])["cost"].mean().reset_index()

    gurobi_ref = (
        avg[avg["solver"] == "ClassicalGurobiSolver"][["experiment_group", "instance", "cost"]]
        .rename(columns={"cost": "gurobi_cost"})
    )

    solver_avg = avg[avg["solver"].isin(SOLVERS)]
    merged = solver_avg.merge(gurobi_ref, on=["experiment_group", "instance"])
    merged = merged[merged["gurobi_cost"] != 0]
    merged["approx_ratio"] = 1 / (merged["cost"] / merged["gurobi_cost"])

    for group in sorted(merged["experiment_group"].unique()):
        gdf = merged[merged["experiment_group"] == group].copy()
        if gdf.empty:
            print(f"[plot_approximation_ratio] No data for '{group}', skipping.")
            continue

        instance_order = (
            gdf.drop_duplicates("instance")
            .sort_values(["dimension", "instance"])["instance"]
            .tolist()
        )
        dim_lookup = gdf.drop_duplicates("instance").set_index("instance")["dimension"]

        n_inst = len(instance_order)
        n_solvers = len(SOLVERS)


        # Keep figure large — LaTeX shrinks it, which scales fonts down proportionally.
        # Target: figure will be shrunk ~2x by LaTeX, so fonts appear half this size in print.
        # At 2x shrink: 16pt -> 8pt, 14pt -> 7pt (minimum readable).
        SCALE = 2.0  # how much LaTeX will shrink the figure (3.5in / 1.68in)
        #fig, ax = plt.subplots(figsize=(max(9, n_inst * 0.95), 5))
        fig_width = 9.5
        #bar_width = 0.8 / n_solvers
        bar_width = (fig_width / 12) * (0.8 / n_solvers) 
        offsets = np.linspace(-(n_solvers - 1) / 2, (n_solvers - 1) / 2, n_solvers) * bar_width

        fig, ax = plt.subplots(figsize=(fig_width, 5))

        plt.rcParams.update({
            'font.size':             8  * SCALE,
            'axes.titlesize':        8  * SCALE,
            'axes.labelsize':        8  * SCALE,
            'xtick.labelsize':       7  * SCALE,
            'ytick.labelsize':       7  * SCALE,
            'legend.fontsize':       7  * SCALE,
            'legend.title_fontsize': 7  * SCALE,
        })

        for offset, solver in zip(offsets, SOLVERS):
            sdf = gdf[gdf["solver"] == solver].set_index("instance")
            xs = [i + offset for i, inst in enumerate(instance_order) if inst in sdf.index]
            ys = [sdf.loc[inst, "approx_ratio"] for inst in instance_order if inst in sdf.index]
            if not xs:
                continue
            ax.bar(
                xs, ys,
                width=bar_width * 0.92,
                label=SOLVER_ORDER.get(solver, solver),
                color=COLOR_MAP.get(solver),
                alpha=0.85,
                zorder=3,
            )

        ax.axhline(1.0, color="#2ECC71", linestyle="--", linewidth=1.2, alpha=0.85,
                   label="Optimal (AR = 1)", zorder=4)

        ratio_max = gdf["approx_ratio"].max()

        tick_labels = [
            f"{inst}\n(n={int(dim_lookup[inst])})" for inst in instance_order
        ]
        ax.set_xticks(range(n_inst))
        ax.set_xticklabels(tick_labels, rotation=45, ha="right")
        ax.set_xlim(-0.5, n_inst - 0.5)
        ax.set_xlabel("Instance", labelpad=8)
        ax.set_ylabel("Approximation Ratio")
        ax.set_ylim((0, 1))
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
        ax.yaxis.grid(True, linewidth=0.6, alpha=0.5, zorder=0)
        ax.set_axisbelow(True)
        sns.despine(ax=ax)
        plt.tight_layout()
        out_path = output_dir / f"approx_ratio_{group}.pdf"
        plt.savefig(out_path, format="pdf", dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {out_path}")

def plot_distribution_approx_ratio(experiment_folder: Path, output_dir: Path) -> None:
    """Box plot of per-shot approximation ratio from full_distributions JSONs.

    Each feasible shot (expanded by count) contributes one data point.
    approx_ratio = tour_cost / gurobi_cost.  One PDF per experiment group.
    Layout, fonts, colors, and saving mirror plot_approximation_ratio().
    """
    experiment_folder = Path(experiment_folder)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = experiment_folder / f"all_experiments_{experiment_folder.name}.csv"
    if not csv_path.exists():
        print(f"[plot_distribution_approx_ratio] CSV not found: {csv_path}")
        return

    SOLVERS = ["CQAOASolver", "DirectGTSPQuboSolver"]

    df = pd.read_csv(csv_path)
    df = df[df["valid"].astype(str).str.lower() == "true"]

    avg = df.groupby(["experiment_group", "solver", "instance", "dimension"])["cost"].mean().reset_index()
    gurobi_ref = (
        avg[avg["solver"] == "ClassicalGurobiSolver"][["experiment_group", "instance", "cost"]]
        .rename(columns={"cost": "gurobi_cost"})
    )

    rows = []
    for group in sorted(df["experiment_group"].unique()):
        dist_dir = experiment_folder / group / "raw_distributions" / "full_distributions"
        if not dist_dir.exists():
            continue
        for json_path in sorted(dist_dir.glob("*.full_distribution.json")):
            name = json_path.name.replace(".full_distribution.json", "")
            solver = None
            for s in SOLVERS:
                marker = f"_{s}_rep"
                if marker in name:
                    solver = s
                    instance = name[: name.index(marker)]
                    break
            if solver is None:
                continue

            gc_rows = gurobi_ref[
                (gurobi_ref["experiment_group"] == group) & (gurobi_ref["instance"] == instance)
            ]
            if gc_rows.empty:
                continue
            gc = gc_rows.iloc[0]["gurobi_cost"]
            if gc == 0 or pd.isna(gc):
                continue

            with open(json_path) as f:
                dist = json.load(f)

            for entry in dist:
                if not entry.get("feasible") or entry.get("tour_cost") is None:
                    continue
                ar = entry["tour_cost"] / gc
                count = int(entry["count"])
                for _ in range(count):
                    rows.append({
                        "experiment_group": group,
                        "instance": instance,
                        "solver": solver,
                        "approx_ratio": ar,
                    })

    if not rows:
        print("[plot_distribution_approx_ratio] No data found.")
        return

    data = pd.DataFrame(rows)

    for group in sorted(data["experiment_group"].unique()):
        gdf = data[data["experiment_group"] == group].copy()
        if gdf.empty:
            print(f"[plot_distribution_approx_ratio] No data for '{group}', skipping.")
            continue

        dim_lookup = (
            df[df["experiment_group"] == group]
            .drop_duplicates("instance")
            .set_index("instance")["dimension"]
        )
        instance_order = (
            gdf.drop_duplicates("instance")
            .assign(dim=lambda x: x["instance"].map(dim_lookup))
            .sort_values(["dim", "instance"])["instance"]
            .tolist()
        )

        n_inst = len(instance_order)
        gdf["instance"] = pd.Categorical(gdf["instance"], categories=instance_order, ordered=True)
        gdf["solver_label"] = gdf["solver"].map(SOLVER_ORDER)

        present_solvers = [s for s in SOLVERS if s in gdf["solver"].unique()]
        solver_labels = [SOLVER_ORDER[s] for s in present_solvers]
        label_palette = {SOLVER_ORDER[s]: COLOR_MAP[s] for s in present_solvers}

        SCALE = 2.0
        fig, ax = plt.subplots(figsize=(9.5, 5))

        plt.rcParams.update({
            "font.size":             8 * SCALE,
            "axes.titlesize":        8 * SCALE,
            "axes.labelsize":        8 * SCALE,
            "xtick.labelsize":       7 * SCALE,
            "ytick.labelsize":       7 * SCALE,
            "legend.fontsize":       7 * SCALE,
            "legend.title_fontsize": 7 * SCALE,
        })

        sns.boxplot(
            data=gdf, x="instance", y="approx_ratio",
            hue="solver_label", hue_order=solver_labels,
            palette=label_palette, order=instance_order,
            width=0.6, ax=ax,
        )

        STRIP_MAX = 150
        pieces = []
        for key, g in gdf.groupby(["instance", "solver_label"], observed=True):
            pieces.append(g.sample(min(len(g), STRIP_MAX), random_state=42))
        strip_df = pd.concat(pieces, ignore_index=True)
        strip_df["instance"] = pd.Categorical(strip_df["instance"], categories=instance_order, ordered=True)
        sns.stripplot(
            data=strip_df, x="instance", y="approx_ratio",
            hue="solver_label", hue_order=solver_labels,
            palette=label_palette, order=instance_order,
            dodge=True, jitter=True, size=2.5, alpha=0.35,
            linewidth=0, ax=ax, legend=False,
        )

        ax.axhline(1.0, color="#2ECC71", linestyle="--", linewidth=1.2, alpha=0.85,
                   label="Optimal (AR = 1)", zorder=4)

        ratio_max = gdf["approx_ratio"].max()
        ax.set_ylim(0.97, ratio_max * 1.06 if ratio_max > 1.0 else 1.1)

        tick_labels = [
            f"{inst}\n(n={int(dim_lookup[inst])})" for inst in instance_order
        ]
        ax.set_xticks(range(n_inst))
        ax.set_xticklabels(tick_labels, rotation=45, ha="right")
        ax.set_xlim(-0.5, n_inst - 0.5)
        ax.set_xlabel("Instance", labelpad=8)
        ax.set_ylabel("Approximation Ratio")
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
        ax.yaxis.grid(True, linewidth=0.6, alpha=0.5, zorder=0)
        ax.set_axisbelow(True)
        sns.despine(ax=ax)
        plt.tight_layout()
        out_path = output_dir / f"dist_approx_ratio_{group}.pdf"
        plt.savefig(out_path, format="pdf", dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {out_path}")


def plot_raar_distribution(experiment_folder: Path, output_dir: Path) -> None:
    """Same layout as plot_raar_simple but RAAR spread comes from individual feasible
    bitstrings (weighted by shot count) rather than a single mean cost per instance.
    Feasible rate (%) per solver is printed below each plot for easy cropping.
    """
    pass



if __name__ == "__main__":

    experiment = "sara_TEST_2204"
    _test_folder = Path(__file__).parent.parent.parent / f"results/{experiment}"
    _test_out = _test_folder / "plots"
    plot_solver_quality(experiment_folder=_test_folder, output_dir=_test_out)
    plot_raar_simple(experiment_folder=_test_folder, output_dir=_test_out)
    plot_approximation_ratio(experiment_folder=_test_folder, output_dir=_test_out)
    plot_distribution_approx_ratio(experiment_folder=_test_folder, output_dir=_test_out)
    plot_raar_distribution(experiment_folder=_test_folder, output_dir=_test_out)