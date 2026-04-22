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
    """One seaborn lineplot per experiment group showing mean normalized_cost vs dimension.
    
    Creates separate plots for QUBO and QAOA solver types.
    """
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

    QUBO_SOLVERS = {"DirectGTSPQuboSolver"}
    QAOA_SOLVERS = {"QAOAGTSPSolver", "CQAOASolver"}

    for group in sorted(df["experiment_group"].unique()):
        if not _group_has_quantum_data(df, group):
            print(f"[plot_solver_quality] No quantum solver data for '{group}', skipping.")
            continue

        gdf = df[df["experiment_group"] == group]

        for solver_group_name, solver_set in [("qubo", QUBO_SOLVERS), ("qaoa", QAOA_SOLVERS)]:
            group_df = gdf[gdf["solver"].isin(solver_set)].copy()
            if group_df.empty:
                print(f"[plot_solver_quality] No data for {solver_group_name} in group '{group}', skipping.")
                continue

            fig, ax = plt.subplots(figsize=(10, 5))
            sns.lineplot(
                data=group_df,
                x="dimension",
                y="normalized_cost",
                hue="solver",
                marker="o",
                errorbar="sd",
                ax=ax,
            )
            ax.set_xlabel("Dimension")
            ax.set_ylabel("Normalized Cost (cost / lower bound)")
            ax.set_title(f"Solver Quality — {group} ({solver_group_name.upper()})")
            ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
            plt.tight_layout()
            out_path = output_dir / f"solver_quality_{solver_group_name}_{group}.png"
            plt.savefig(out_path, dpi=300)
            plt.close()
            print(f"Saved: {out_path}")


def plot_raar_simple(experiment_folder: Path, output_dir: Path) -> None:
    """One seaborn lineplot per experiment group showing mean RAAR vs dimension.
    
    Creates separate plots for QUBO and QAOA solver types.
    """
    experiment_folder = Path(experiment_folder)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = experiment_folder / f"all_experiments_{experiment_folder.name}.csv"
    if not csv_path.exists():
        print(f"[plot_raar_simple] CSV not found: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    df = df[df["valid"].astype(str).str.lower() == "true"]

    avg = df.groupby(["experiment_group", "solver", "instance", "dimension"])["cost"].mean().reset_index()

    random_costs = avg[avg["solver"] == "ClassicalRandomSearch"][["experiment_group", "instance", "cost"]].rename(columns={"cost": "random_cost"})
    gurobi_costs = avg[avg["solver"] == "ClassicalGurobiSolver"][["experiment_group", "instance", "cost"]].rename(columns={"cost": "gurobi_cost"})

    merged = avg.merge(random_costs, on=["experiment_group", "instance"]).merge(gurobi_costs, on=["experiment_group", "instance"])
    merged = merged[merged["random_cost"] != merged["gurobi_cost"]]
    merged["raar"] = (merged["random_cost"] - merged["cost"]) / (merged["random_cost"] - merged["gurobi_cost"])
    merged = merged[~merged["solver"].isin(["ClassicalRandomSearch", "ClassicalGurobiSolver"])]

    QUBO_SOLVERS = {"DirectGTSPQuboSolver"}
    QAOA_SOLVERS = {"QAOAGTSPSolver", "CQAOASolver"}

    for group in sorted(merged["experiment_group"].unique()):
        if not _group_has_quantum_data(df, group):
            print(f"[plot_raar_simple] No quantum solver data for '{group}', skipping.")
            continue

        gdf = merged[merged["experiment_group"] == group]

        for solver_group_name, solver_set in [("qubo", QUBO_SOLVERS), ("qaoa", QAOA_SOLVERS)]:
            group_df = gdf[gdf["solver"].isin(solver_set)].copy()
            if group_df.empty:
                print(f"[plot_raar_simple] No data for {solver_group_name} in group '{group}', skipping.")
                continue

            fig, ax = plt.subplots(figsize=(10, 5))
            sns.lineplot(data=group_df, x="dimension", y="raar", hue="solver", marker="o", errorbar="sd", ax=ax)
            ax.axhline(1.0, color="green", linestyle="--", alpha=0.6, label="Optimal (Gurobi)")
            ax.axhline(0.0, color="gray", linestyle="--", alpha=0.6, label="Random baseline")
            ax.set_xlabel("Dimension")
            ax.set_ylabel("RAAR")
            ax.set_title(f"Solver Quality (RAAR) — {group} ({solver_group_name.upper()})")
            ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
            plt.tight_layout()
            out_path = output_dir / f"raar_simple_{solver_group_name}_{group}.png"
            plt.savefig(out_path, dpi=300)
            plt.close()
            print(f"Saved: {out_path}")


def plot_raar_distribution(experiment_folder: Path, output_dir: Path) -> None:
    """Same layout as plot_raar_simple but RAAR spread comes from individual feasible
    bitstrings (weighted by shot count) rather than a single mean cost per instance.
    Feasible rate (%) per solver is printed below each plot for easy cropping.

    Creates separate plots for QUBO and QAOA solver types.
    """
    import re

    experiment_folder = Path(experiment_folder)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = experiment_folder / f"all_experiments_{experiment_folder.name}.csv"
    if not csv_path.exists():
        print(f"[plot_raar_distribution] CSV not found: {csv_path}")
        return

    base_df = pd.read_csv(csv_path)
    avg = base_df.groupby(["experiment_group", "solver", "instance", "dimension"])["cost"].mean().reset_index()
    random_costs = avg[avg["solver"] == "ClassicalRandomSearch"][["experiment_group", "instance", "cost"]].rename(columns={"cost": "random_cost"})
    gurobi_costs = avg[avg["solver"] == "ClassicalGurobiSolver"][["experiment_group", "instance", "cost"]].rename(columns={"cost": "gurobi_cost"})
    baselines = random_costs.merge(gurobi_costs, on=["experiment_group", "instance"])
    baselines = baselines[baselines["random_cost"] != baselines["gurobi_cost"]]

    groups = sorted([
        d.name for d in experiment_folder.iterdir()
        if d.is_dir() and (d / "raw_distributions" / "full_distributions").is_dir()
    ])

    inst_dim = base_df.groupby("instance")["dimension"].first().to_dict()

    QUBO_SOLVERS = {"DirectGTSPQuboSolver"}
    QAOA_SOLVERS = {"QAOAGTSPSolver", "CQAOASolver"}

    for group in groups:
        if not _group_has_quantum_data(base_df, group):
            print(f"[plot_raar_distribution] No quantum solver data for '{group}', skipping.")
            continue

        raw_dir = experiment_folder / group / "raw_distributions" / "full_distributions"
        bl = baselines[baselines["experiment_group"] == group].set_index("instance")

        records = []
        total_shots: dict = {}
        feasible_shots: dict = {}

        for f in sorted(raw_dir.glob("*.full_distribution.json")):
            m = re.match(
                r'^(.+)_(CQAOASolver|DirectGTSPQuboSolver)_rep\d+\.full_distribution\.json$',
                f.name,
            )
            if not m:
                continue
            inst, solver = m.group(1), m.group(2)
            if inst not in bl.index:
                continue
            rc = bl.loc[inst, "random_cost"]
            gc = bl.loc[inst, "gurobi_cost"]

            for entry in json.loads(f.read_text()):
                cnt = int(entry["count"])
                total_shots[solver] = total_shots.get(solver, 0) + cnt
                if entry["feasible"] and entry["tour_cost"] is not None:
                    feasible_shots[solver] = feasible_shots.get(solver, 0) + cnt
                    raar = (rc - entry["tour_cost"]) / (rc - gc)
                    records.append({
                        "instance":  inst,
                        "solver":    solver,
                        "dimension": inst_dim.get(inst, 0),
                        "raar":      raar,
                        "count":     cnt,
                    })

        if not records:
            print(f"[plot_raar_distribution] No feasible data for '{group}', skipping.")
            continue

        df = pd.DataFrame(records)

        inst_order = (
            df[["instance", "dimension"]].drop_duplicates()
            .sort_values(["dimension", "instance"])
        )
        inst_labels = {
            row["instance"]: f"{row['instance']}\n(n={row['dimension']})"
            for _, row in inst_order.iterrows()
        }
        label_order = [inst_labels[i] for i in inst_order["instance"]]

        for solver_group_name, solver_set in [("qubo", QUBO_SOLVERS), ("qaoa", QAOA_SOLVERS)]:
            group_df = df[df["solver"].isin(solver_set)].copy()
            if group_df.empty:
                print(f"[plot_raar_distribution] No data for {solver_group_name} in group '{group}', skipping.")
                continue

            group_df = group_df.loc[group_df.index.repeat(group_df["count"])].drop(columns="count").reset_index(drop=True)
            group_df["solver_label"] = group_df["solver"].map(SOLVER_ORDER)
            group_df["instance_label"] = pd.Categorical(
                group_df["instance"].map(inst_labels), categories=label_order, ordered=True
            )

            feasible_rates = {}
            for s in solver_set:
                if s in total_shots:
                    feasible_rates[s] = feasible_shots.get(s, 0) / total_shots[s] * 100

            fig, ax = plt.subplots(figsize=(max(10, len(label_order) * 1.2), 5))
            solver_labels_in_data = [SOLVER_ORDER.get(s, s) for s in solver_set if s in group_df["solver"].values]
            colors = [COLOR_MAP.get(s, "#888") for s in solver_set if s in group_df["solver"].values]
            palette = dict(zip(solver_labels_in_data, colors))

            sns.lineplot(
                data=group_df, x="instance_label", y="raar", hue="solver_label",
                marker="o", errorbar="sd", ax=ax, palette=palette,
            )
            ax.axhline(1.0, color="green", linestyle="--", alpha=0.6, label="Optimal (Gurobi)")
            ax.axhline(0.0, color="gray",  linestyle="--", alpha=0.6, label="Random baseline")
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
            ax.set_xlabel("Instance")
            ax.set_ylabel("RAAR")
            ax.set_title(f"RAAR from Feasible Shot Distribution — {group} ({solver_group_name.upper()})")
            ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)

            rate_str = "   |   ".join(
                f"{SOLVER_ORDER.get(s, s)}: {r:.1f}% feasible"
                for s, r in sorted(feasible_rates.items())
            )
            fig.text(0.5, -0.02, rate_str, ha="center", va="top", fontsize=11)

            plt.tight_layout()
            out_path = output_dir / f"raar_distribution_{solver_group_name}_{group}.png"
            plt.savefig(out_path, dpi=300, bbox_inches="tight")
            plt.close()
            print(f"Saved: {out_path}")


if __name__ == "__main__":

    experiment = "sara_test_new_distribution_saving"
    _test_folder = Path(__file__).parent.parent.parent / f"results/{experiment}"
    _test_out = _test_folder / "plots"
    plot_solver_quality(experiment_folder=_test_folder, output_dir=_test_out)
    plot_raar_simple(experiment_folder=_test_folder, output_dir=_test_out)
    plot_raar_distribution(experiment_folder=_test_folder, output_dir=_test_out)