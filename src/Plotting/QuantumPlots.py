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


# ---------------------------------------------------------------------------
# Main plotting function
# ---------------------------------------------------------------------------

def plot_distribution_raar(
    experiment_folder: Path,
    output_dir: Path,
) -> None:
    """Plot expected-value RAAR for CQAOA, QUBO, and GLNS.

    RAAR is computed from the *expected cost* of each repetition, not from
    individual shots.  This avoids sub-zero values caused by shot noise and
    makes the metric comparable to classical approximation ratios:

        RAAR(rep) = (c_random - E[c | rep]) / (c_random - c*)

    where:
        c_random   = mean cost of ClassicalRandomSearch over all reps
        c*         = best feasible cost found by any solver (reference optimum)
        E[c | rep] = probability-weighted expected tour cost for that rep
                     (feasible shots only for CQAOA)

    Variance in the boxplots reflects run-to-run variability across
    repetitions, not shot noise.

    QUBO  : 5 reps → 5 RAAR scalars per instance → boxplot over reps.
    CQAOA : N rep files → N RAAR scalars          → boxplot over reps.
            Reps with zero feasible solutions are skipped.
    GLNS  : 5 reps → 5 deterministic RAAR scalars → scatter + median line.

    Saves per-group PNGs (clamped y∈[0,1] and full range) plus two
    combined PNGs (all groups stacked).
    """
    experiment_folder = Path(experiment_folder)
    output_dir        = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = experiment_folder / f"all_experiments_{experiment_folder.name}.csv"
    if not csv_path.exists():
        print(f"[plot_distribution_raar] CSV not found: {csv_path}")
        return

    run_df = pd.read_csv(csv_path)
    run_df = run_df[~run_df["solver"].str.contains("_NN2C", na=False)]
    run_df["inst_stem"] = run_df["instance"].apply(_inst_stem)
    run_df = run_df.drop_duplicates(
        subset=["inst_stem", "solver", "repetition", "experiment_group"], keep="last"
    )

    groups = sorted([
        d.name for d in experiment_folder.iterdir()
        if d.is_dir() and (d / "raw_distributions").is_dir()
    ])
    if not groups:
        print(f"[plot_distribution_raar] No groups with raw_distributions "
              f"in {experiment_folder}")
        return

    _width   = 0.2
    _offsets = {
        "ClassicalGLNS":           -0.25,
        "CQAOASolver":              0.0,
        "DirectGTSPQuboSolver":     0.25,
    }

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------

    def _draw_box(ax, data_by_inst: Dict[str, List[float]],
                  solver_key: str, common: List[str]) -> None:
        """Boxplot where each box summarises per-rep RAAR scalars."""
        offset = _offsets[solver_key]
        positions, data = [], []
        for i, inst in enumerate(common):
            vals = data_by_inst.get(inst)
            if vals:
                positions.append(i + offset)
                data.append(vals)
        if not data:
            return
        bp = ax.boxplot(
            data,
            positions=positions,
            widths=_width,
            patch_artist=True,
            medianprops=dict(color="black", linewidth=1.5),
            whiskerprops=dict(color=COLOR_MAP[solver_key]),
            capprops=dict(color=COLOR_MAP[solver_key]),
            flierprops=dict(
                marker="o", color=COLOR_MAP[solver_key],
                markersize=3, alpha=0.4,
            ),
            manage_ticks=False,
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(COLOR_MAP[solver_key])
            patch.set_alpha(0.75)

    def _draw_glns(ax, data_by_inst: Dict[str, List[float]],
                   common: List[str]) -> None:
        """Scatter GLNS per-rep RAAR values with a median line."""
        color  = COLOR_MAP["ClassicalGLNS"]
        offset = _offsets["ClassicalGLNS"]
        for i, inst in enumerate(common):
            vals = data_by_inst.get(inst)
            if not vals:
                continue
            nv     = len(vals)
            jitter = np.linspace(-0.07, 0.07, nv) if nv > 1 else [0.0]
            ax.scatter(
                [i + offset + j for j in jitter], vals,
                color=color, marker="D", s=45, zorder=5, alpha=0.9,
            )
            ax.hlines(
                np.median(vals),
                i + offset - _width / 2,
                i + offset + _width / 2,
                colors=color, linewidths=2.0, zorder=6,
            )

    def _finalize_ax(ax, common: List[str], inst_dim: Dict[str, int],
                     title: str, clamped: bool) -> None:
        ax.axhline(
            1.0, color=COLOR_MAP["ClassicalGurobiSolver"],
            linestyle="--", linewidth=1.4, alpha=0.65, label="Optimal (f*)",
        )
        ax.axhline(
            0.0, color=COLOR_MAP["ClassicalRandomSearch"],
            linestyle="--", linewidth=1.4, alpha=0.65, label="Random baseline",
        )

        prev_dim = None
        for i, inst in enumerate(common):
            dim = inst_dim.get(inst, 0)
            if prev_dim is not None and dim != prev_dim:
                ax.axvline(
                    i - 0.5, color="gray",
                    linestyle=":", linewidth=0.8, alpha=0.5,
                )
            prev_dim = dim

        ax.set_xticks(np.arange(len(common)))
        ax.set_xticklabels(
            [f"{inst}\n(n={inst_dim.get(inst, '?')})" for inst in common],
            rotation=30, ha="right", fontsize=8,
        )
        ax.set_xlabel("Instance  (sorted by number of nodes →)")
        ax.set_ylabel("RAAR")
        ax.set_title(title)
        if clamped:
            ax.set_ylim(-0.1, 1.15)

        legend_handles = [
            Line2D(
                [0], [0], marker="D", color="w",
                markerfacecolor=COLOR_MAP["ClassicalGLNS"],
                markersize=8, label=SOLVER_ORDER["ClassicalGLNS"],
            ),
            mpatches.Patch(
                facecolor=COLOR_MAP["CQAOASolver"], alpha=0.75,
                label=SOLVER_ORDER["CQAOASolver"],
            ),
            mpatches.Patch(
                facecolor=COLOR_MAP["DirectGTSPQuboSolver"], alpha=0.75,
                label=SOLVER_ORDER["DirectGTSPQuboSolver"],
            ),
        ]
        baseline_handles, _ = ax.get_legend_handles_labels()
        ax.legend(
            handles=legend_handles + baseline_handles,
            bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True,
        )

    # ------------------------------------------------------------------
    # Collect expected-value RAAR per group
    # ------------------------------------------------------------------
    group_data: Dict[str, dict] = {}

    for group in groups:
        group_df     = run_df[run_df["experiment_group"] == group].copy()
        raw_dist_dir = experiment_folder / group / "raw_distributions"

        random_mean = (
            group_df[group_df["solver"] == "ClassicalRandomSearch"]
            .groupby("inst_stem")["cost"].mean()
        )
        gurobi_min = (
            group_df[group_df["solver"] == "ClassicalGurobiSolver"]
            .groupby("inst_stem")["cost"].min()
        )
        glns_costs_by_inst = (
            group_df[group_df["solver"] == "ClassicalGLNS"]
            .groupby("inst_stem")["cost"].apply(list)
        )
        inst_dim = (
            group_df[["inst_stem", "dimension"]]
            .drop_duplicates("inst_stem")
            .set_index("inst_stem")["dimension"]
            .to_dict()
        )
        run_best = (
            group_df[group_df["valid"].astype(str).str.lower() == "true"]
            .groupby("inst_stem")["cost"].min()
        )

        common = sorted(
            set(random_mean.index)
            & set(gurobi_min.index)
            & set(glns_costs_by_inst.index),
            key=lambda i: (inst_dim.get(i, 0), i),
        )
        if not common:
            print(f"[plot_distribution_raar] No common instances for "
                  f"'{group}', skipping.")
            continue

        glns_raar:  Dict[str, List[float]] = {}
        cqaoa_raar: Dict[str, List[float]] = {}
        qubo_raar:  Dict[str, List[float]] = {}

        for inst in common:
            rc = float(random_mean[inst])
            gc = float(min(
                gurobi_min[inst],
                run_best.get(inst, gurobi_min[inst]),
            ))
            if rc == gc:
                continue

            # GLNS — one deterministic cost per rep → one RAAR scalar per rep
            glns_raar[inst] = [
                _raar(c, rc, gc) for c in glns_costs_by_inst[inst]
            ]

            # CQAOA — one JSON file per rep → one expected-value RAAR per rep
            cqaoa_rep_raars: List[float] = []
            for f in sorted(raw_dist_dir.glob(
                    f"{inst}_CQAOASolver_rep*.cqaoa_result.json")):
                cqaoa_data = _dist_from_cqaoa_json(f)
                if not cqaoa_data:
                    continue
                exp_cost = _expected_feasible_cost_cqaoa(cqaoa_data)
                if exp_cost is None:
                    # rep found zero feasible solutions — skip this rep
                    print(f"[plot_distribution_raar] No feasible solutions "
                          f"in {f.name}, skipping rep.")
                    continue
                cqaoa_rep_raars.append(_raar(exp_cost, rc, gc))
            if cqaoa_rep_raars:
                cqaoa_raar[inst] = cqaoa_rep_raars

            # QUBO — one JSON file per rep → one expected-value RAAR per rep
            qubo_rep_raars: List[float] = []
            for f in sorted(raw_dist_dir.glob(
                    f"{inst}_DirectGTSPQuboSolver_rep*.sample_distribution.json")):
                dist     = _dist_from_qubo_dist_json(f)
                exp_cost = _expected_cost_from_dist(dist)
                if exp_cost is None:
                    continue
                qubo_rep_raars.append(_raar(exp_cost, rc, gc))
            if qubo_rep_raars:
                qubo_raar[inst] = qubo_rep_raars

        group_data[group] = dict(
            common=common, inst_dim=inst_dim,
            glns_raar=glns_raar,
            cqaoa_raar=cqaoa_raar,
            qubo_raar=qubo_raar,
        )

        # Per-group PNGs
        n = len(common)
        for clamped, suffix in [(True, "clamped"), (False, "full")]:
            fig, ax = plt.subplots(figsize=(max(10, n * 1.6), 5))
            _draw_glns(ax, glns_raar, common)
            _draw_box(ax, cqaoa_raar, "CQAOASolver", common)
            _draw_box(ax, qubo_raar, "DirectGTSPQuboSolver", common)
            _finalize_ax(ax, common, inst_dim,
                         f"Distribution-based RAAR — {group}", clamped)
            plt.tight_layout()
            out_path = output_dir / f"raar_distribution_{group}_{suffix}.png"
            plt.savefig(out_path, dpi=300, bbox_inches="tight")
            plt.close()
            print(f"Saved: {out_path}")

    if not group_data:
        return

    # Combined PNGs — one subplot per group
    n_groups = len(group_data)
    max_n    = max(len(gd["common"]) for gd in group_data.values())
    for clamped, suffix in [(True, "clamped"), (False, "full")]:
        fig, axes = plt.subplots(
            n_groups, 1,
            figsize=(max(12, max_n * 1.6), 5 * n_groups),
            squeeze=False,
        )
        for idx, (group, gd) in enumerate(group_data.items()):
            ax = axes[idx][0]
            _draw_glns(ax, gd["glns_raar"], gd["common"])
            _draw_box(ax, gd["cqaoa_raar"], "CQAOASolver", gd["common"])
            _draw_box(ax, gd["qubo_raar"], "DirectGTSPQuboSolver", gd["common"])
            _finalize_ax(
                ax, gd["common"], gd["inst_dim"],
                f"Distribution-based RAAR — {group}", clamped,
            )
        plt.tight_layout()
        out_path = output_dir / f"raar_distribution_all_{suffix}.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {out_path}")

    # Combined PNGs — one subplot per group
    n_groups = len(group_data)
    max_n = max(len(gd["common"]) for gd in group_data.values())
    for clamped, suffix in [(True, "clamped"), (False, "full")]:
        fig, axes = plt.subplots(
            n_groups, 1,
            figsize=(max(12, max_n * 1.6), 5 * n_groups),
            squeeze=False,
        )
        for idx, (group, gd) in enumerate(group_data.items()):
            ax = axes[idx][0]
            _draw_glns(ax, gd["glns_raar"], gd["common"])
            _draw_box(ax, gd["cqaoa_raar"], "CQAOASolver", gd["common"])
            _draw_box(ax, gd["qubo_raar"], "DirectGTSPQuboSolver", gd["common"])
            _finalize_ax(ax, gd["common"], gd["inst_dim"],
                         f"Distribution-based RAAR — {group}", clamped)
        plt.tight_layout()
        out_path = output_dir / f"raar_distribution_all_{suffix}.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {out_path}")

if __name__ == "__main__":
    csv_path = Path(__file__).parent.parent.parent / "results" / "all_experiments.csv"
    output_dir = Path(__file__).parent.parent.parent / "PLOTS_SIMPLE"
    plot_all(str(csv_path), output_dir)
    print(f"Plots saved to {output_dir}")

    raar_output_dir = Path(__file__).parent.parent.parent / "plots" / "raar_quantum_solvers"
    plot_raar_quantum_solvers(str(csv_path), raar_output_dir)