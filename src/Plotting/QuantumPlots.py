import json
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

    RAAR = (RandomCost - SolverCost) / (RandomCost - GurobiCost)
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


def _ref_costs(df_all: pd.DataFrame):
    """Return (gurobi_costs, random_costs) dicts keyed by instance, averaged over repetitions."""
    avg = df_all.groupby(["solver", "instance"])["cost"].mean().reset_index()
    gurobi = dict(zip(
        avg[avg["solver"] == "ClassicalGurobiSolver"]["instance"],
        avg[avg["solver"] == "ClassicalGurobiSolver"]["cost"],
    ))
    random = dict(zip(
        avg[avg["solver"] == "ClassicalRandomSearch"]["instance"],
        avg[avg["solver"] == "ClassicalRandomSearch"]["cost"],
    ))
    return gurobi, random


def plot_raar_best_vs_expected(csv_path: str, output_dir: Path):
    """Plot RAAR_best vs RAAR_expected per instance for CQAOASolver.

    RAAR_best     uses the single best feasible bitstring's tour cost (best-case / lucky-shot).
    RAAR_expected uses the probability-weighted average tour cost over all feasible bitstrings
                  (true reliability of the QPU/simulator).

    The shaded gap between the two lines shows the 'luck factor' for each instance.
    One plot per experiment group, instances sorted by dimension.
    """
    df_all = pd.read_csv(csv_path)
    gurobi_costs, random_costs = _ref_costs(df_all)

    cqaoa_df = df_all[
        (df_all["solver"] == "CQAOASolver") &
        (df_all["valid"].astype(str).str.lower() == "true") &
        (df_all["cost_expected_feasible"].notna())
    ].copy()

    if cqaoa_df.empty:
        print("[plot_raar_best_vs_expected] No valid CQAOASolver rows with cost_expected_feasible, skipping.")
        return

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    for group in sorted(cqaoa_df["experiment_group"].unique()):
        group_df = cqaoa_df[cqaoa_df["experiment_group"] == group]

        # Average across repetitions per instance
        agg = (
            group_df.groupby(["instance", "dimension"])
            .agg(cost_best=("cost", "mean"), cost_exp=("cost_expected_feasible", "mean"))
            .reset_index()
        )

        rows = []
        for _, r in agg.iterrows():
            gc = gurobi_costs.get(r["instance"])
            rc = random_costs.get(r["instance"])
            if gc is None or rc is None or rc == gc:
                continue
            if pd.isna(r["cost_best"]) or pd.isna(r["cost_exp"]):
                continue
            rows.append({
                "instance":      r["instance"],
                "dimension":     r["dimension"],
                "raar_best":     (rc - r["cost_best"]) / (rc - gc),
                "raar_expected": (rc - r["cost_exp"])  / (rc - gc),
            })

        if not rows:
            print(f"[plot_raar_best_vs_expected] No complete data for group '{group}', skipping.")
            continue

        plot_df = pd.DataFrame(rows).sort_values(["dimension", "instance"]).reset_index(drop=True)
        x = np.arange(len(plot_df))

        fig, ax = plt.subplots(figsize=(max(10, len(plot_df) * 0.6), 5))

        ax.fill_between(x, plot_df["raar_expected"], plot_df["raar_best"],
                        alpha=0.18, color=COLOR_MAP["CQAOASolver"], label="Luck gap")
        ax.plot(x, plot_df["raar_best"], "o-",
                color=COLOR_MAP["CQAOASolver"], linewidth=2, markersize=7,
                label="RAAR best (lucky shot)")
        ax.plot(x, plot_df["raar_expected"], "s--",
                color="#B7770D", linewidth=2, markersize=7,
                label="RAAR expected (reliability)")

        ax.axhline(1.0, color="#2ECC71", linestyle="--", alpha=0.65, linewidth=1.4, label="Optimal (Gurobi)")
        ax.axhline(0.0, color="#888888", linestyle="--", alpha=0.65, linewidth=1.4, label="Random baseline")

        ax.set_xticks(x)
        ax.set_xticklabels(plot_df["instance"].tolist(), rotation=45, ha="right", fontsize=8)
        ax.set_xlabel("Instance  (sorted by dimension →)")
        ax.set_ylabel("RAAR")
        ax.set_title(f"C-QAOA: RAAR Best vs Expected — {group}")
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)

        plt.tight_layout()
        out_path = Path(output_dir) / f"raar_best_vs_expected_{group}.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"Saved RAAR best-vs-expected plot to {out_path}")


def plot_p_optimal_vs_dimension(csv_path: str, output_dir: Path):
    """Plot P(optimal bitstring) vs problem dimension for CQAOASolver.

    P(optimal) is the fraction of final sampling shots that produced the
    best feasible bitstring.  A high value means the QPU/simulator reliably
    finds the solution; a low value means the result depended on luck.
    One plot per experiment group.
    """
    df_all = pd.read_csv(csv_path)

    cqaoa_df = df_all[
        (df_all["solver"] == "CQAOASolver") &
        (df_all["p_optimal"].notna())
    ].copy()

    if cqaoa_df.empty:
        print("[plot_p_optimal_vs_dimension] No CQAOASolver rows with p_optimal, skipping.")
        return

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    for group in sorted(cqaoa_df["experiment_group"].unique()):
        group_df = cqaoa_df[cqaoa_df["experiment_group"] == group].copy()

        fig, ax = plt.subplots(figsize=(8, 5))

        # Individual run scatter
        ax.scatter(group_df["dimension"], group_df["p_optimal"],
                   color=COLOR_MAP["CQAOASolver"], alpha=0.45, s=45, zorder=3,
                   label="Individual runs")

        # Mean per dimension
        mean_df = group_df.groupby("dimension")["p_optimal"].mean().reset_index()
        ax.plot(mean_df["dimension"], mean_df["p_optimal"], "o-",
                color="#B7770D", linewidth=2, markersize=8, zorder=4,
                label="Mean per dimension")

        ax.set_xlabel("Dimension (number of nodes)")
        ax.set_ylabel("P(optimal bitstring)")
        ax.set_title(f"C-QAOA: Reliability vs Problem Size — {group}")
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(frameon=True)

        plt.tight_layout()
        out_path = Path(output_dir) / f"p_optimal_vs_dimension_{group}.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"Saved P(optimal) plot to {out_path}")


def plot_raar_cdf_per_instance(csv_path: str, output_dir: Path):
    """Plot the RAAR survival function P(RAAR ≥ r | feasible) per instance.

    For every feasible bitstring in the final sampling, its RAAR is computed as:
        raar = (random_cost − tour_cost) / (random_cost − gurobi_cost)

    The survival function answers: 'with what probability does a single shot
    achieve at least a given RAAR?'  Curves are coloured by problem dimension.
    One plot per experiment group.
    """
    df_all = pd.read_csv(csv_path)
    gurobi_costs, random_costs = _ref_costs(df_all)

    cqaoa_df = df_all[
        (df_all["solver"] == "CQAOASolver") &
        (df_all["feasible_distribution"].notna())
    ].copy()

    if cqaoa_df.empty:
        print("[plot_raar_cdf_per_instance] No C-QAOA rows with feasible_distribution, skipping.")
        return

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    for group in sorted(cqaoa_df["experiment_group"].unique()):
        group_df = cqaoa_df[cqaoa_df["experiment_group"] == group]

        dims = sorted(group_df["dimension"].dropna().unique())
        if not dims:
            continue

        fig, ax = plt.subplots(figsize=(9, 5))
        norm = plt.Normalize(min(dims), max(dims))
        cmap = plt.cm.plasma

        plotted = False
        for _, row in group_df.iterrows():
            inst = row["instance"]
            gc = gurobi_costs.get(inst)
            rc = random_costs.get(inst)
            if gc is None or rc is None or rc == gc:
                continue

            try:
                dist = json.loads(row["feasible_distribution"])
            except (json.JSONDecodeError, TypeError):
                continue
            if not dist:
                continue

            probs = np.array([d["probability"] for d in dist], dtype=float)
            tour_costs = np.array([d["tour_cost"] for d in dist], dtype=float)
            raars = (rc - tour_costs) / (rc - gc)

            # Normalise probabilities conditional on being feasible
            total = probs.sum()
            if total == 0:
                continue
            probs = probs / total

            # Survival function: P(RAAR >= r)
            sort_idx = np.argsort(raars)
            raars_s = raars[sort_idx]
            probs_s = probs[sort_idx]
            # At each sorted RAAR value, survival = 1 − cumulative prob of all lower values
            cum = np.cumsum(probs_s)
            survival = np.concatenate([[1.0], 1.0 - cum[:-1]])

            color = cmap(norm(row["dimension"]))
            ax.step(raars_s, survival, where="pre", color=color, alpha=0.65, linewidth=1.5)
            plotted = True

        if not plotted:
            plt.close()
            continue

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        plt.colorbar(sm, ax=ax, label="Dimension")

        ax.axvline(1.0, color="#2ECC71", linestyle="--", alpha=0.65, linewidth=1.4, label="Optimal (Gurobi)")
        ax.axvline(0.0, color="#888888", linestyle="--", alpha=0.65, linewidth=1.4, label="Random baseline")
        ax.set_xlabel("RAAR threshold  r")
        ax.set_ylabel("P(RAAR ≥ r  |  feasible)")
        ax.set_title(f"C-QAOA: RAAR Survival Function — {group}")
        ax.set_ylim(0, 1.05)
        ax.legend(loc="upper right", frameon=True)

        plt.tight_layout()
        out_path = Path(output_dir) / f"raar_cdf_{group}.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"Saved RAAR CDF plot to {out_path}")


if __name__ == "__main__":
    csv_path = Path(__file__).parent.parent.parent / "results" / "all_experiments.csv"
    output_dir = Path(__file__).parent.parent.parent / "PLOTS_SIMPLE"
    plot_all(str(csv_path), output_dir)
    print(f"Plots saved to {output_dir}")

    raar_output_dir = Path(__file__).parent.parent.parent / "plots" / "raar_quantum_solvers"
    plot_raar_quantum_solvers(str(csv_path), raar_output_dir)