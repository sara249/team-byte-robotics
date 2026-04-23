import json
import re
from pathlib import Path
from typing import Dict

import pandas as pd
import matplotlib.pyplot as plt

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_EXPERIMENT_DIR = _REPO_ROOT / "results" / "sara_TEST_2204"
_BASE_CSV = _EXPERIMENT_DIR / "all_experiments_sara_TEST_2204.csv"

QUANTUM_SOLVERS = {"CQAOASolver", "DirectGTSPQuboSolver"}

SOLVER_NAMES = {
    "DirectGTSPQuboSolver": "QUBO_Annealer",
    "CQAOASolver": "QAOAO",
}


def load_baselines(csv_path: Path, group_name: str = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    
    random_costs = df[df["solver"] == "ClassicalRandomSearch_Average"][["instance", "cost", "experiment_group"]]
    if group_name:
        random_costs = random_costs[random_costs["experiment_group"] == group_name]
    random_costs = random_costs.drop_duplicates(subset=["instance"], keep="first")[["instance", "cost"]]
    random_costs = random_costs.rename(columns={"cost": "random_cost"})
    
    if group_name:
        gurobi_costs = df[(df["solver"] == "ClassicalGurobiSolver") & (df["experiment_group"] == group_name)][["instance", "cost"]]
    else:
        gurobi_costs = df[df["solver"] == "ClassicalGurobiSolver"][["instance", "cost"]]
    gurobi_costs = gurobi_costs.groupby("instance")["cost"].max().reset_index()
    gurobi_costs = gurobi_costs.rename(columns={"cost": "gurobi_cost"})
    
    baselines = random_costs.merge(gurobi_costs, on="instance", how="inner")
    return baselines


def get_instance_from_filename(filename: str, group_name: str, df: pd.DataFrame) -> str:
    if "_nodes_" in filename:
        base_parts = filename.split("_nodes_")
        return base_parts[0] + "_nodes_" + base_parts[1].split("_")[0]
    
    base_parts = filename.split("_")
    base_instance = base_parts[0]
    
    possible_instances = df[
        (df["experiment_group"] == group_name) & 
        (df["instance"].str.startswith(base_instance + "_nodes_"))
    ]["instance"].unique()
    
    if len(possible_instances) == 1:
        return possible_instances[0]
    elif len(possible_instances) > 1:
        sorted_by_nodes = sorted(possible_instances, key=lambda x: int(x.split("_nodes_")[-1]) if "_nodes_" in x else 0)
        return sorted_by_nodes[0]
    
    return base_instance


def plot_violin_for_group(
    group_dir: Path,
    group_name: str,
    baselines: pd.DataFrame,
    output_dir: Path,
    solver_filter: str,
):
    full_dist_dir = group_dir / "raw_distributions" / "full_distributions"
    if not full_dist_dir.exists():
        print(f"[violin] No full_distributions dir for {group_name}, skipping.")
        return

    csv_path = _BASE_CSV
    df = pd.read_csv(csv_path)

    json_files = list(full_dist_dir.glob("*.json"))
    if not json_files:
        print(f"[violin] No JSON files for {group_name}, skipping.")
        return

    instance_data = {}

    for json_file in json_files:
        filename = json_file.stem
        if solver_filter not in filename:
            continue

        instance = get_instance_from_filename(filename, group_name, df)

        with open(json_file) as f:
            solutions = json.load(f)

        total_count = sum(sol.get("count", 0) for sol in solutions)
        feasible_count = sum(sol.get("count", 0) for sol in solutions if sol.get("feasible", False))
        feasible_pct = feasible_count / total_count if total_count > 0 else 0

        instance_rows = df[(df["instance"] == instance)]
        if instance_rows.empty:
            print(f"[violin] No CSV entry for {instance}, skipping.")
            continue

        baseline = baselines[baselines["instance"] == instance]
        if baseline.empty:
            print(f"[violin] No baseline for {instance}, skipping.")
            continue

        random_cost = float(baseline["random_cost"].iloc[0])
        gurobi_cost = float(baseline["gurobi_cost"].iloc[0])

        if random_cost is None or gurobi_cost is None or random_cost == gurobi_cost:
            continue

        raar_values = []
        for sol in solutions:
            tour_cost = sol.get("tour_cost")
            if not sol.get("feasible", False) or tour_cost is None:
                continue
            raar = (random_cost - tour_cost) / (random_cost - gurobi_cost)
            count = sol.get("count", 0)
            raar_values.extend([raar] * count)

        instance_data[instance] = {
            "raar_values": raar_values,
            "feasible_pct": feasible_pct,
        }

    if not instance_data:
        print(f"[violin] No data for {group_name}/{solver_filter}, skipping.")
        return

    instance_data = {k: v for k, v in instance_data.items() if len(v["raar_values"]) > 0}
    if not instance_data:
        print(f"[violin] No non-empty data for {group_name}/{solver_filter}, skipping.")
        return

    def get_node_count(inst_name):
        if "_nodes_" in inst_name:
            parts = inst_name.rsplit("_nodes_", 1)
            return int(parts[-1])
        nums = "".join(filter(str.isdigit, inst_name.lstrip("inst_gr17_att48_tsplib")))
        return int(nums) if nums else 0

    sorted_instances = sorted(instance_data.keys(), key=get_node_count)
    fig, ax = plt.subplots(figsize=(max(10, len(sorted_instances) * 1.5), 6))

    positions = list(range(len(sorted_instances)))
    violin_parts = ax.violinplot(
        [instance_data[inst]["raar_values"] for inst in sorted_instances],
        positions=positions,
        showmedians=True
    )

    violin_parts["cmedians"].set_color("black")
    violin_parts["cmedians"].set_linewidth(2.5)

    colors = [plt.cm.coolwarm(instance_data[inst]["feasible_pct"]) for inst in sorted_instances]
    for i, pc in enumerate(violin_parts["bodies"]):
        pc.set_facecolor(colors[i])
        pc.set_edgecolor("black")
        pc.set_alpha(0.7)

    solver_label = SOLVER_NAMES.get(solver_filter, solver_filter)
    ax.set_ylabel("RAAR Cost")
    ax.set_xlabel("Instance")
    ax.set_title(f"{group_name} - {solver_label}")
    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax.axhline(1, color="gray", linestyle="--", alpha=0.5)

    ax.set_xticks(positions)
    labels = [f"{inst} ({int(instance_data[inst]['feasible_pct']*100)}%)" for inst in sorted_instances]
    ax.set_xticklabels(labels, rotation=45, ha="right")

    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("% Feasible Solutions")

    plt.tight_layout()
    output_path = output_dir / f"{group_name}_{solver_filter}.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"[violin] Saved: {output_path}")


def main():
    if not _BASE_CSV.exists():
        print(f"[violin] CSV not found: {_BASE_CSV}")
        return

    output_dir = _EXPERIMENT_DIR / "violin_plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    groups = [
        d.name for d in _EXPERIMENT_DIR.iterdir()
        if d.is_dir() and (d / "raw_distributions" / "full_distributions").exists()
    ]

    for group_name in sorted(groups):
        group_dir = _EXPERIMENT_DIR / group_name
        print(f"[violin] Processing group: {group_name}")
        baselines = load_baselines(_BASE_CSV)
        for solver_filter in QUANTUM_SOLVERS:
            solver_label = SOLVER_NAMES.get(solver_filter, solver_filter)
            print(f"[violin]   -> solver filter: {solver_label}")
            plot_violin_for_group(
                group_dir,
                group_name,
                baselines,
                output_dir,
                solver_filter
            )


if __name__ == "__main__":
    main()