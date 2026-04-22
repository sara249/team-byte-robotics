import copy
import json
import os
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from tqdm import tqdm

from InputParsing.InstanceParser import readInstance
from InputParsing.PipelineIO import saveResults
from Plotting.QuantumPlots import plot_all
#from Solver.ClassicalGLNS import ClassicalGLNS
#from Solver.ClassicalGurobiSolver import ClassicalGurobiSolver
from Solver.ClassicalLocalSearch import ClassicalLocalSearch
from Solver.ClassicalRandomSearch import ClassicalRandomSearch
from Solver.ClassicalSimulatedAnnealing import ClassicalSimulatedAnnealing
from Solver.CQAOASolver import CQAOASolver
from Solver.DirectGTSPQAOASolver import DirectGTSPQAOASolver
from Solver.DirectGTSPQuboSolver import DirectGTSPQuboSolver
from Util.ConfigLoader import load_config
from Util.Dataclasses import validateSolution
from Util.NN2_extended import nn2c_get_reducedInstance
from Util.Normalizer import calculateLowerBoundSolutionCost, calculateUpperBoundWorstInterClusterSum
from Util.PlottingUtil import gather_results_by_tokens
from Util.Randomizer import Randomizer
from Plotting.QuantumPlots import plot_raar_distribution, plot_solver_quality, plot_raar_simple


SOLVER_MAP = {
    "ClassicalRandomSearch": ClassicalRandomSearch,
    #"ClassicalGurobiSolver": ClassicalGurobiSolver,
    #"ClassicalGLNS": ClassicalGLNS,
    "ClassicalLocalSearch": ClassicalLocalSearch,
    "ClassicalSimulatedAnnealing": ClassicalSimulatedAnnealing,
    "CQAOASolver": CQAOASolver,
    "DirectGTSPQAOASolver": DirectGTSPQAOASolver,
    "DirectGTSPQuboSolver": DirectGTSPQuboSolver,
}

def _cqaoa_data_dir_for_group(group_name: str) -> str:
    name = group_name.lower()
    kind = "preprocessed" if "preprocess" in name else "subsample"
    size = "3_20" if "3_20" in name else "3_5"
    return f"Data_{kind}_{size}"


def _load_solvers_from_config(config):
    solvers = []
    solver_names = config.get("solvers", [])
    for name in solver_names:
        solver_cls = SOLVER_MAP.get(name)
        if solver_cls:
            solvers.append(solver_cls())
        else:
            print(f"[Pipeline] WARNING: Unknown solver '{name}' - skipping")
    return solvers

def _check_cqaoa_artifacts(gtsp_problems, repo_root):
    ising_dir = repo_root / "src" / "Solver" / "CQAOA" / "Data_subsample_3_20" / "ising_scaled"
    meta_dir  = repo_root / "src" / "Solver" / "CQAOA" / "Data_subsample_3_20" / "problem_meta"

    issues = []
    for ins in gtsp_problems:
        inst_id = Path(str(ins.name)).stem
        ising_path = ising_dir / f"{inst_id}.ising.json"
        meta_path  = meta_dir  / f"{inst_id}.problem_meta.json"

        if not ising_path.is_file():
            issues.append(f"  missing ising: {ising_path}")
            continue
        if not meta_path.is_file():
            issues.append(f"  missing meta:  {meta_path}")
            continue

        try:
            ising_n  = int(json.loads(ising_path.read_text())["n"])
            meta     = json.loads(meta_path.read_text())
            expected = int(meta["n_nodes"]) * int(meta["n_steps"])
            if ising_n != expected:
                issues.append(f"  dim mismatch {inst_id}: ising.n={ising_n} != {expected}")
        except Exception as e:
            issues.append(f"  {inst_id}: could not validate ({e})")

    if issues:
        print(f"[C-QAOA] WARNING: {len(issues)} artifact issue(s) found:")
        for msg in issues[:20]:
            print(msg)


def runExperiment(experiment_config, config, results_folder, filename):
    repo_root = Path(__file__).parent.parent
    dataset_path = repo_root / experiment_config["dataset_path"]
    use_instance_preprocessing = experiment_config.get("preprocessing", False)
    group_name = experiment_config["group"]

    tmp_paths = list(dataset_path.rglob("*.tmp"))
    gtsp_problems = [inst for path in tmp_paths if (inst := readInstance(path)) is not None]
    gtsp_problems.sort(key=lambda ins: ins.dimension)

    print(f"[Pipeline] {len(gtsp_problems)} instances loaded from {dataset_path}")
    print(f"[Pipeline] Group: {group_name}, Preprocessing: {use_instance_preprocessing}")

    solvers = _load_solvers_from_config(config)

    raw_dist_dir = results_folder / group_name / "raw_distributions"
    raw_dist_dir.mkdir(parents=True, exist_ok=True)

    _preprocess_solvers = (DirectGTSPQuboSolver, CQAOASolver)
    #_preprocess_solvers = ( CQAOASolver)
    results = []
    num_repetitions = int(config["repetitions"])

    for solver in solvers:
        solver_name = solver.__class__.__name__
        for rep in range(num_repetitions):
            Randomizer.setSeed(rep + 1)
            for original_instance in tqdm(gtsp_problems, desc=f"{solver_name} rep={rep+1}/{num_repetitions}", unit="instance", dynamic_ncols=True):
                instance = copy.deepcopy(original_instance)
                lb      = calculateLowerBoundSolutionCost(instance)
                penalty = 10 * calculateUpperBoundWorstInterClusterSum(instance)
                preprocessed = False

                rows_to_save = []
                try:
                    if use_instance_preprocessing and isinstance(solver, _preprocess_solvers): # the quantum solvers always have preprocessed instances. Pass the gtsplib original if preprocessing shoudl be active.
                        instance = nn2c_get_reducedInstance(instance)
                        lb = calculateLowerBoundSolutionCost(instance)
                        preprocessed = True

                    inst_stem = Path(str(instance.name)).stem
                    config["raw_dist_dir"] = str(raw_dist_dir)
                    config["raw_dist_prefix"] = f"{inst_stem}_{solver_name}_rep{rep+1}"
                    config.setdefault("qaoa", {})["cqaoa_data_dir"] = _cqaoa_data_dir_for_group(group_name)

                    result = solver.solve(instance, penalty, config)

                    if len(result) == 5:
                        tour, cost, classical_time, quantum_time, avg_cost = result
                        valid = validateSolution(tour, instance)
                        base = {
                            "instance":        instance.name,
                            "dimension":       instance.dimension,
                            "clusters":        instance.gtsp_sets,
                            "repetition":      rep + 1,
                            "lower_bound":     lb,
                            "valid":           valid,
                            "error":           None,
                            "classical_time":  classical_time,
                            "quantum_time":    quantum_time,
                            "tour":            tour,
                            "experiment_group": group_name,
                            "preprocessed":    preprocessed,
                        }
                        rows_to_save = [
                            {**base, "solver": "ClassicalRandomSearch_Best",    "cost": cost,     "normalized_cost": cost / lb},
                            {**base, "solver": "ClassicalRandomSearch_Average", "cost": avg_cost, "normalized_cost": avg_cost / lb, "tour": []},
                        ]
                    else:
                        tour, cost, classical_time, quantum_time = result
                        valid = validateSolution(tour, instance)
                        rows_to_save = [{
                            "instance":        instance.name,
                            "dimension":       instance.dimension,
                            "clusters":        instance.gtsp_sets,
                            "solver":          solver_name,
                            "repetition":      rep + 1,
                            "cost":            cost,
                            "lower_bound":     lb,
                            "normalized_cost": cost / lb,
                            "valid":           valid,
                            "error":           None,
                            "classical_time":  classical_time,
                            "quantum_time":    quantum_time,
                            "tour":            tour,
                            "experiment_group": group_name,
                            "preprocessed":    preprocessed,
                        }]

                except Exception as e:
                    traceback.print_exc()
                    rows_to_save = [{
                        "instance":        instance.name,
                        "dimension":       instance.dimension,
                        "clusters":        instance.gtsp_sets,
                        "solver":          solver_name + "_NN2C",
                        "repetition":      rep + 1,
                        "cost":            None,
                        "lower_bound":     lb,
                        "normalized_cost": None,
                        "valid":           False,
                        "error":           str(e),
                        "classical_time":  0,
                        "quantum_time":    0,
                        "tour":            [],
                        "experiment_group": group_name,
                        "preprocessed":    preprocessed,
                    }]
                finally:
                    for row in rows_to_save:
                        results.append(row)
                        saveResults(row, results_folder, filename)

    return results


def runAllExperiments(results_folder: Path, filename: str):
    config = load_config()
    experiments = config.get("experiments", [])

    if not experiments:
        raise ValueError("No experiments defined in config")

    all_results = []
    for experiment in experiments:
        results = runExperiment(experiment, config, results_folder, filename)
        all_results.extend(results)

    return all_results


def plot_all_experiments(csv_path: str, output_dir: Path):
    from Plotting.QuantumPlots import plot_all as simple_plot_all
    simple_plot_all(csv_path, output_dir)


BASELINE_SOLVERS = {"ClassicalGurobiSolver", "ClassicalGLNS"}
BASELINE_CSV = Path(__file__).resolve().parents[1] / "results" / "baseline_data.csv"


def _merge_baseline(csv_path: Path) -> None:
    """Append baseline rows to the experiment CSV if not already present.

    Reads results/baseline_data.csv and adds any (instance, solver, repetition,
    experiment_group) combinations that are not yet in the experiment CSV.
    Skips silently if baseline_data.csv does not exist.
    """
    if not BASELINE_CSV.exists():
        print(f"[Pipeline] baseline_data.csv not found at {BASELINE_CSV}, skipping merge.")
        return

    baseline = pd.read_csv(BASELINE_CSV)

    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        existing_keys = set(
            zip(existing["instance"], existing["solver"],
                existing["repetition"], existing["experiment_group"])
        )
        new_rows = baseline[~baseline.apply(
            lambda r: (r["instance"], r["solver"], r["repetition"], r["experiment_group"])
                      in existing_keys,
            axis=1,
        )]
    else:
        new_rows = baseline

    if new_rows.empty:
        print("[Pipeline] Baseline data already present in CSV, nothing to add.")
        return

    new_rows.to_csv(csv_path, mode="a", header=not csv_path.exists(), index=False)
    print(f"[Pipeline] Merged {len(new_rows)} baseline rows into {csv_path.name}.")


if __name__ == "__main__":
    Randomizer.setSeed(5)
    config = load_config()

    repo_root = Path(__file__).parent.parent
    group_name = config["runName"]
    results_folder = repo_root / "results" / group_name
    results_folder.mkdir(parents=True, exist_ok=True)
    filename = f"all_experiments_{group_name}.csv"
    csv_path = results_folder / filename

    if config["justPlot"]:
        from Plotting.QuantumPlots import plot_solver_quality, plot_raar_simple, plot_raar_distribution
        PLOTS_DIR = results_folder / "plots"
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        plot_solver_quality(
            experiment_folder=results_folder,
            output_dir=PLOTS_DIR,
        )
        plot_raar_simple(
            experiment_folder=results_folder,
            output_dir=PLOTS_DIR,
        )
        plot_raar_distribution(
            experiment_folder=results_folder,
            output_dir=PLOTS_DIR,
        )

    elif config["mergeExperimentResults"]:
        # Merge baseline (Gurobi, GLNS, RandomSearch) into the experiment CSV.
        _merge_baseline(csv_path)
        #         simple_plot_all(csv_path, MERGED_PLOTS_DIR)

    else:
        runAllExperiments(results_folder, filename)

        # Merge baseline (Gurobi, GLNS, RandomSearch) into the experiment CSV.
        _merge_baseline(csv_path)

        #Auto-generate RAAR distribution plots.
        PLOTS_DIR = results_folder / "plots"
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        plot_solver_quality(
            experiment_folder=results_folder,
            output_dir=PLOTS_DIR,
        )
        plot_raar_simple(
            experiment_folder=results_folder,
            output_dir=PLOTS_DIR,
        )
        plot_raar_distribution(
            experiment_folder=results_folder,
            output_dir=PLOTS_DIR,
        )
        print(f"[Pipeline] Plots saved to {PLOTS_DIR}")
