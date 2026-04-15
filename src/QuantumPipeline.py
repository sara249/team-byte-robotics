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
from Plotting.QuantumPlots import (
    plot_all,
    plot_raar_best_vs_expected,
    plot_p_optimal_vs_dimension,
    plot_raar_cdf_per_instance,
)
from Solver.ClassicalGLNS import ClassicalGLNS
from Solver.ClassicalGurobiSolver import ClassicalGurobiSolver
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

SOLVER_MAP = {
    "ClassicalRandomSearch": ClassicalRandomSearch,
    "ClassicalGurobiSolver": ClassicalGurobiSolver,
    "ClassicalGLNS": ClassicalGLNS,
    "ClassicalLocalSearch": ClassicalLocalSearch,
    "ClassicalSimulatedAnnealing": ClassicalSimulatedAnnealing,
    "CQAOASolver": CQAOASolver,
    "DirectGTSPQAOASolver": DirectGTSPQAOASolver,
    "DirectGTSPQuboSolver": DirectGTSPQuboSolver,
}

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
    dataset_path = experiment_config["dataset_path"]
    use_instance_preprocessing = experiment_config.get("preprocessing", False)
    group_name = experiment_config["group"]

    tmp_paths = list(Path(dataset_path).rglob("*.tmp"))
    gtsp_problems = [inst for path in tmp_paths if (inst := readInstance(path)) is not None]
    gtsp_problems.sort(key=lambda ins: ins.dimension)

    print(f"[Pipeline] {len(gtsp_problems)} instances loaded from {dataset_path}")
    print(f"[Pipeline] Group: {group_name}, Preprocessing: {use_instance_preprocessing}")

    solvers = _load_solvers_from_config(config)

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

                try:
                    if use_instance_preprocessing and isinstance(solver, _preprocess_solvers): # the quantum solvers always have preprocessed instances. Pass the gtsplib original if preprocessing shoudl be active.
                        instance = nn2c_get_reducedInstance(instance)
                        lb = calculateLowerBoundSolutionCost(instance)
                        preprocessed = True

                    tour, cost, classical_time, quantum_time = solver.solve(instance, penalty, config)
                    valid = validateSolution(tour, instance)

                    row = {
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
                        # C-QAOA distribution metrics (None for all other solvers)
                        "p_optimal":              None,
                        "cost_expected_feasible": None,
                        "feasible_distribution":  None,
                    }

                    # Merge C-QAOA shot-distribution metrics if the solver produced them
                    dist_metrics = getattr(solver, "last_distribution_metrics", None)
                    if dist_metrics is not None:
                        row.update(dist_metrics)

                except Exception as e:
                    traceback.print_exc()
                    row = {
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
                    }
                finally:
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


if __name__ == "__main__":
    Randomizer.setSeed(5)
    config = load_config()

    repo_root = Path(__file__).parent.parent
    results_folder = repo_root / "results"
    results_folder.mkdir(parents=True, exist_ok=True)
    group_name = config["group"]
    filename = f"all_experiments_{group_name}.csv"
    csv_path = results_folder / filename

    if config["justPlot"]:
        PLOTS_DIR = repo_root / "plots"/ "PLOTS_ALL_EXPERIMENTS"
        os.makedirs(PLOTS_DIR, exist_ok=True)
        plot_all_experiments(str(csv_path), PLOTS_DIR)

        DIST_PLOTS_DIR = repo_root / "plots" / "CQAOA_DISTRIBUTION"
        os.makedirs(DIST_PLOTS_DIR, exist_ok=True)
        plot_raar_best_vs_expected(str(csv_path), DIST_PLOTS_DIR)
        plot_p_optimal_vs_dimension(str(csv_path), DIST_PLOTS_DIR)
        plot_raar_cdf_per_instance(str(csv_path), DIST_PLOTS_DIR)

    elif config["mergeExperimentResults"]:
        configs = [
            (["preprocess"], "3_5"),   (["preprocess"], "3_20"),   (["preprocess"], "3_105"),
            (["cluster", "subsampling"], "3_5"),
            (["cluster", "subsampling"], "3_20"),
            (["cluster", "subsampling"], "3_105"),
        ]
        MERGED_PLOTS_DIR = repo_root / "plots" / "MERGED_PLOTS_NEW"
        os.makedirs(MERGED_PLOTS_DIR, exist_ok=True)

        from Plotting.QuantumPlots import plot_all as simple_plot_all
        for method_tokens, param in configs:
            csv_path = gather_results_by_tokens(
                base_folder=repo_root / "results", method_tokens=method_tokens,
                param_token=param, merged_plots_dir=MERGED_PLOTS_DIR,
            )
            print(csv_path)
            if csv_path:
                simple_plot_all(csv_path, MERGED_PLOTS_DIR)

    else:
        all_results = runAllExperiments(results_folder, filename)
        print(f"Ran {len(all_results)} total experiment results")
