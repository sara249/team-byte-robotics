import copy
import json
import os
import traceback
from pathlib import Path

from tqdm import tqdm

from InputParsing.InstanceParser import readInstance
from InputParsing.PipelineIO import saveResults
from Plotting.QuantumPlots import (
    plot_classical_vs_quantum_time,
    plot_normalized_cost_bar_chart,
    plot_normalized_cost_boxplot,
    plot_normalized_costs,
    plot_normalized_costs_by_dimension_boxplot,
    plot_runtime,
    plot_scaling_behavior,
)
#from Solver.ClassicalGLNS import ClassicalGLNS
from Solver.ClassicalGurobiSolver import ClassicalGurobiSolver
from Solver.ClassicalRandomSearch import ClassicalRandomSearch
from Solver.ClusterDynProgSolver import ClusterDynProgSolver
from Solver.CQAOASolver import CQAOASolver
from Solver.DirectGTSPQuboSolver import DirectGTSPQuboSolver
from Util.ConfigLoader import load_config
from Util.Dataclasses import validateSolution
from Util.NN2_extended import nn2c_get_reducedInstance
from Util.Normalizer import calculateLowerBoundSolutionCost, calculateUpperBoundWorstInterClusterSum
from Util.PlottingUtil import gather_results_by_tokens
from Util.Randomizer import Randomizer


def _check_cqaoa_artifacts(gtsp_problems, repo_root):
    """Validate that pre-computed Ising and metadata files exist for every instance.

    Prints a warning (but does not abort) if any files are missing or dimensions
    are inconsistent.  Errors will surface naturally when CQAOASolver runs.
    """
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


def runPipeline(results_folder: Path, filename: str, use_instance_preprocessing=False):
    config = load_config()
    repo_root = Path(__file__).parent.parent

    dataset_path = repo_root / "Dataset/PreprocessInstances/GTSPLIB_originals/3_20_Nodes"
    tmp_paths = list(dataset_path.rglob("*.tmp"))
    gtsp_problems = [inst for path in tmp_paths if (inst := readInstance(path)) is not None]
    gtsp_problems.sort(key=lambda ins: ins.dimension)

    print(f"[Pipeline] {len(gtsp_problems)} instances loaded from {dataset_path}")

    # _check_cqaoa_artifacts(gtsp_problems, repo_root)

    # --- Configure solvers ---
    # Uncomment any solver you want to include in the benchmark run.
    solvers = [
        # ClassicalSimulatedAnnealing(),
        # ClassicalLocalSearch(),
        # ClassicalGLNS(),
        # ClusterDynProgSolver(),
        # NoonBeanTSPSolver(),
        # DirectGTSPQuboSolver(),   # D-Wave via Luna Quantum
        # DirectGTSPQAOASolver(),   # Sara's QAOA (node encoding, COBYLA)
        # CQAOASolver(), # Teammate's C-QAOA (step×node encoding, XY mixer)
        ClassicalRandomSearch(),
        ClassicalGurobiSolver(),
    ]

    # Solvers that benefit from instance preprocessing (nearest-neighbour reduction)
    _preprocess_solvers = (ClusterDynProgSolver, DirectGTSPQuboSolver, CQAOASolver)

    results = []

    for solver in solvers:
        solver_name = solver.__class__.__name__
        for original_instance in tqdm(gtsp_problems, desc=f"{solver_name}", unit="instance", dynamic_ncols=True):
            instance = copy.deepcopy(original_instance)
            lb      = calculateLowerBoundSolutionCost(instance)
            penalty = 10 * calculateUpperBoundWorstInterClusterSum(instance)

            try:
                if use_instance_preprocessing and isinstance(solver, _preprocess_solvers):
                    instance = nn2c_get_reducedInstance(instance)
                    lb = calculateLowerBoundSolutionCost(instance)

                tour, cost, classical_time, quantum_time = solver.solve(instance, penalty, config)
                valid = validateSolution(tour, instance)

                row = {
                    "instance":        instance.name,
                    "dimension":       instance.dimension,
                    "clusters":        instance.gtsp_sets,
                    "solver":          solver_name,
                    "cost":            cost,
                    "lower_bound":     lb,
                    "normalized_cost": cost / lb,
                    "valid":           valid,
                    "error":           None,
                    "classical_time":  classical_time,
                    "quantum_time":    quantum_time,
                    "tour":            tour,
                }

            except Exception as e:
                traceback.print_exc()
                row = {
                    "instance":        instance.name,
                    "dimension":       instance.dimension,
                    "clusters":        instance.gtsp_sets,
                    "solver":          solver_name+ "_NN2C",
                    "cost":            None,
                    "lower_bound":     lb,
                    "normalized_cost": None,
                    "valid":           False,
                    "error":           str(e),
                    "classical_time":  0,
                    "quantum_time":    0,
                    "tour":            [],
                }
            finally:
                results.append(row)
                saveResults(row, results_folder, filename)

    return results


if __name__ == "__main__":
    Randomizer.setSeed(5)
    config = load_config()
    group  = config["group"]

    results_folder = Path(__file__).parent.parent / "results" / group
    results_folder.mkdir(parents=True, exist_ok=True)
    filename     = "QuantumPipelineResults.csv"
    results_file = results_folder / filename
    print(config["mergeExperimentResults"])
    if config["justPlot"]:
        pass  # fall through to plotting

    elif config["mergeExperimentResults"]:
        print("Success")
        configs = [
            (["preprocess"], "3_5"),   (["preprocess"], "3_20"),   (["preprocess"], "3_105"),
            (["cluster", "subsampling"], "3_5"),
            (["cluster", "subsampling"], "3_20"),
            (["cluster", "subsampling"], "3_105"),
        ]
        MERGED_PLOTS_DIR = Path(__file__).parents[1] / "MERGED_PLOTS_NEW"
        os.makedirs(MERGED_PLOTS_DIR, exist_ok=True)

        for method_tokens, param in configs:
            csv_path = gather_results_by_tokens(
                base_folder=Path(__file__).parents[1]/"results", method_tokens=method_tokens,
                param_token=param, merged_plots_dir=MERGED_PLOTS_DIR,
            )
            print(csv_path)


            if csv_path:
                name = f"{'_'.join(method_tokens)}_{param}"
                for fn in [plot_scaling_behavior, plot_runtime,
                           plot_normalized_costs_by_dimension_boxplot,
                           plot_normalized_cost_bar_chart,
                           plot_classical_vs_quantum_time,
                           plot_normalized_cost_boxplot,
                           plot_normalized_costs]:
                    fn(csv_path, MERGED_PLOTS_DIR, name)

    else:
        results = runPipeline(results_folder, filename,
                              use_instance_preprocessing=config["preprocessing"])

        if not results_file.is_file():
            raise RuntimeError(f"No results written: {results_file}")

    # Always plot (unless merging, which plots inline above)
    if not config["mergeExperimentResults"] and results_file.is_file():
        plot_normalized_costs(results_file.name, results_folder)
        plot_runtime(results_file.name, results_folder)
        plot_normalized_costs_by_dimension_boxplot(results_file.name, results_folder)
        plot_normalized_cost_bar_chart(results_file.name, results_folder)
        plot_classical_vs_quantum_time(results_file.name, results_folder)
        plot_scaling_behavior(results_file.name, results_folder)
        plot_normalized_cost_boxplot(results_file.name, results_folder)
