import copy
from fileinput import filename

from tqdm import tqdm

from InputParsing.InstanceParser import readInstance
from InputParsing.PipelineIO import readResults, saveResults
<<<<<<< HEAD
from Plotting.LogWandb import initialize_run_wandb
from Plotting.QuantumPlots import plot_normalized_costs, plot_runtime
#from Solver.ClassicalLocalSearch import ClassicalLocalSearch
#from Solver.ClassicalSimulatedAnnealing import ClassicalSimulatedAnnealing
#from Solver.ClusterDynProgSolver import ClusterDynProgSolver
#from Solver.DirectGTSPQuboSolver import DirectGTSPQuboSolver
#from Solver.NoonBeanTSPSolver import NoonBeanTSPSolver
from Solver.QAOAGTSPSolver import QAOAGTSPSolver

from Util.Normalizer import calculateLowerBoundSolutionCost
=======
from Plotting.QuantumPlots import plot_normalized_costs, plot_runtime, plot_normalized_costs_by_dimension_boxplot
from Solver.ClassicalLocalSearch import ClassicalLocalSearch
from Solver.ClassicalSimulatedAnnealing import ClassicalSimulatedAnnealing
from Solver.ClusterDynProgSolver import ClusterDynProgSolver
from Solver.DirectGTSPQuboSolver import DirectGTSPQuboSolver
from Solver.NoonBeanTSPSolver import NoonBeanTSPSolver
from Solver.DirectGTSPQAOASolver import DirectGTSPQAOASolver
#from Solver.DirectGTSPQAOASolver import DirectGTSPQAOASolver
from Util.Normalizer import calculateLowerBoundSolutionCost, calculateUpperBoundWorstInterClusterSum
>>>>>>> origin/dev
from Util.ConfigLoader import load_config

import traceback
from Util.Dataclasses import validateSolution
from Util.Randomizer import Randomizer
from pathlib import Path
import json 




def runPipeline(results_folder: Path, filename: str):
    config = load_config()
<<<<<<< HEAD
    dataset_path = Path(__file__).parent.parent / "Dataset"/"QAOA_instances"
    #dataset_path = Path(__file__).parent.parent / "Dataset"/"GTSPLIB"
    group = config["group"]
=======
    dataset_path = Path(__file__).parent.parent / "Dataset/Cluster_subsample_Instances/3_5_Nodes"
>>>>>>> origin/dev

    gtsp_problems = [
        inst
        for path in dataset_path.rglob("*.tmp")
        if (inst := readInstance(path)) is not None
    ]

<<<<<<< HEAD
        # --- QAOA: existieren ising/meta und passen Dimensionen? ---
    repo_root = Path(__file__).parent.parent
    ising_dir = repo_root / "src" / "Solver" / "QAOA" / "Data" / "isings"
    meta_dir  = repo_root / "src" / "Solver" / "QAOA" / "Data" / "meta"

    missing = []
    mismatch = []

    for ins in gtsp_problems:
        inst_id = Path(str(ins.name)).stem
        ising_path = ising_dir / f"{inst_id}.ising.json"
        meta_path  = meta_dir  / f"{inst_id}.problem_meta.json"

        if not ising_path.is_file():
            missing.append(f"missing ising: {ising_path}")
            continue
        if not meta_path.is_file():
            missing.append(f"missing meta:  {meta_path}")
            continue

        try:
            ising_n = int(json.loads(ising_path.read_text(encoding="utf-8"))["n"])
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            expected = int(meta["n_nodes"]) * int(meta["n_steps"])

            if ising_n != expected:
                mismatch.append(
                    f"{inst_id}: ising.n={ising_n} != dimension*clusters={ins.dimension}*{len(ins.gtsp_sets)}={expected}"
                )
        except Exception as e:
            mismatch.append(f"{inst_id}: could not validate ising/meta dimensions ({e})")


    if missing or mismatch:
        parts = []
        if missing:
            parts.append("QAOA artifacts missing:\n  - " + "\n  - ".join(missing[:50]))
        if mismatch:
            parts.append("QAOA dimension mismatch:\n  - " + "\n  - ".join(mismatch[:50]))
        raise RuntimeError("\n\n".join(parts))


    gtsp_problems.sort(key=calculateLowerBoundSolutionCost)

    gtsp_problems = gtsp_problems[0:10]
    #gtsp_problems = [ins for ins in gtsp_problems if ins.dimension < 20]
    solvers = [
        #DirectGTSPQuboSolver(),
        #ClusterDynProgSolver(),
        #NoonBeanTSPSolver(),
        QAOAGTSPSolver(),

        #ClassicalLocalSearch(),
=======
    # keep only small instances
    #gtsp_problems = [
    #    inst for inst in gtsp_problems
    #    if inst.dimension <= 4
    #]

    gtsp_problems.sort(key=calculateLowerBoundSolutionCost)

    #only use 1 instance
    #gtsp_problems = gtsp_problems[0:1]
    #gtsp_problems = [ins for ins in gtsp_problems if ins.dimension < 20]

    solvers = [
        ClusterDynProgSolver(),
        DirectGTSPQuboSolver(),
        #ClassicalSimulatedAnnealing(),
        ClassicalLocalSearch(),
        #DirectGTSPQAOASolver()

>>>>>>> origin/dev
    ]

    results = []

    for solver in solvers:
        for instance in tqdm(
            gtsp_problems,
            desc=f"Solving GTSP instances with {solver.__class__.__name__}",
            unit="instance",
            dynamic_ncols=True,
        ):
            lb = calculateLowerBoundSolutionCost(instance)

            # TODO: Prove that this is an upper bound for solution cost
            penalty = 10 * calculateUpperBoundWorstInterClusterSum(instance)

            # Proof: most expensive valid tour costs at most the edge weight of the k+1 most expensive edges
            # => Therefore the cheapest invalid solution (violating any cosntraint must at least cost more than the most expensive valid tour)
            # The cheapest invalid tour is (K + 1) * 0 since a zero edge weight is a lower bound for all edges.
            # Therefore 0 + penalty must be greater than most expensive valid tour.
            # sum over #gtspsets

            try:
                tour, cost, classical_time, quantum_time = solver.solve(instance, penalty, config)
                valid = validateSolution(tour, instance)

                row = {
                    "instance": instance.name,
                    "dimension": instance.dimension,
                    "clusters": instance.gtsp_sets,
                    "solver": solver.__class__.__name__,
                    "cost": cost,
                    "lower_bound": lb,
                    "normalized_cost": cost / lb,
                    "valid": valid,
                    "error": None,
                    "classical_time": classical_time,
                    "quantum_time": quantum_time,
                    "tour": tour,
                }

            except Exception as e:
                traceback.print_exc()
                row = {
                    "instance": instance.name,
                    "dimension": instance.dimension,
                    "clusters": instance.gtsp_sets,
                    "solver": solver.__class__.__name__,
                    "cost": None,
                    "lower_bound": lb,
                    "normalized_cost": None,
                    "valid": False,
                    "error": str(e),
                    "classical_time": 0,
                    "quantum_time": 0,
                    "tour": [],
                }
            finally:
                results.append(row)
                saveResults(row, results_folder, filename)
    return results

if __name__ == "__main__":
    Randomizer.setSeed(5)
    config = load_config()
    group = config["group"]
    justPlot = config["justPlot"]
    #justPlot = False

    # Base results folder for this group (relative to current working directory)
    results_folder = Path(__file__).parent.parent/ "results" / group
    results_folder.mkdir(parents=True, exist_ok=True)  # ensure folder exists
    filename = "QuantumPipelineResults.csv"
    results_file = results_folder / filename

    if justPlot:
        plot_normalized_costs(results_file.name, results_folder)
        plot_runtime(results_file.name, results_folder)
        plot_normalized_costs_by_dimension_boxplot("QuantumPipelineResults.csv", results_folder)
    else:
        # Remove old results file if it exists
        if results_file.is_file():
            results_file.unlink(missing_ok=True)

        results = runPipeline(results_folder, filename)


        # Plot results
        plot_normalized_costs("QuantumPipelineResults.csv", results_folder)
        plot_runtime("QuantumPipelineResults.csv", results_folder)
        plot_normalized_costs_by_dimension_boxplot("QuantumPipelineResults.csv", results_folder)