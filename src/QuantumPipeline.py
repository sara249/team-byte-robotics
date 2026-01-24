import copy

from tqdm import tqdm

from InputParsing.InstanceParser import readInstance
from InputParsing.PipelineIO import readResults, saveResults
from Plotting.LogWandb import initialize_run_wandb
from Plotting.QuantumPlots import plot_normalized_costs, plot_runtime
#from Solver.ClassicalLocalSearch import ClassicalLocalSearch
#from Solver.ClassicalSimulatedAnnealing import ClassicalSimulatedAnnealing
#from Solver.ClusterDynProgSolver import ClusterDynProgSolver
#from Solver.DirectGTSPQuboSolver import DirectGTSPQuboSolver
#from Solver.NoonBeanTSPSolver import NoonBeanTSPSolver
from Solver.QAOAGTSPSolver import QAOAGTSPSolver

from Util.Normalizer import calculateLowerBoundSolutionCost
from Util.ConfigLoader import load_config

import traceback
from Util.Dataclasses import validateSolution
from Util.Randomizer import Randomizer
from pathlib import Path
import json 



def runPipeline():
    config = load_config()
    dataset_path = Path(__file__).parent.parent / "Dataset"/"QAOA_instances"
    #dataset_path = Path(__file__).parent.parent / "Dataset"/"GTSPLIB"
    group = config["group"]

    gtsp_problems = [
        readInstance(path)
        for path in dataset_path.rglob("*.tmp")
        if readInstance(path) is not None
    ]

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
    ]

    results = []

    for solver in solvers:
        wandb_run = initialize_run_wandb(
        config,
        solver.__class__.__name__,
        group,
    ) # TODO check that WandB is logging correctly, implement logs for new quantum solvers
        for instance in tqdm(
            gtsp_problems,
            desc=f"Solving GTSP instances with {solver.__class__.__name__}",
            unit="instance",
            dynamic_ncols=True,
        ):
            lb = calculateLowerBoundSolutionCost(instance)
            penalty = sum(
                sorted(
                    [w for row in instance.edge_weights for w in row],
                    reverse=True,
                )
            )

            try:
                newInstance = copy.deepcopy(instance)
                tour, cost, classical_time, quantum_time = solver.solve(newInstance, penalty, config, wandb_run)
                valid = validateSolution(tour, instance)

                results.append({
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
                })

            except Exception as e:
                traceback.print_exc()
                results.append({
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
                })

    return results

if __name__=="__main__":
    Randomizer.setSeed(5)
    justPlot = False
    if justPlot:
        plot_normalized_costs("QuantumPipelineResults.csv", Path(__file__).parent.parent / "results")
        plot_runtime("QuantumPipelineResults.csv", Path(__file__).parent.parent / "results")
    else:
        results = runPipeline()
        if (Path(__file__).parent.parent / "results" / "QuantumPipelineResults.csv").is_file():
            (Path(__file__).parent.parent / "results" / "QuantumPipelineResults.csv").unlink(missing_ok=True)
        saveResults(results, filename="QuantumPipelineResults.csv")
        #print(readResults(filename="QuantumPipelineResults.csv"))
        plot_normalized_costs("QuantumPipelineResults.csv", Path(__file__).parent.parent / "results")
        plot_runtime("QuantumPipelineResults.csv", Path(__file__).parent.parent / "results")