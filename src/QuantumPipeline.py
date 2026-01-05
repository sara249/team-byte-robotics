import os
from pathlib import Path
from tqdm import tqdm

from InputParsing.InstanceParser import readInstance
from InputParsing.PipelineIO import readResults, saveResults
from Optimization.SimulatedAnnealing import simulatedAnnealing_simple
from Plotting.QuantumPlots import plot_normalized_costs
from QuboSolver.ClusterDynProgSolver import ClusterDynProgSolver
from QuboSolver.DirectGTSPQuboSolver import DirectGTSPQuboSolver
from QuboSolver.NoonBeanTSPSolver import NoonBeanTSPSolver
from Util.Normalizer import calculateLowerBoundSolutionCost

import traceback
from Util.Dataclasses import validateSolution
from Util.Randomizer import Randomizer
from pathlib import Path




def run_classical_baselines(instance, lb,  results):
    # -------------------------
    # Simulated Annealing
    # -------------------------
    try:
        cost, tour = simulatedAnnealing_simple(instance)
        valid = validateSolution(tour, instance)

        results.append({
            "instance": instance.name,
            "dimension": instance.dimension,
            "clusters": instance.gtsp_sets,
            "solver": "Simulated Annealing",
            "cost": cost,
            "lower_bound": lb,
            "normalized_cost": cost / lb,
            "valid": valid,
        })

    except Exception:
        print("\n" + "!" * 80)
        print("SOLVER FAILURE: Simulated Annealing")
        print(f"Instance: {instance.name}")
        traceback.print_exc()
        print("!" * 80 + "\n")


def runPipeline():
    dataset_path = Path("/home/michael/PycharmProjects/QCP_Byte_Robotics/Dataset/GTSPLIB")
    gtsp_problems = [
        readInstance(path)
        for path in dataset_path.rglob("*.tmp")
        if readInstance(path) is not None
    ]
    gtsp_problems.sort(key=calculateLowerBoundSolutionCost)
    gtsp_problems = [problem for problem in gtsp_problems if problem.dimension <20] # Uncomment this line for full GTSPLIB

    solver_classes = [
        DirectGTSPQuboSolver,
        NoonBeanTSPSolver, # Has fatal Bug
        ClusterDynProgSolver,
    ]

    results = []


    for instance in tqdm(
        gtsp_problems,
        desc="Solving GTSP instances",
        unit="instance",
        dynamic_ncols=True,
    ):
        lb = calculateLowerBoundSolutionCost(instance)
        penalty = sum(
            sorted(
                [w for row in instance.edge_weights for w in row],
                reverse=True
            )
        )
        for SolverClass in solver_classes:
            try:
                solver = SolverClass() # This is in here just in case the construction of the solver already fails
                tour, cost = solver.solve(instance, penalty)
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
                })
            except Exception as e:
                results.append({
                    "instance": instance.name,
                    "dimension": instance.dimension,
                    "clusters": instance.gtsp_sets,
                    "solver": solver.__class__.__name__,
                    "cost": None,
                    "lower_bound": lb,
                    "normalized_cost": None,
                    "valid": False,
                    "error": e.__class__.__name__,
                })
        run_classical_baselines(instance, lb, results)
    return results


if __name__=="__main__":
    Randomizer.setSeed(0)
    results = runPipeline()
    saveResults(results, filename="QuantumPipelineResults.csv")
    print(readResults(filename="QuantumPipelineResults.csv"))
    plot_normalized_costs("QuantumPipelineResults.csv", location=Path(__file__).parent.parent / "results" )
