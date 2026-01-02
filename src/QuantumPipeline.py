from pathlib import Path
from tqdm import tqdm

from InputParsing.InstanceParser import readInstance
from Optimization.SimulatedAnnealing import simulatedAnnealing_simple
from Plotting.QuantumPlots import plot_normalized_costs
from QuboSolver.ClusterDynProgSolver import ClusterDynProgSolver
from QuboSolver.DirectGTSPQuboSolver import DirectGTSPQuboSolver
from Util.Normalizer import calculateLowerBoundSolutionCost

import traceback
from Util.Dataclasses import validateSolution
from Util.Randomizer import Randomizer


def run_classical_baselines(instance, lb,  results):
    """
    Runs GLNS and Simulated Annealing on one instance
    and appends results to the shared results list.
    """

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
    gtsp_problems = [problem for problem in gtsp_problems if problem.dimension <50]

    solvers = [
        DirectGTSPQuboSolver(),
        #NoonBeanTSPSolver(), # Doesnt work yet. Still has a fatal bug
        ClusterDynProgSolver(),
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
        for solver in solvers:
            try:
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
                print("\n" + "!" * 80)
                print("SOLVER FAILURE")
                print(f"Instance : {instance.name}")
                print(f"Solver   : {solver.__class__.__name__}")
                print("-" * 80)
                traceback.print_exc()
                print("!" * 80 + "\n")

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
                })
        run_classical_baselines(instance, lb, results)
    return results


if __name__=="__main__":
    Randomizer.setSeed(0)
    results = runPipeline()
    plot_normalized_costs(results)
