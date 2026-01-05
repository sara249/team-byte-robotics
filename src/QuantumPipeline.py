from tqdm import tqdm

from InputParsing.InstanceParser import readInstance
from InputParsing.PipelineIO import readResults, saveResults
from Plotting.QuantumPlots import plot_normalized_costs
from Solver.ClassicalSimulatedAnnealing import ClassicalSimulatedAnnealing
from Solver.ClusterDynProgSolver import ClusterDynProgSolver
from Solver.DirectGTSPQuboSolver import DirectGTSPQuboSolver
from Solver.NoonBeanTSPSolver import NoonBeanTSPSolver
from Util.Normalizer import calculateLowerBoundSolutionCost

import traceback
from Util.Dataclasses import validateSolution
from Util.Randomizer import Randomizer
from pathlib import Path


def runPipeline():
    dataset_path = Path("/home/michael/PycharmProjects/QCP_Byte_Robotics/Dataset/GTSPLIB")
    gtsp_problems = [
        readInstance(path)
        for path in dataset_path.rglob("*.tmp")
        if readInstance(path) is not None
    ]
    gtsp_problems.sort(key=calculateLowerBoundSolutionCost)
    gtsp_problems = [problem for problem in gtsp_problems if problem.dimension < 50] # Uncomment this line for full GTSPLIB

    solvers = [
        DirectGTSPQuboSolver(),
        NoonBeanTSPSolver(), # Has fatal Bug
        ClusterDynProgSolver(),
        ClassicalSimulatedAnnealing(),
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
                    "error": None,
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
                })
    return results


if __name__=="__main__":
    Randomizer.setSeed(5)
    results = runPipeline()
    saveResults(results, filename="QuantumPipelineResults.csv")
    #print(readResults(filename="QuantumPipelineResults.csv"))
    plot_normalized_costs("QuantumPipelineResults.csv", location=Path(__file__).parent.parent / "results" )
