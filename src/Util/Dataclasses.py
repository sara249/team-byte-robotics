from dataclasses import dataclass
from typing import List
from pathlib import Path



# See https://www.cs.rhul.ac.uk/home/zvero/GTSPLIB/ for instance format
# Instances are named using the following convention: "Xname", where "X" is the number of clusters and "name" is the name of the original TSPLIB instance.
@dataclass
class GTSPInstance:
    name: str
    problem_type: str
    comment: str
    dimension: int
    gtsp_sets: int
    edge_weight_type: str
    edge_weight_format: str
    edge_weights: List[List[int]]
    gtsp_set_section: List[List[int]]
    filepath: Path

def calculateSolutionCost(solution: List, instance: GTSPInstance):
    #print("Test", validateSolution(solution, instance))
    cost = 0
    for i in range(len(solution)-1):
        cost += instance.edge_weights[solution[i]-1][solution[i+1]-1]

    cost += instance.edge_weights[solution[-1]][solution[0]]
    return cost

def validateSolution(solution: List, instance: GTSPInstance) -> bool:
    for i in range(len(solution)-1):
        if instance.edge_weights[solution[i]][solution[i+1]] == 0:
            raise ValueError(f"SOLUTIOn 0 {solution}, {instance.name}")
            return False

    return True

