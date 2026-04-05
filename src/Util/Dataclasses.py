import logging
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
        cost += instance.edge_weights[solution[i]][solution[i+1]]

    cost += instance.edge_weights[solution[-1]][solution[0]]
    return cost

def validateSolution(solution: List, instance: GTSPInstance) -> bool:

    # Check duplicates and validates edges
    visited = set()
    for i in range(len(solution)):
        u = solution[i]

        # check if node has already been visited
        if u in visited:
            raise ValueError(f"Node is visited twice: {u}", solution, instance.name)
        visited.add(u)

        # edge validity check
        v = solution[(i + 1) % len(solution)]
        if instance.edge_weights[u][v] == 0:
            raise ValueError(f"Zero edge has been traversed: {u} -> {v}; Solution: {solution}", instance.name)

    # This checks if every cluster has been visited exactly once
    for cluster in instance.gtsp_set_section:
        represented = False
        for node in cluster:
            if node in solution:
                if represented: # This cluster has already been visited
                    raise ValueError(f"Cluster {cluster} has been visited twice {solution}.", instance.name)
                represented = True
        if represented == False:
            raise ValueError(f"Cluster {cluster} is not represented in the solution {solution}.", instance.name)


    if len(solution) == 0:
        raise ValueError("Empty solution is not a valid tour.", instance.name)

    succ = {}
    for i in range(len(solution)):
        u = solution[i]
        v = solution[(i + 1) % len(solution)]
        succ[u] = v

    start = solution[0]
    seen_cycle = set()
    cur = start

    # Walk exactly len(solution) steps
    for _ in range(len(solution)):
        if cur in seen_cycle:
            raise ValueError(
                f"Tour closes too early (subcycle detected). Seen={seen_cycle}, start={start}",
                instance.name
            )
        seen_cycle.add(cur)
        cur = succ[cur]

    # After exactly N steps, we must be back at start
    if cur != start:
        raise ValueError(
            f"Tour does not return to start after full traversal. Ended at {cur}, expected {start}.",
            instance.name
        )

    # And the cycle must include every node in the solution
    if seen_cycle != set(solution):
        missing = set(solution) - seen_cycle
        extra = seen_cycle - set(solution)
        raise ValueError(
            f"Solution is not one single cycle over all nodes. Missing={missing}, Extra={extra}",
            instance.name
        )


    return True

def printInstanceToConsole(instance: GTSPInstance):
        print(f"NAME: {instance.name}")
        print(f"TYPE: {instance.problem_type}")
        print(f"COMMENT: {instance.comment}")
        print(f"DIMENSION: {instance.dimension}")
        print(f"GTSP_SETS: {instance.gtsp_sets}")
        print(f"EDGE_WEIGHT_TYPE: {instance.edge_weight_type}")
        print(f"EDGE_WEIGHT_FORMAT: {instance.edge_weight_format}")
        print("EDGE_WEIGHT_SECTION")
        for row in instance.edge_weights:
            print(" ".join(str(x) for x in row))
        print("GTSP_SET_SECTION")
        for idx, cluster in enumerate(instance.gtsp_set_section):
            nodes = " ".join(str(x) for x in cluster)
            print(f"{idx + 1} {nodes} -1")
        print("EOF")