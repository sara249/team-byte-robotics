from pathlib import Path

import dimod
import neal
import numpy as np

from InputParsing.InstanceParser import readInstance
from Util.Dataclasses import GTSPInstance, calculateSolutionCost, validateSolution
from Util.Normalizer import calculateLowerBoundSolutionCost


def build_gtsp_qubo(instance: GTSPInstance):
    N = instance.dimension
    K = instance.gtsp_sets
    D = instance.edge_weights
    clusters = instance.gtsp_set_section

    all_edges = [w for row in D for w in row]
    K_largest = sorted(all_edges, reverse=True)[:K]
    PenaltyFactor = sum(K_largest)+1

    QUBO = np.zeros((N * K, N * K)) # A solution is encoded in a N*K matrix. Therefore the QUBO has (N*K)² entries

    # Notice that the loops using i and j are used to calculate all possible combinations for a specific solution step configuration.

    def idx(stepInSolution, node):
        return stepInSolution * N + node # Row based collapse of the matrix

    # Cost function: Add the edge weights to the correct variables
    for currentNodeInSolution in range(K):
        # Do modulo to go back to the beginning
        nextInSolution = (currentNodeInSolution + 1) % K

        # Now for all nodes: compute what it costs if they are chosen at this step and any other node is chosen at the next step
        for i in range(N):
            for j in range(N):
                QUBO[idx(currentNodeInSolution, i), idx(nextInSolution, j)] += D[i][j]

    # Constraint 1: Exactly one node must be visited at a single step of total K steps in the solution.
    for currentNodeInSolution in range(K):
        nodesAtThisStepInSolution = [idx(currentNodeInSolution, i) for i in range(N)]
        for u in nodesAtThisStepInSolution:
            QUBO[u, u] -= PenaltyFactor
        for i in range(len(nodesAtThisStepInSolution)):
            for j in range(i + 1, len(nodesAtThisStepInSolution)):
                QUBO[nodesAtThisStepInSolution[i], nodesAtThisStepInSolution[j]] += PenaltyFactor

    # Constraint 2: Each cluster must be visited exactly once in the solution
    for currentStepInSolution in range(K):
        for nextStepInSolution in range(currentStepInSolution + 1, K):
            for cluster in clusters: # Nodes in the clusters are indexed starting with 0 in GTSPinstances. Therefore they directly map on the QUBO indexes.
                for u in cluster:
                    for v in cluster:
                        QUBO[idx(currentStepInSolution, u), idx(nextStepInSolution, v)] += PenaltyFactor

    # Constraint 3: If edge weights are zero they should not be selected, since they do not exist!
    for c in range(K):
        c_next = (c + 1) % K
        for i in range(N):
            for j in range(N):
                if D[i][j] == 0 and i != j:
                    u = idx(c, i)
                    v = idx(c_next, j)
                    QUBO[min(u, v), max(u, v)] += PenaltyFactor

    return QUBO

def decodeSolutionVector(x: np.ndarray, instance: GTSPInstance):
    N = instance.dimension
    K = instance.gtsp_sets

    tour = []
    for stepInSolution in range(K):
        row = x[stepInSolution * N:(stepInSolution + 1) * N]
        tour.append(int(np.argmax(row))) # Argmax picks the largest number ergo the one in this row.

    return tour

def solve_qubo(Q, num_reads=1):
    n = Q.shape[0]
    Q_dict = {(i, j): Q[i, j] for i in range(n) for j in range(i, n) if Q[i, j] != 0}
    bqm = dimod.BinaryQuadraticModel.from_qubo(Q_dict)
    sampler = neal.SimulatedAnnealingSampler()
    sampleset = sampler.sample(bqm, num_reads=num_reads)
    best = sampleset.first
    x = np.array([best.sample[i] for i in range(n)], dtype=int)
    return x, best.energy


def validateSolutionVector(x, instance):
    N = instance.dimension
    K = instance.gtsp_sets
    for stepInSolution in range(K):
        row = x[stepInSolution * N:(stepInSolution + 1) * N]
        if sum(row) != 1:
            raise ValueError(f"Solution is invalid! row:{row}; x: {x}")

    return True


if __name__ == "__main__":
    dataset_path = Path("/home/michael/PycharmProjects/QCP_Byte_Robotics/Dataset/GTSPLIB/")  # Path(config["dataset_path"])
    gtsp_problems = [readInstance(path) for path in dataset_path.rglob("*.tmp") if readInstance(path) is not None]
    gtsp_problems.sort(key=calculateLowerBoundSolutionCost)
    for instance in gtsp_problems:
        if instance.dimension > 100: continue # TODO: remove this line, only for dev purposes
        print()
        print("==================================SOLVING==================================")
        print("N: ", instance.dimension)
        print("K: ", instance.gtsp_sets)
        Q = build_gtsp_qubo(instance)

        x_best, energy = solve_qubo(Q)
        validateSolutionVector(x_best, instance)
        print(x_best, ":", energy)
        tour = decodeSolutionVector(x_best, instance)
        valid = validateSolution(tour, instance)

        cost = calculateSolutionCost(tour, instance)

        print("Energy:", energy)
        print("Tour:", tour)
        print("Cost:", cost)
        print("LB: ", calculateLowerBoundSolutionCost(instance))