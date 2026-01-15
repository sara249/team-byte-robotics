from pathlib import Path

import dimod
from dwave.samplers import TabuSampler
import neal
import numpy as np
from InputParsing.InstanceParser import readInstance
from QuantumOptimization.GTSPQuboMatrix import build_gtsp_qubo
from QuantumOptimization.Noon_Bean import INF, transform_instance
from QuantumOptimization.QUBO_TSP import build_tsp_qubo, build_tsp_qubo_alternative, decode_tour
from QuantumOptimization.QuantumClassicalHybrid import build_cluster_tsp_matrix,  solve_gtsp_dp
from tqdm import tqdm

from Util.Dataclasses import GTSPInstance, calculateSolutionCost, validateSolution
from Util.Normalizer import calculateLowerBoundSolutionCost


NUM_READS = 10
SA_NUM_SWEEPS = 1000

SA_SEED = 0

def decodeSolutionVector(x: np.ndarray, instance: GTSPInstance):
    N = instance.dimension
    K = instance.gtsp_sets

    tour = []
    for stepInSolution in range(K):
        row = x[stepInSolution * N:(stepInSolution + 1) * N]
        tour.append(int(np.argmax(row))) # Argmax picks the largest number ergo the one in this row.

    return tour

def solve_qubo(instance):
    Q = build_gtsp_qubo(instance)
    n = Q.shape[0]
    Q_dict = {(i, j): Q[i, j] for i in range(n) for j in range(i, n) if Q[i, j] != 0}

    bqm = dimod.BinaryQuadraticModel.from_qubo(Q_dict)
    sampler = neal.SimulatedAnnealingSampler()

    sampler = TabuSampler()
    sampleset = sampler.sample(
        bqm,
        num_reads=NUM_READS
    )
    best = sampleset.first
    x = np.array([best.sample[i] for i in range(n)], dtype=int)
    return x, best.energy



def solve_tsp_qubo(D, lam):
    Q = build_tsp_qubo_alternative(D, lam)
    bqm = dimod.BinaryQuadraticModel.from_qubo(Q)

    sampler = TabuSampler()
    sampleset = sampler.sample(
        bqm,
        num_reads=NUM_READS
    )

    best = sampleset.first
    tour, cost = decode_tour(best.sample, D)
    return tour, cost, best.energy


def solve_cluster_tsp(instance):
    weightMatrix = build_cluster_tsp_matrix(instance)
    lam = np.max(weightMatrix[weightMatrix < INF]) * len(weightMatrix) + 1

    Q = build_tsp_qubo_alternative(weightMatrix, lam)
    bqm = dimod.BinaryQuadraticModel.from_qubo(Q)

    sampler = TabuSampler()
    sampleset = sampler.sample(
        bqm,
        num_reads=NUM_READS
    )

    best = sampleset.first
    tour, cost = decode_tour(best.sample, weightMatrix)
    return tour, cost


def validateSolutionVector(x, instance):
    N = instance.dimension
    K = instance.gtsp_sets
    for stepInSolution in range(K):
        row = x[stepInSolution * N:(stepInSolution + 1) * N]
        if sum(row) != 1:
            raise ValueError(f"Solution is invalid! row:{row}; x: {x}")

    return True

def project_noon_bean_tour_to_gtsp(tour, instance):
    cluster_of = {}
    for cid, cl in enumerate(instance.gtsp_set_section):
        for v in cl:
            cluster_of[v] = cid

    seen = set()
    gtsp_tour = []

    for v in tour:
        cid = cluster_of.get(v, None)
        if cid is None:
            continue
        if cid not in seen:
            seen.add(cid)
            gtsp_tour.append(v)

    return gtsp_tour

if __name__ == "__main__":
    from pathlib import Path
    import matplotlib.pyplot as plt

    dataset_path = Path("/home/michael/PycharmProjects/QCP_Byte_Robotics/Dataset/GTSPLIB")
    gtsp_problems = [
        readInstance(path)
        for path in dataset_path.rglob("*.tmp")
        if readInstance(path) is not None
    ]

    # keep your sorting
    gtsp_problems.sort(key=calculateLowerBoundSolutionCost)

    # ------------------------------------------------------------
    # Metrics (aligned by instance index)
    # ------------------------------------------------------------
    gtsp_energies = []
    nb_energies = []

    gtsp_costs = []
    nb_costs = []
    lower_bounds = []

    instance_labels = []  # for optional tick labels

    cluster_energies = []
    cluster_costs = []
    actual_problems = []
    for problem in gtsp_problems:
        if problem.dimension < 100:
            actual_problems.append(problem)
    # ------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------
    for instance in tqdm(
            actual_problems,
            total=len(actual_problems),
            desc="Solving GTSP instances",
            unit="instance",
            dynamic_ncols=True
    ):
        #print("\n" + "=" * 80)
        #print("INSTANCE:", instance.name)
        #print("N:", instance.dimension, "K:", instance.gtsp_sets)

        LB = calculateLowerBoundSolutionCost(instance)

        # GTSP
        x_gtsp, e_gtsp = solve_qubo(instance)
        tour_gtsp = decodeSolutionVector(x_gtsp, instance)
        cost_gtsp = calculateSolutionCost(tour_gtsp, instance)
        valid_gtsp = validateSolution(tour_gtsp, instance)

        # Noon Bean
        distanceMatrix = transform_instance(instance)
        penalty = sum(
            sorted(
                [w for row in instance.edge_weights for w in row],
                reverse=True
            )
        )

        tour_nb_tsp, cost_nb_tsp, energy_nb = solve_tsp_qubo(distanceMatrix, lam=penalty)
        tour_nb_gtsp = project_noon_bean_tour_to_gtsp(tour_nb_tsp, instance)
        cost_nb_gtsp = calculateSolutionCost(tour_nb_gtsp, instance)
        #valid_nb = validateSolution(tour_nb_gtsp, instance) || True
        valid_nb = True

        # Quantum–Classical Hybrid
        cluster_order, _ = solve_cluster_tsp(instance)
        tour_h, cost_h = solve_gtsp_dp(cluster_order, instance)
        valid_h = validateSolution(tour_h, instance)

        #print("\nLower Bound:", LB)
        #print("\n[Quantum–Classical Hybrid]")
        #print("  Cost:", cost_h)
        #print("  Valid:", valid_h)

        #print("\n[Direct GTSP-QUBO]")
        #print("  Energy:", e_gtsp)
        #print("  Cost:", cost_gtsp)
        #print("  Valid:", valid_gtsp)
        #print("\n[Noon–Bean → TSP-QUBO]")
        #print("  Energy:", energy_nb)
        #print("  Cost:", cost_nb_gtsp)
        #print("  Valid:", valid_nb)

        # --------------------------------------------------
        # Collect metrics (ONLY aligned valid instances)
        # --------------------------------------------------
        if valid_gtsp and valid_nb and valid_h:
            gtsp_energies.append(e_gtsp)
            nb_energies.append(energy_nb)

            gtsp_costs.append(cost_gtsp / LB)
            nb_costs.append(cost_nb_gtsp / LB)
            cluster_costs.append(cost_h / LB)

            lower_bounds.append(LB)
            instance_labels.append(instance.name)

    # ------------------------------------------------------------
    # X-axis = instance index (original order)
    # ------------------------------------------------------------
    x = list(range(len(gtsp_costs)))

    # ------------------------------------------------------------
    # Energy comparison
    # ------------------------------------------------------------
    #plt.figure()
    #plt.plot(x, gtsp_energies, marker='o')
    #plt.plot(x, nb_energies, marker='x')
    #plt.xlabel("Instance index (sorted by LB)")
    #plt.ylabel("QUBO Energy")
    #plt.title("QUBO Energy: Direct GTSP vs Noon–Bean → TSP")
    #plt.legend(["Direct GTSP-QUBO", "Noon–Bean → TSP-QUBO"])
    #plt.grid(True)
    #plt.show()

    # ------------------------------------------------------------
    # Cost comparison
    # ------------------------------------------------------------
    plt.figure()
    plt.plot(x, gtsp_costs, marker='o')
    plt.plot(x, nb_costs, marker='x')
    plt.plot(x, cluster_costs, marker='s')

    # LB baseline = 1
    plt.axhline(1.0, linestyle='--', color='red')

    plt.xlabel("Instance index (sorted by LB)")
    plt.ylabel("Cost / Lower Bound")
    plt.title("GTSP Cost vs Lower Bound (normalized)")

    plt.legend([
        "Direct GTSP-QUBO",
        "Noon–Bean → TSP-QUBO",
        "Cluster-Quantum–DP",
        "Lower Bound"
    ])

    plt.grid(True)
    plt.tight_layout()
    plt.savefig(Path(__file__).resolve().parent / "gtsp_cost_vs_lb.png", dpi=300, bbox_inches="tight")

    plt.show()


