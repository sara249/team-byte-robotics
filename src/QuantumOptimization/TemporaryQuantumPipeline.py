from pathlib import Path

import dimod
import neal
import numpy as np
from scipy.stats import energy_distance

from InputParsing.InstanceParser import readInstance
from QuantumOptimization.GTSPQuboMatrix import build_gtsp_qubo
from QuantumOptimization.Noon_Bean import transform_instance
from QuantumOptimization.QUBO_TSP_1 import build_tsp_qubo, build_tsp_qubo_alternative, decode_tour, build_dwave_tsp_qubo
from Util.Dataclasses import GTSPInstance, calculateSolutionCost, validateSolution
from Util.Normalizer import calculateLowerBoundSolutionCost


def decodeSolutionVector(x: np.ndarray, instance: GTSPInstance):
    N = instance.dimension
    K = instance.gtsp_sets

    tour = []
    for stepInSolution in range(K):
        row = x[stepInSolution * N:(stepInSolution + 1) * N]
        tour.append(int(np.argmax(row))) # Argmax picks the largest number ergo the one in this row.

    return tour

#Solves QUBO directly from GTSP instance
def solve_qubo(instance):
    Q = build_gtsp_qubo(instance)
    n = Q.shape[0]
    Q_dict = {(i, j): Q[i, j] for i in range(n) for j in range(i, n) if Q[i, j] != 0}
    bqm = dimod.BinaryQuadraticModel.from_qubo(Q_dict)
    sampler = neal.SimulatedAnnealingSampler()
    sampleset = sampler.sample(bqm, num_reads=1)
    best = sampleset.first
    x = np.array([best.sample[i] for i in range(n)], dtype=int)
    return x, best.energy

#Solves TSP QUBO from Noon-Bean
def solve_tsp_qubo(D, lam):
    #Q = build_dwave_tsp_qubo(D,lam)
    Q = build_tsp_qubo_alternative(D, lam)
    bqm = dimod.BinaryQuadraticModel.from_qubo(Q)
    sampler = neal.SimulatedAnnealingSampler()
    ss = sampler.sample(bqm, num_reads=1)
    best = ss.first
    tour, cost = decode_tour(best.sample, D)
    return tour, cost, best.energy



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
    import yaml

    with open("config.yml", "r") as f:
        config = yaml.safe_load(f) 

    dataset_path = Path(config["dataset_path"])
    print("Dataset path:", dataset_path)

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

    # ------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------
    for instance in gtsp_problems[:20]:
        if instance.dimension > 50:
            continue

        print("\n" + "=" * 80)
        print("INSTANCE:", instance.name)
        print("N:", instance.dimension, "K:", instance.gtsp_sets)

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
        valid_nb = validateSolution(tour_nb_gtsp, instance)

        print("\nLower Bound:", LB)
        print("\n[Direct GTSP-QUBO]")
        print("  Energy:", e_gtsp)
        print("  Cost:", cost_gtsp)
        print("  Valid:", valid_gtsp)
        print("\n[Noon–Bean → TSP-QUBO]")
        print("  Energy:", energy_nb)
        print("  Cost:", cost_nb_gtsp)
        print("  Valid:", valid_nb)

        # --------------------------------------------------
        # Collect metrics (ONLY aligned valid instances)
        # --------------------------------------------------
        if valid_gtsp and valid_nb:
            gtsp_energies.append(e_gtsp)
            nb_energies.append(energy_nb)

            gtsp_costs.append(cost_gtsp)
            nb_costs.append(cost_nb_gtsp)
            lower_bounds.append(LB)

            instance_labels.append(instance.name)

    # ------------------------------------------------------------
    # X-axis = instance index (original order)
    # ------------------------------------------------------------
    x = list(range(len(gtsp_energies)))

    # ------------------------------------------------------------
    # Energy comparison
    # ------------------------------------------------------------
    plt.figure()
    plt.plot(x, gtsp_energies, marker='o')
    plt.plot(x, nb_energies, marker='x')
    plt.xlabel("Instance index (sorted by LB)")
    plt.ylabel("QUBO Energy")
    plt.title("QUBO Energy: Direct GTSP vs Noon–Bean → TSP")
    plt.legend(["Direct GTSP-QUBO", "Noon–Bean → TSP-QUBO"])
    plt.grid(True)
    plt.show()

    # ------------------------------------------------------------
    # Cost comparison
    # ------------------------------------------------------------
    plt.figure()
    plt.plot(x, gtsp_costs, marker='o')
    plt.plot(x, nb_costs, marker='x')
    plt.plot(x, lower_bounds, linestyle='--')
    plt.xlabel("Instance index (sorted by LB)")
    plt.ylabel("GTSP Tour Cost")
    plt.title("GTSP Cost Comparison")
    plt.legend([
        "Direct GTSP-QUBO",
        "Noon–Bean → TSP-QUBO",
        "Lower Bound"
    ])
    plt.grid(True)
    plt.show()

