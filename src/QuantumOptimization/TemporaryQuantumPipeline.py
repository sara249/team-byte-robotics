from pathlib import Path

import dimod
import neal
import numpy as np
import yaml

from InputParsing.InstanceParser import readInstance
from QuantumOptimization.GTSPQuboMatrix import build_gtsp_qubo
from QuantumOptimization.Noon_Bean import transform_instance
from QuantumOptimization.QUBO_TSP_1 import (
    build_tsp_qubo_alternative,
    decode_tour,
    build_dwave_tsp_qubo
)
from Util.Dataclasses import (
    GTSPInstance,
    calculateSolutionCost,
    validateSolution,
)
from Util.Normalizer import calculateLowerBoundSolutionCost
from RunPipeline import run_classical_baselines
from Plotting.InstanceVisualizer import (
    plot_classical_vs_quantum,
    plot_cost_comparison,
    plot_energy_comparison,
)


# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------
def decodeSolutionVector(x: np.ndarray, instance: GTSPInstance):
    N = instance.dimension
    K = instance.gtsp_sets
    tour = []
    for step in range(K):
        row = x[step * N:(step + 1) * N]
        tour.append(int(np.argmax(row)))
    return tour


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


def solve_tsp_qubo(D, lam):
    #TODO insert variable to config to choose QUBO formulation
    #Q = build_tsp_qubo_alternative(D, lam)
    Q = build_dwave_tsp_qubo(D, lam)
    bqm = dimod.BinaryQuadraticModel.from_qubo(Q)
    sampler = neal.SimulatedAnnealingSampler()
    ss = sampler.sample(bqm, num_reads=1)
    best = ss.first
    tour, cost = decode_tour(best.sample, D)
    return tour, cost, best.energy


def project_noon_bean_tour_to_gtsp(tour, instance):
    cluster_of = {}
    for cid, cl in enumerate(instance.gtsp_set_section):
        for v in cl:
            cluster_of[v] = cid

    seen = set()
    gtsp_tour = []
    for v in tour:
        cid = cluster_of.get(v)
        if cid is not None and cid not in seen:
            seen.add(cid)
            gtsp_tour.append(v)
    return gtsp_tour


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
if __name__ == "__main__":

    with open("config.yml", "r") as f:
        config = yaml.safe_load(f)

    dataset_path = Path(config["dataset_path"])
    group_name = config["group"]
    plots_dir = Path("plots") / group_name

    # -------------------------
    # Load instances (sorted by lower bound)
    # -------------------------
    gtsp_problems = [
        readInstance(path)
        for path in dataset_path.rglob("*.tmp")
        if readInstance(path) is not None
    ]
    gtsp_problems.sort(key=calculateLowerBoundSolutionCost)

    # -------------------------
    # Metrics storage
    # -------------------------
    gtsp_costs = []
    nb_costs = []
    gtsp_energies = []
    nb_energies = []
    lower_bounds = []

    lb_sorted_indices = []

    # -------------------------
    # Main experiment loop
    # -------------------------
    #TODO insert variable here and in optimization to control how many instances are optimized
    for lb_index, instance in enumerate(gtsp_problems[:20]):

        LB = calculateLowerBoundSolutionCost(instance)
        lower_bounds.append(LB)

        # -------- Quantum: Direct GTSP-QUBO --------
        x_gtsp, e_gtsp = solve_qubo(instance)
        tour_gtsp = decodeSolutionVector(x_gtsp, instance)
        cost_gtsp = calculateSolutionCost(tour_gtsp, instance)
        valid_gtsp = validateSolution(tour_gtsp, instance)

        # -------- Quantum: Noon–Bean → TSP-QUBO --------
        D = transform_instance(instance)
        penalty = sum(sorted([w for row in instance.edge_weights for w in row], reverse=True))

        tour_nb_tsp, cost_nb_tsp, energy_nb = solve_tsp_qubo(D, lam=penalty)
        tour_nb_gtsp = project_noon_bean_tour_to_gtsp(tour_nb_tsp, instance)
        cost_nb_gtsp = calculateSolutionCost(tour_nb_gtsp, instance)
        valid_nb = validateSolution(tour_nb_gtsp, instance)

        if valid_gtsp and valid_nb:
            lb_sorted_indices.append(lb_index) 
            gtsp_costs.append(cost_gtsp)
            nb_costs.append(cost_nb_gtsp)
            gtsp_energies.append(e_gtsp)
            nb_energies.append(energy_nb)

    # -------------------------
    # Classical baselines
    # -------------------------
    classical_results = run_classical_baselines()

    quantum_costs = {
        "Direct GTSP-QUBO": gtsp_costs,
        "Noon–Bean → TSP-QUBO": nb_costs,
    }


    lb_sorted_indices = lb_sorted_indices

    # -------------------------
    # Plotting
    # -------------------------
    plot_energy_comparison(
        gtsp_energies,
        nb_energies,
        lb_sorted_indices=lb_sorted_indices,
        title=f"{group_name} QUBO Energy Comparison",
        output_dir=plots_dir,
        show=False,
    )

    plot_cost_comparison(
        gtsp_costs,
        nb_costs,
        lower_bounds[: len(lb_sorted_indices)],
        lb_sorted_indices=lb_sorted_indices,
        title=f"{group_name} GTSP Cost Comparison",
        output_dir=plots_dir,
        show=False,
    )

    plot_classical_vs_quantum(
        classical_results=classical_results,
        quantum_costs=quantum_costs,
        lb_sorted_indices=lb_sorted_indices,
        output_dir=plots_dir,
        title=f"{group_name} Classical vs Quantum",
        show=False,
    )
