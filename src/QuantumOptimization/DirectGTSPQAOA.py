import math
from pathlib import PosixPath
import numpy as np
import matplotlib.pyplot as plt

# Qiskit imports for defining Hamiltonians, QAOA circuits,
# simulators, and classical optimizers
from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit.library import QAOAAnsatz
from qiskit_aer.primitives import Estimator as AerEstimator, Sampler as AerSampler
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_algorithms.optimizers import SPSA

# Classical baseline / utilities
from Optimization.SimulatedAnnealing import simulatedAnnealing
from QuantumOptimization.IBMQuantumBackend import get_backend
from Util.Dataclasses import GTSPInstance, calculateSolutionCost
from Util.ConfigLoader import load_config


# ============================================================
# Edge + Node based GTSP Hamiltonian
# ============================================================
# This function constructs the *problem Hamiltonian* H_C
# for the Generalized Traveling Salesman Problem (GTSP).
#
# The Hamiltonian is diagonal (Z and ZZ terms only) and encodes:
#   1. Travel cost (objective)
#   2. Logical constraints via penalty terms
#
# The ground state of this Hamiltonian corresponds (ideally)
# to a valid, low-cost GTSP tour.
def build_gtsp_hamiltonian(distance_matrix, gtsp_sets, penalty=100.0):

    # Number of nodes in the GTSP instance
    N = len(distance_matrix)

    # --------------------------------------------------------
    # Define binary decision variables
    # --------------------------------------------------------
    # Edge variables x_{i,j} ∈ {0,1} indicate whether edge i→j is selected
    edges = [(i, j) for i in range(N) for j in range(N) if i != j]
    E = len(edges)

    # Node variables y_i ∈ {0,1} indicate whether node i is active
    node_offset = E
    num_qubits = E + N

    # Map logical variables to physical qubit indices
    edge_to_qubit = {e: k for k, e in enumerate(edges)}
    node_to_qubit = {i: node_offset + i for i in range(N)}

    # Initialize empty Hamiltonian on num_qubits
    H = SparsePauliOp.from_sparse_list([("", [], 0.0)], num_qubits)

    # --------------------------------------------------------
    # Cost term: minimize travel distance
    # --------------------------------------------------------
    # Each selected edge contributes its distance to the objective.
    # Binary variables are mapped as x = (1 - Z) / 2,
    # which introduces a linear Z term.
    for (i, j), q in edge_to_qubit.items():
        H += SparsePauliOp.from_sparse_list(
            [("Z", [q], distance_matrix[i][j] / 2)],
            num_qubits
        )

    # --------------------------------------------------------
    # Constraint: edge implies node activation
    # --------------------------------------------------------
    # If an edge x_{i,j} is selected, both nodes i and j
    # must be active: x_{i,j} ≤ y_i and x_{i,j} ≤ y_j.
    #
    # These are encoded as quadratic penalty terms.
    for (i, j), q in edge_to_qubit.items():
        qi = node_to_qubit[i]
        qj = node_to_qubit[j]

        # x_{i,j} ≤ y_i
        H += SparsePauliOp.from_sparse_list(
            [("Z", [q], penalty / 2),
             ("Z", [qi], penalty / 2),
             ("ZZ", [q, qi], -penalty / 2)],
            num_qubits
        )

        # x_{i,j} ≤ y_j
        H += SparsePauliOp.from_sparse_list(
            [("Z", [q], penalty / 2),
             ("Z", [qj], penalty / 2),
             ("ZZ", [q, qj], -penalty / 2)],
            num_qubits
        )

    # --------------------------------------------------------
    # Degree constraints
    # --------------------------------------------------------
    # Each active node must have:
    #   - exactly one outgoing edge
    #   - exactly one incoming edge
    #
    # These are enforced using (sum_edges - y_i)^2 penalty terms.
    for i in range(N):
        out_edges = [edge_to_qubit[(i, j)] for j in range(N) if (i, j) in edge_to_qubit]
        in_edges  = [edge_to_qubit[(j, i)] for j in range(N) if (j, i) in edge_to_qubit]
        yi = node_to_qubit[i]

        # (sum_out - y_i)^2
        for q in out_edges:
            H += SparsePauliOp.from_sparse_list(
                [("Z", [q], -penalty),
                 ("Z", [yi], -penalty),
                 ("ZZ", [q, yi], penalty)],
                num_qubits
            )

        # Quadratic cross-terms for outgoing edges
        for a in range(len(out_edges)):
            for b in range(a + 1, len(out_edges)):
                H += SparsePauliOp.from_sparse_list(
                    [("ZZ", [out_edges[a], out_edges[b]], penalty)],
                    num_qubits
                )

        # (sum_in - y_i)^2
        for q in in_edges:
            H += SparsePauliOp.from_sparse_list(
                [("Z", [q], -penalty),
                 ("Z", [yi], -penalty),
                 ("ZZ", [q, yi], penalty)],
                num_qubits
            )

        # Quadratic cross-terms for incoming edges
        for a in range(len(in_edges)):
            for b in range(a + 1, len(in_edges)):
                H += SparsePauliOp.from_sparse_list(
                    [("ZZ", [in_edges[a], in_edges[b]], penalty)],
                    num_qubits
                )

    # --------------------------------------------------------
    # Cluster constraint: exactly one node per GTSP cluster
    # --------------------------------------------------------
    # For each cluster, enforce:
    #   sum y_i = 1
    # again via a quadratic penalty formulation.
    for cluster in gtsp_sets:
        qubits = [node_to_qubit[i] for i in cluster]

        # Linear terms
        for q in qubits:
            H += SparsePauliOp.from_sparse_list(
                [("Z", [q], -penalty)],
                num_qubits
            )

        # Quadratic cross-terms
        for i in range(len(qubits)):
            for j in range(i + 1, len(qubits)):
                H += SparsePauliOp.from_sparse_list(
                    [("ZZ", [qubits[i], qubits[j]], penalty)],
                    num_qubits
                )

    return H, edge_to_qubit, node_to_qubit, num_qubits


# ============================================================
# GTSP Decoder
# ============================================================
# Converts a measured bitstring into a GTSP tour.
# This is *classical post-processing* applied after QAOA sampling.
def bitstring_to_tour(bitlist, edge_to_qubit, node_to_qubit):

    # Reverse lookup maps
    qubit_to_edge = {v: k for k, v in edge_to_qubit.items()}
    qubit_to_node = {v: k for k, v in node_to_qubit.items()}

    # Identify active nodes
    active_nodes = [qubit_to_node[q] for q in node_to_qubit.values() if bitlist[q] == 1]

    # Identify selected edges
    selected_edges = [qubit_to_edge[q] for q in edge_to_qubit.values() if bitlist[q] == 1]

    if not active_nodes or not selected_edges:
        return []

    # Build successor mapping (at most one outgoing edge per node)
    successor = {}
    for i, j in selected_edges:
        if i not in successor:
            successor[i] = j

    # Pick a valid start node
    start = None
    for n in active_nodes:
        if n in successor:
            start = n
            break

    if start is None:
        return []

    # Reconstruct tour by following successors
    tour = [start]

    while True:
        current = tour[-1]
        if current not in successor:
            break
        nxt = successor[current]
        if nxt in tour:
            break
        tour.append(nxt)

    return tour


# ============================================================
# Initial parameters for QAOA
# ============================================================
# Generates random (γ, β) parameters for p QAOA layers
def create_init_params(reps):
    return np.random.uniform(0, 2 * np.pi, size=2 * reps)


# ============================================================
# Cost function used by classical optimizer
# ============================================================
# Evaluates ⟨ψ(γ,β)| H |ψ(γ,β)⟩ using an Estimator primitive.
objective_func_vals = []

def cost_func_estimator(params, ansatz, hamiltonian, estimator):
    params = np.mod(params, 2 * np.pi)

    job = estimator.run(
        circuits=[ansatz],
        observables=[hamiltonian],
        parameter_values=[params]
    )

    cost = job.result().values[0]
    objective_func_vals.append(cost)
    return cost


# ============================================================
# Main QAOA execution routine
# ============================================================
def run_tsp_qaoa(gtsp_instance, distance_matrix, useRealIBMQ, reps, penalty_g, shots):

    # Build GTSP Hamiltonian
    H, edge_to_qubit, node_to_qubit, num_qubits = build_gtsp_hamiltonian(
        distance_matrix,
        gtsp_instance.gtsp_set_section,
        penalty_g
    )

    print("Number of qubits:", num_qubits)

    # Construct QAOA circuit (cost + mixer layers)
    circuit = QAOAAnsatz(cost_operator=H, reps=reps)
    circuit.measure_all()

    # Transpile circuit for simulator backend
    backend = get_backend(useRealIBMQ) 
    #backend = AerSimulator()
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    candidate_circuit = pm.run(circuit)

    # Random initialization of QAOA parameters
    init_params = create_init_params(reps)

    global objective_func_vals
    objective_func_vals = []

    # SPSA optimizer for noisy objective functions
    optimizer = SPSA(maxiter=300, learning_rate=0.05, perturbation=0.1)
    estimator = AerEstimator()

    # Classical optimization loop
    res = optimizer.minimize(
        fun=lambda p: cost_func_estimator(p, candidate_circuit, H, estimator),
        x0=init_params
    )

    # Sample from optimized QAOA circuit
    optimized_circuit = candidate_circuit.assign_parameters(res.x)
    sampler = AerSampler()
    job = sampler.run([optimized_circuit], shots=shots)
    counts = job.result().quasi_dists[0]

    tour = []
    best_bitstring = None

    # --------------------------------------------------------
    # Post-selection: pick first feasible GTSP tour
    # --------------------------------------------------------
    for b in sorted(counts, key=counts.get, reverse=True):
        bitstring = format(b, f"0{num_qubits}b")
        bitlist = [int(x) for x in bitstring[::-1]]

        candidate_tour = bitstring_to_tour(bitlist, edge_to_qubit, node_to_qubit)

        if len(candidate_tour) == gtsp_instance.gtsp_sets:
            tour = candidate_tour
            best_bitstring = bitstring
            break

    # Fallback if no feasible tour was found
    if not tour:
        best = max(counts, key=counts.get)
        bitstring = format(best, f"0{num_qubits}b")
        bitlist = [int(x) for x in bitstring[::-1]]
        tour = bitstring_to_tour(bitlist, edge_to_qubit, node_to_qubit)

    cost = calculateSolutionCost(tour, gtsp_instance)

    print("Selected bitstring:", best_bitstring)

    return tour, cost


# ============================================================
# Convenience wrapper
# ============================================================
def directGTSPQAOAAgrorithm(instance, penalty, useRealIBMQ):

    tour, cost = run_tsp_qaoa(
        instance,
        instance.edge_weights,
        useRealIBMQ,
        reps=5,
        penalty_g=penalty,
        shots=2000
    )

    return tour, cost


# ============================================================
# Test instances and execution
# ============================================================
if __name__ == "__main__":

    # Small GTSP test instance
    instance1 = GTSPInstance(
        name="40",
        problem_type="GTSP",
        comment="testing",
        dimension=4,
        gtsp_sets=3,
        edge_weight_type="EXPLICIT",
        edge_weight_format="FULL_MATRIX",
        edge_weights=[
            [9223372036854775807, 236, 48, 757],
            [532, 9223372036854775807, 452, 535],
            [724, 18, 9223372036854775807, 837],
            [391, 326, 43, 9223372036854775807]
        ],
        gtsp_set_section=[[3], [2, 0], [1]],
        filepath=PosixPath(".")
    )

    # Second test instance
    instance2 = GTSPInstance(
        name="41",
        problem_type="GTSP",
        comment="testing second instance",
        dimension=4,
        gtsp_sets=2,
        edge_weight_type="EXPLICIT",
        edge_weight_format="FULL_MATRIX",
        edge_weights=[
            [9223372036854775807, 120, 340, 560],
            [415, 9223372036854775807, 225, 310],
            [198, 440, 9223372036854775807, 150],
            [360, 275, 490, 9223372036854775807]
        ],
        gtsp_set_section=[
            [0, 2],
            [1, 3]
        ],
        filepath=PosixPath(".")
    )

    config = load_config()
    useRealIBMQ = config["useRealIBMQ"]

    # Penalty chosen as sum of all finite edge weights
    penalty = sum(
        w for row in instance2.edge_weights for w in row if w < 1e18
    )

    tour, cost = directGTSPQAOAAgrorithm(instance2, penalty, useRealIBMQ)
    print("Final tour QAOA:", tour)
    print("Final tour cost QAOA:", cost)

    # Classical baseline comparison
    cost_sa, tour_sa = simulatedAnnealing(instance2, config)
    print("Final tour SA:", tour_sa)
    print("Final tour cost SA:", cost_sa)
