import math
from pathlib import PosixPath
import numpy as np
import matplotlib.pyplot as plt

# Qiskit imports
from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit.library import QAOAAnsatz
from qiskit_aer.primitives import Estimator as AerEstimator, Sampler as AerSampler
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_algorithms.optimizers import SPSA

# Classical baseline / utilities
from Optimization.SimulatedAnnealing import simulatedAnnealing
from Util.Dataclasses import GTSPInstance, calculateSolutionCost
from Util.ConfigLoader import load_config


# ============================================================
# GTSP Hamiltonian
# ============================================================
def build_gtsp_hamiltonian(distance_matrix, gtsp_sets, penalty=100.0):

    N = len(distance_matrix)
    edges = [(i, j) for i in range(N) for j in range(N) if i != j]
    E = len(edges)

    node_offset = E
    num_qubits = E + N

    edge_to_qubit = {e: k for k, e in enumerate(edges)}
    node_to_qubit = {i: node_offset + i for i in range(N)}

    H = SparsePauliOp.from_sparse_list([("", [], 0.0)], num_qubits)

    # Cost term
    for (i, j), q in edge_to_qubit.items():
        H += SparsePauliOp.from_sparse_list(
            [("Z", [q], distance_matrix[i][j] / 2)],
            num_qubits
        )

    # Edge ⇒ node activation
    for (i, j), q in edge_to_qubit.items():
        qi = node_to_qubit[i]
        qj = node_to_qubit[j]

        for qn in (qi, qj):
            H += SparsePauliOp.from_sparse_list(
                [("Z", [q], penalty / 2),
                 ("Z", [qn], penalty / 2),
                 ("ZZ", [q, qn], -penalty / 2)],
                num_qubits
            )

    # Degree constraints
    for i in range(N):
        out_edges = [edge_to_qubit[(i, j)] for j in range(N) if (i, j) in edge_to_qubit]
        in_edges  = [edge_to_qubit[(j, i)] for j in range(N) if (j, i) in edge_to_qubit]
        yi = node_to_qubit[i]

        for q in out_edges + in_edges:
            H += SparsePauliOp.from_sparse_list(
                [("Z", [q], -penalty),
                 ("Z", [yi], -penalty),
                 ("ZZ", [q, yi], penalty)],
                num_qubits
            )

        for edgeset in (out_edges, in_edges):
            for a in range(len(edgeset)):
                for b in range(a + 1, len(edgeset)):
                    H += SparsePauliOp.from_sparse_list(
                        [("ZZ", [edgeset[a], edgeset[b]], penalty)],
                        num_qubits
                    )

    # Cluster constraints
    for cluster in gtsp_sets:
        qs = [node_to_qubit[i] for i in cluster]
        for q in qs:
            H += SparsePauliOp.from_sparse_list(
                [("Z", [q], -penalty)],
                num_qubits
            )
        for i in range(len(qs)):
            for j in range(i + 1, len(qs)):
                H += SparsePauliOp.from_sparse_list(
                    [("ZZ", [qs[i], qs[j]], penalty)],
                    num_qubits
                )

    return H, edge_to_qubit, node_to_qubit, num_qubits


# ============================================================
# Classical repair
# ============================================================
def repair_gtsp_solution(bitlist, edge_to_qubit, node_to_qubit, gtsp_instance, distance_matrix):

    qubit_to_edge = {v: k for k, v in edge_to_qubit.items()}
    qubit_to_node = {v: k for k, v in node_to_qubit.items()}

    selected_nodes = {qubit_to_node[q] for q in node_to_qubit.values() if bitlist[q] == 1}
    active_nodes = set()

    for cluster in gtsp_instance.gtsp_set_section:
        cn = [n for n in cluster if n in selected_nodes]
        if cn:
            active_nodes.add(min(cn, key=lambda n: sum(distance_matrix[n])))
        else:
            active_nodes.add(min(cluster, key=lambda n: sum(distance_matrix[n])))

    active_nodes = list(active_nodes)

    outgoing = {}
    for q in edge_to_qubit.values():
        if bitlist[q] == 1:
            i, j = qubit_to_edge[q]
            if i in active_nodes and j in active_nodes:
                if i not in outgoing or distance_matrix[i][j] < distance_matrix[i][outgoing[i]]:
                    outgoing[i] = j

    def find_cycles():
        visited, cycles = set(), []
        for s in outgoing:
            if s in visited:
                continue
            cur, cyc = s, []
            while cur not in visited and cur in outgoing:
                visited.add(cur)
                cyc.append(cur)
                cur = outgoing[cur]
            if len(cyc) > 1:
                cycles.append(cyc)
        return cycles

    def weakest_edge(cycle):
        return min(((i, outgoing[i]) for i in cycle), key=lambda e: distance_matrix[e[0]][e[1]])

    cycles = find_cycles()

    while len(cycles) > 1:
        c1, c2 = cycles.pop(), cycles.pop()

        e1 = weakest_edge(c1)
        e2 = weakest_edge(c2)
        del outgoing[e1[0]]
        del outgoing[e2[0]]

        best = min(
            ((i, j) for i in c1 for j in c2),
            key=lambda e: distance_matrix[e[0]][e[1]]
        )
        outgoing[best[0]] = best[1]
        cycles = find_cycles()

    start = active_nodes[0]
    tour, cur = [start], start
    while cur in outgoing and outgoing[cur] not in tour:
        cur = outgoing[cur]
        tour.append(cur)

    return tour


# ============================================================
# QAOA routine
# ============================================================
def run_tsp_qaoa(gtsp_instance, distance_matrix, reps, penalty_g, shots):

    H, edge_to_qubit, node_to_qubit, num_qubits = build_gtsp_hamiltonian(
        distance_matrix,
        gtsp_instance.gtsp_set_section,
        penalty_g
    )

    circuit = QAOAAnsatz(cost_operator=H, reps=reps)
    circuit.measure_all()

    backend = AerSimulator()
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    candidate_circuit = pm.run(circuit)

    optimizer = SPSA(maxiter=300, learning_rate=0.05, perturbation=0.1)
    estimator = AerEstimator()

    res = optimizer.minimize(
        fun=lambda p: estimator.run(
            [candidate_circuit], [H], [np.mod(p, 2*np.pi)]
        ).result().values[0],
        x0=np.random.uniform(0, 2*np.pi, size=2*reps)
    )

    sampler = AerSampler()
    job = sampler.run(
        [candidate_circuit.assign_parameters(res.x)],
        shots=shots
    )
    counts = job.result().quasi_dists[0]

    best_cost = float("inf")
    best_tour = None

    for b in sorted(counts, key=counts.get, reverse=True)[:10]:
        bitstring = format(b, f"0{num_qubits}b")
        bitlist = [int(x) for x in bitstring[::-1]]

        tour = repair_gtsp_solution(
            bitlist, edge_to_qubit, node_to_qubit, gtsp_instance, distance_matrix
        )

        if len(tour) == gtsp_instance.gtsp_sets:
            cost = calculateSolutionCost(tour, gtsp_instance)
            if cost < best_cost:
                best_cost = cost
                best_tour = tour

    return best_tour, best_cost


# ============================================================
# Wrapper
# ============================================================
def directGTSPQAOAAgrorithm(instance, penalty):
    return run_tsp_qaoa(
        instance,
        instance.edge_weights,
        reps=5,
        penalty_g=penalty,
        shots=2000
    )


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":

    instance2 = GTSPInstance(
        name="41",
        problem_type="GTSP",
        comment="testing",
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
        gtsp_set_section=[[0, 2], [1, 3]],
        filepath=PosixPath(".")
    )

    penalty = 5 * max(w for row in instance2.edge_weights for w in row if w < 1e18)

    tour, cost = directGTSPQAOAAgrorithm(instance2, penalty)
    print("Final QAOA tour:", tour)
    print("Final QAOA cost:", cost)

    config = load_config()
    cost_sa, tour_sa = simulatedAnnealing(instance2, config)
    print("SA tour:", tour_sa)
    print("SA cost:", cost_sa)
