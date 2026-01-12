# qaoa_tsp_edge_based.py
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt

from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import Session, EstimatorV2 as Estimator

# --------------------------
# 1. Helper functions
# --------------------------
def create_init_params(reps, gamma=np.pi, beta=np.pi/2):
    return [gamma, beta] * reps

def build_tsp_hamiltonian(distances, penalty=20):
    """
    Edge-based Hamiltonian for TSP using SparsePauliOp.
    distances: NxN symmetric matrix
    penalty: penalty for invalid tours
    """
    N = len(distances)
    num_qubits = N * N  # edge-based encoding
    terms = []

    # Objective: sum of distances for selected edges
    for i in range(N):
        for j in range(N):
            if i != j:
                terms.append(("Z"*num_qubits, [i*N + j], distances[i,j]/2))

    # Constraint: each city leaves exactly once
    for i in range(N):
        for j in range(N):
            if i != j:
                for k in range(j+1, N):
                    if i != k:
                        terms.append(("Z"*num_qubits, [i*N + j, i*N + k], penalty/4))

    # Constraint: each city entered exactly once
    for j in range(N):
        for i in range(N):
            for k in range(i+1, N):
                if i != k:
                    terms.append(("Z"*num_qubits, [i*N + j, k*N + j], penalty/4))

    return SparsePauliOp.from_sparse_list(terms, num_qubits=num_qubits)

# --------------------------
# 2. Cost function using paper's Estimator
# --------------------------
objective_func_vals = []

def cost_func_estimator(params, ansatz, hamiltonian, estimator):
    """
    Compute expectation using Qiskit Runtime Estimator
    """
    isa_hamiltonian = hamiltonian.apply_layout(ansatz.layout)
    pub = (ansatz, isa_hamiltonian, params)
    job = estimator.run([pub])
    results = job.result()[0]
    cost = results.data.evs
    objective_func_vals.append(cost)
    return cost

# --------------------------
# 3. Main
# --------------------------
def main():
    # --------------------------
    # Input your TSP distance matrix here
    # --------------------------
    tsp_distances = np.array([
        [0, 2, 10, 3],
        [2, 0, 2, 5],
        [10, 2, 0, 1],
        [3, 5, 1, 0]
    ])

    # --------------------------
    # Build Hamiltonian
    # --------------------------
    penalty = 20
    cost_hamiltonian = build_tsp_hamiltonian(tsp_distances, penalty)

    # --------------------------
    # Build QAOA ansatz
    # --------------------------
    reps = 2  # reduce for demo; increase for larger TSP
    circuit = QAOAAnsatz(cost_operator=cost_hamiltonian, reps=reps)
    circuit.measure_all()

    backend = AerSimulator()
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    candidate_circuit = pm.run(circuit)

    init_params = create_init_params(reps)

    # --------------------------
    # Optimize using Estimator
    # --------------------------
    with Session(backend=backend) as session:
        estimator = Estimator(mode=session)
        estimator.options.default_shots = 1000

        res = minimize(
            cost_func_estimator,
            init_params,
            args=(candidate_circuit, cost_hamiltonian, estimator),
            method="COBYLA",
            tol=1e-2
        )

    print("Optimization Result:", res)

    # --------------------------
    # Plot convergence
    # --------------------------
    plt.figure(figsize=(10,5))
    plt.plot(objective_func_vals)
    plt.xlabel("Iteration")
    plt.ylabel("Cost")
    plt.title("QAOA Cost Convergence")
    plt.show()

    # --------------------------
    # Sample optimized circuit
    # --------------------------
    optimized_circuit = candidate_circuit.assign_parameters(res.x)
    job = backend.run(optimized_circuit)
    result = job.result()
    counts = result.get_counts()
    sorted_counts = dict(sorted(counts.items(), key=lambda x: x[1], reverse=True))

    print("Most likely bitstrings (sorted):")
    for k, v in sorted_counts.items():
        print(f"{k}: {v}")

# --------------------------
# Run main
# --------------------------
if __name__ == "__main__":
    main()
