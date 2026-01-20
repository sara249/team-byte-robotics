import matplotlib
from matplotlib import pyplot as plt
import numpy as np
from pathlib import PosixPath
from scipy.optimize import minimize

from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit.library import QAOAAnsatz
from qiskit_algorithms.optimizers import SPSA
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import Sampler, Session
from qiskit_aer.primitives import Sampler as AerSampler
from qiskit_ibm_runtime import Session, EstimatorV2 as Estimator
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_aer import AerSimulator

from Optimization.SimulatedAnnealing import simulatedAnnealing
from Util.Dataclasses import GTSPInstance, calculateSolutionCost
from Util.ConfigLoader import load_config
from QuantumOptimization.IBMQuantumBackend import get_backend


# ============================================================
# HARDWARE-FEASIBLE GTSP QUBO HAMILTONIAN
# ============================================================
def build_gtsp_qubo_hamiltonian(distance_matrix, gtsp_sets, penalty=5.0):
    """
    One qubit per node.
    Enforces exactly one node per GTSP cluster.
    Approximates tour cost using pairwise distances.
    """

    # >>> HARDWARE CHANGE <<<
    N = len(distance_matrix)
    num_qubits = N
    pauli_terms = []

    # ------------------------------------------------------------
    # Approximate cost term
    # ------------------------------------------------------------
    for i in range(N):
        for j in range(i + 1, N):
            weight = distance_matrix[i][j]
            if weight > 1e18:
                continue
            pauli_terms.append(("ZZ", [i, j], weight / 4))

    # ------------------------------------------------------------
    # Cluster constraints (exactly one node per cluster)
    # ------------------------------------------------------------
    for cluster in gtsp_sets:
        for i in cluster:
            pauli_terms.append(("Z", [i], -penalty))

        for a in range(len(cluster)):
            for b in range(a + 1, len(cluster)):
                pauli_terms.append(("ZZ", [cluster[a], cluster[b]], penalty))

    H = SparsePauliOp.from_sparse_list(pauli_terms, num_qubits)
    return H, num_qubits


# ============================================================
# Decode bitstring → GTSP solution
# ============================================================
def bitstring_to_gtsp_solution(bitlist, gtsp_sets):
    selected = [i for i, b in enumerate(bitlist) if b == 1]

    solution = []
    for cluster in gtsp_sets:
        chosen = [i for i in cluster if i in selected]
        if len(chosen) != 1:
            return None
        solution.append(chosen[0])

    return solution

def to_bitstring(integer, num_bits):
    result = np.binary_repr(integer, width=num_bits)
    return [int(digit) for digit in result]


# ============================================================
# Sampler-based objective
# ============================================================
'''def cost_function(params, circuit, sampler, instance, shots):
    bound = circuit.assign_parameters(params)
    job = sampler.run([bound], shots=shots)
    dist = job.result().quasi_dists[0]

    avg_cost = 0.0
    norm = 0.0

    for bit_int, prob in dist.items():
        bitstring = format(bit_int, f"0{circuit.num_qubits}b")[::-1]
        bitlist = [int(x) for x in bitstring]

        solution = bitstring_to_gtsp_solution(
            bitlist, instance.gtsp_set_section
        )

        if solution is None:
            continue

        cost = calculateSolutionCost(solution, instance)
        avg_cost += prob * cost
        norm += prob

    return avg_cost / norm if norm > 0 else 1e6'''

objective_func_vals = []

def cost_func_estimator(params, ansatz, hamiltonian, estimator):
    # transform the observable defined on virtual qubits to
    # an observable defined on all physical qubits
    isa_hamiltonian = hamiltonian.apply_layout(ansatz.layout)
 
    pub = (ansatz, isa_hamiltonian, params)
    job = estimator.run([pub])
 
    results = job.result()[0]
    cost = results.data.evs
 
    objective_func_vals.append(cost)
 
    return cost


# ============================================================
# Main QAOA routine (SIMULATOR + HARDWARE SAFE)
# ============================================================
def run_gtsp_qaoa(instance, penalty, use_real_ibm, reps=1, shots=256):

    #penalty = 5.0

    H, num_qubits = build_gtsp_qubo_hamiltonian(
        instance.edge_weights,
        instance.gtsp_set_section,
        penalty
    )

    print(f"Using {num_qubits} logical qubits")


    circuit = QAOAAnsatz(cost_operator=H, reps=reps)
    circuit.measure_all()
 
    circuit.draw("mpl")
    
    backend = get_backend(use_real_ibm)

    # Create pass manager for transpilation
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
    
    candidate_circuit = pm.run(circuit)
    candidate_circuit.draw("mpl", fold=False, idle_wires=False)

    initial_gamma = np.pi
    initial_beta = np.pi / 2
    init_params = [initial_beta, initial_gamma]

    backend = AerSimulator()

    # -------- IBM Quantum Runtime --------
    #service = QiskitRuntimeService()
    #backend = service.least_busy(operational=True, simulator=False, min_num_qubits=127)

    print(backend)
    
    # Create pass manager for transpilation
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
    
    candidate_circuit = pm.run(circuit)
    candidate_circuit.draw("mpl", fold=False, idle_wires=False)

    #TODO always use Aer backend
    estimator = Estimator(backend)
    estimator.options.default_shots = 1000s
 
    # Set simple error suppression/mitigation options
    estimator.options.dynamical_decoupling.enable = True
    estimator.options.dynamical_decoupling.sequence_type = "XY4"
    estimator.options.twirling.enable_gates = True
    estimator.options.twirling.num_randomizations = "auto"
 
    result = minimize(
        cost_func_estimator,
        init_params,
        args=(candidate_circuit, H, estimator),
        method="COBYLA",
        tol=1e-2,
    )
    print(result)

    optimized_circuit = candidate_circuit.assign_parameters(result.x)
    optimized_circuit.draw("mpl", fold=False, idle_wires=False)

    #Run Quantum Sampler
    sampler = Sampler(mode=backend)
    sampler.options.default_shots = 10000
    
    # Set simple error suppression/mitigation options
    sampler.options.dynamical_decoupling.enable = True
    sampler.options.dynamical_decoupling.sequence_type = "XY4"
    sampler.options.twirling.enable_gates = True
    sampler.options.twirling.num_randomizations = "auto"
    
    pub = (optimized_circuit,)
    job = sampler.run([pub], shots=int(1e4))
    counts_int = job.result()[0].data.meas.get_int_counts()
    counts_bin = job.result()[0].data.meas.get_counts()
    shots = sum(counts_int.values())
    final_distribution_int = {key: val / shots for key, val in counts_int.items()}
    final_distribution_bin = {key: val / shots for key, val in counts_bin.items()}
    print(final_distribution_int)

    keys = list(final_distribution_int.keys())
    values = list(final_distribution_int.values())
    most_likely = keys[np.argmax(np.abs(values))]
    most_likely_bitstring = to_bitstring(most_likely, num_qubits)
    most_likely_bitstring.reverse()
    
    print("Result bitstring:", most_likely_bitstring)

    #Bitstring Probabilities visualization
    matplotlib.rcParams.update({"font.size": 10})
    final_bits = final_distribution_bin
    values = np.abs(list(final_bits.values()))
    top_4_values = sorted(values, reverse=True)[:4]
    positions = []
    for value in top_4_values:
        positions.append(np.where(values == value)[0])
    fig = plt.figure(figsize=(11, 6))
    ax = fig.add_subplot(1, 1, 1)
    plt.xticks(rotation=45)
    plt.title("Result Distribution")
    plt.xlabel("Bitstrings (reversed)")
    plt.ylabel("Probability")
    ax.bar(list(final_bits.keys()), list(final_bits.values()), color="tab:grey")
    for p in positions:
        ax.get_children()[int(p[0])].set_color("tab:purple")
    plt.show()

    #My functions
    solution = bitstring_to_gtsp_solution(most_likely_bitstring, instance.gtsp_set_section)
    cost = calculateSolutionCost(solution, instance)
    return solution, cost


# ============================================================
# Entry point
# ============================================================
if __name__ == "__main__":

    instance = GTSPInstance(
        name="hardware_feasible",
        problem_type="GTSP",
        comment="IBM Quantum + Aer compatible",
        dimension=4,
        gtsp_sets=2,
        edge_weight_type="EXPLICIT",
        edge_weight_format="FULL_MATRIX",
        edge_weights=[
            [0, 120, 340, 560],
            [415, 0, 225, 310],
            [198, 440, 0, 150],
            [360, 275, 490, 0]
        ],
        gtsp_set_section=[[0, 2], [1, 3]],
        filepath=PosixPath(".")
    )

    config = load_config()
    penalty = sum(
    sorted(
        [w for row in instance.edge_weights for w in row],
        reverse=True,
        )
    )

    tour, cost = run_gtsp_qaoa(
        instance,
        penalty,
        use_real_ibm=config["useRealIBMQ"],
        reps=1,
        shots=256
    )

    print("Final tour QAOA:", tour)
    print("Final cost QAOA:", cost)
          
    cost_sa, tour_sa = simulatedAnnealing(instance, config) 
    print("Final tour SA:", tour_sa) 
    print("Final tour cost SA:", cost_sa)
