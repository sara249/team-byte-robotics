import json
import os
import matplotlib
matplotlib.use("Agg")  # prevent figures from popping up
from matplotlib import pyplot as plt
import numpy as np
from pathlib import Path, PosixPath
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
from qiskit_ibm_runtime import RuntimeEncoder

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
    """
    Decode a bitstring into a GTSP solution.
    - If a cluster has multiple selected nodes, pick the first (or highest-weight) one.
    - If a cluster has no selected node, pick a default node (e.g., the first node).
    """
    selected = [i for i, b in enumerate(bitlist) if b == 1]

    solution = []
    for cluster in gtsp_sets:
        # Nodes in this cluster that are selected
        chosen = [i for i in cluster if i in selected]

        if len(chosen) == 0:
            # No node selected → pick first node in cluster
            solution.append(cluster[0])
        else:
            # Multiple nodes selected → pick the first one
            solution.append(chosen[0])

    return solution


def to_bitstring(integer, num_bits):
    result = np.binary_repr(integer, width=num_bits)
    return [int(digit) for digit in result]
    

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


def save_json_by_key(
    file_path,
    key,
    new_data,
    encoder=None,
    indent=4,
):
    """
    Save data to a JSON file under a given key.
    If the file exists, it appends/updates; otherwise, it creates it.
    """

    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    # Load existing data
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            data = json.load(f)
    else:
        data = {}

    # Add or update entry
    data[str(key)] = new_data

    # Write back to file
    with open(file_path, "w") as f:
        if encoder:
            json.dump(data, f, cls=encoder, indent=indent)
        else:
            json.dump(data, f, indent=indent)


# ============================================================
# Main QAOA routine (SIMULATOR + HARDWARE SAFE)
# ============================================================
def run_gtsp_qaoa(results_folder, instance, penalty, use_real_ibm, reps, shots=256):

    instance_key = instance.name

    H, num_qubits = build_gtsp_qubo_hamiltonian(
        instance.edge_weights,
        instance.gtsp_set_section,
        penalty
    )

    print(f"Using {num_qubits} logical qubits")


    circuit = QAOAAnsatz(cost_operator=H, reps=reps)
    circuit.measure_all()
 
    fig = circuit.draw("mpl")
    out_dir = os.path.join(results_folder, "circuits")
    os.makedirs(out_dir, exist_ok=True)

    fig.savefig(
        os.path.join(out_dir, f"{instance_key}_circuit.png"),
        dpi=500,
        bbox_inches="tight"
    )

    
    backend = get_backend(use_real_ibm)

    # Create pass manager for transpilation
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
    
    candidate_circuit = pm.run(circuit)
    fig = candidate_circuit.draw("mpl", fold=False, idle_wires=False)

    out_dir = os.path.join(results_folder, "candidate_circuits")
    os.makedirs(out_dir, exist_ok=True)

    fig.savefig(
        os.path.join(out_dir, f"{instance_key}_candidate_circuit.png")
    )

    plt.close(fig)

    #initial_gamma = np.pi
    #initial_beta = np.pi / 2
    #init_params = [initial_beta, initial_gamma]
    
    #TODO Ask Jonas: What is T?
    T = 7.5
    initial_beta = [-(1 - i / reps) * T / reps for i in range(reps)]
    initial_gamma = [(i / reps) * T / reps for i in range(reps)]
    init_params = np.concatenate([initial_beta, initial_gamma])

    if use_real_ibm:
        # -------- IBM Quantum Runtime --------
        #service = QiskitRuntimeService()
        #backend = service.least_busy(operational=True, simulator=False, min_num_qubits=127)
        sim_backend = AerSimulator()
        estimator = Estimator(sim_backend)
        pass
    else: 
        backend = AerSimulator()
        estimator = Estimator(backend)

    print(backend)
    

    estimator.options.default_shots = 1000
 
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
    #print(result)

    optimized_circuit = candidate_circuit.assign_parameters(result.x)
    fig = optimized_circuit.draw("mpl", fold=False, idle_wires=False)

    out_dir = os.path.join(results_folder, "optimized_circuits")
    os.makedirs(out_dir, exist_ok=True)

    fig.savefig(
        os.path.join(out_dir, f"{instance_key}_optimized_circuit.png")
    )
    plt.close(fig)

    #Run Quantum Sampler
    sampler = Sampler(mode=backend)
    sampler.options.default_shots = 10000
    
    # Set simple error suppression/mitigation options
    sampler.options.dynamical_decoupling.enable = True
    sampler.options.dynamical_decoupling.sequence_type = "XY4"
    sampler.options.twirling.enable_gates = True
    sampler.options.twirling.num_randomizations = "auto"
    sampler.options.max_execution_time = 16
    
    pub = (optimized_circuit,)
    job = sampler.run([pub], shots=int(1e4))
    counts_int = job.result()[0].data.meas.get_int_counts()
    counts_bin = job.result()[0].data.meas.get_counts()

    #Get run time in seconds
    metrics = job.metrics()
    quantum_seconds = metrics["usage"]["quantum_seconds"]


    # Save job result
    save_json_by_key(
        file_path=f"{results_folder}/job_result.json",
        key=instance_key,
        new_data=job.result(),
        encoder=RuntimeEncoder,
    )

    # Save job info
    if use_real_ibm:
        job_info = {
            "job_id": job.job_id(),
            "backend_name": str(backend),
            "status": job.status(),
            "quantum_seconds": metrics["usage"]["quantum_seconds"],
        }
    else:
        job_info = {
            "job_id": job.job_id(),
            "backend_name": str(backend),
            "quantum_seconds": metrics["usage"]["quantum_seconds"],
        }        

    save_json_by_key(
        file_path=f"{results_folder}/job_info.json",
        key=instance_key,
        new_data=job_info,
    )


    shots = sum(counts_int.values())
    final_distribution_int = {key: val / shots for key, val in counts_int.items()}
    final_distribution_bin = {key: val / shots for key, val in counts_bin.items()}
    #print(final_distribution_int)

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


    out_dir = os.path.join(results_folder, "result_distributions")
    os.makedirs(out_dir, exist_ok=True)

    fig.savefig(
        os.path.join(out_dir, f"{instance_key}_result_distribution.png"),
        dpi=500,
        bbox_inches="tight"
    )

    plt.close(fig)

    #My functions
    solution = bitstring_to_gtsp_solution(most_likely_bitstring, instance.gtsp_set_section)
    cost = calculateSolutionCost(solution, instance)
    return solution, cost, quantum_seconds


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
    
    group = config["group"]
    
    #results_folder = Path(__file__).parent.parent / "results" / group
    results_folder = f"results/{group}"
    #results_folder.mkdir(parents=True, exist_ok=True)

    useRealIBM = config["useRealIBMQ"]

    reps = 5

    tour, cost, quantum_seconds = run_gtsp_qaoa(
        results_folder,
        instance,
        penalty,
        useRealIBM,
        reps,
        shots=256
    )

    print("Final tour QAOA:", tour)
    print("Final cost QAOA:", cost)
    print("Quantum seconds: ", quantum_seconds)
          
    cost_sa, tour_sa = simulatedAnnealing(instance, config) 
    print("Final tour SA:", tour_sa) 
    print("Final tour cost SA:", cost_sa)
