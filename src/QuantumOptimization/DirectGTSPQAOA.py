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



def build_gtsp_qubo_hamiltonian(distance_matrix, gtsp_sets, penalty=5.0):

    N = len(distance_matrix)
    num_qubits = N
    pauli_terms = []


    for i in range(N):
        for j in range(i + 1, N):
            weight = distance_matrix[i][j]
            if weight > 1e18:
                continue
            # Full QUBO->Ising conversion for x_i*x_j: ZZ term + two Z terms (constant offset omitted)
            pauli_terms.append(("ZZ", [i, j],  weight / 4))
            pauli_terms.append(("Z",  [i],     -weight / 4))
            pauli_terms.append(("Z",  [j],     -weight / 4))

   
    for cluster in gtsp_sets:
        for i in cluster:
            pauli_terms.append(("Z", [i], -penalty))

        for a in range(len(cluster)):
            for b in range(a + 1, len(cluster)):
                pauli_terms.append(("ZZ", [cluster[a], cluster[b]], penalty))

    H = SparsePauliOp.from_sparse_list(pauli_terms, num_qubits)
    return H, num_qubits


#With Repair Heuristic
def bitstring_to_valid_gtsp_solution(bitlist, gtsp_sets):

    selected = [i for i, b in enumerate(bitlist) if b == 1]

    solution = []
    for cluster in gtsp_sets:
        chosen = [i for i in cluster if i in selected]

        if len(chosen) == 0:
            solution.append(cluster[0])
        else:
            solution.append(chosen[0])

    return solution

#No Repair Heuristic
def bitstring_to_outputed_solution(bitlist):

    selected_nodes = [i for i, b in enumerate(bitlist) if b == 1]

    return selected_nodes


def to_bitstring(integer, num_bits):
    result = np.binary_repr(integer, width=num_bits)
    return [int(digit) for digit in result]
    

objective_func_vals = []


def cost_func_estimator(params, ansatz, hamiltonian, estimator):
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

    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            data = json.load(f)
    else:
        data = {}

    data[str(key)] = new_data

    # Write back to file
    with open(file_path, "w") as f:
        if encoder:
            json.dump(data, f, cls=encoder, indent=indent)
        else:
            json.dump(data, f, indent=indent)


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

    # Fix 1: backend and pass manager must be ready before transpiling the circuit
    backend = get_backend(use_real_ibm)
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend)

    candidate_circuit = pm.run(circuit)
    fig = candidate_circuit.draw("mpl", fold=False, idle_wires=False)

    out_dir = os.path.join(results_folder, "candidate_circuits")
    os.makedirs(out_dir, exist_ok=True)

    fig.savefig(
        os.path.join(out_dir, f"{instance_key}_candidate_circuit.png")
    )

    plt.close(fig)

    T = 7.5
    initial_beta = [-(1 - i / reps) * T / reps for i in range(reps)]
    initial_gamma = [(i / reps) * T / reps for i in range(reps)]
    init_params = np.concatenate([initial_beta, initial_gamma])

    print(backend)

    # Fix 3: use the selected backend for both paths; only enable IBM noise-mitigation on real hardware
    estimator = Estimator(mode=backend)
    estimator.options.default_shots = 1000

    if use_real_ibm:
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

    optimized_circuit = candidate_circuit.assign_parameters(result.x)
    fig = optimized_circuit.draw("mpl", fold=False, idle_wires=False)

    out_dir = os.path.join(results_folder, "optimized_circuits")
    os.makedirs(out_dir, exist_ok=True)

    fig.savefig(
        os.path.join(out_dir, f"{instance_key}_optimized_circuit.png")
    )
    plt.close(fig)

    sampler = Sampler(mode=backend)
    sampler.options.default_shots = 10000

    if use_real_ibm:
        sampler.options.dynamical_decoupling.enable = True
        sampler.options.dynamical_decoupling.sequence_type = "XY4"
        sampler.options.twirling.enable_gates = True
        sampler.options.twirling.num_randomizations = "auto"
        sampler.options.max_execution_time = 16

    pub = (optimized_circuit,)
    job = sampler.run([pub], shots=int(1e4))
    counts_int = job.result()[0].data.meas.get_int_counts()
    counts_bin = job.result()[0].data.meas.get_counts()

    if use_real_ibm:
        metrics = job.metrics()
        quantum_seconds = metrics["usage"]["quantum_seconds"]
    else:
        quantum_seconds = 0.0


    save_json_by_key(
        file_path=f"{results_folder}/job_result.json",
        key=instance_key,
        new_data=job.result(),
        encoder=RuntimeEncoder,
    )

    if use_real_ibm:
        job_info = {
            "job_id": job.job_id(),
            "backend_name": str(backend),
            "status": job.status(),
            "quantum_seconds": quantum_seconds,
        }
    else:
        job_info = {
            "backend_name": str(backend),
            "quantum_seconds": quantum_seconds,
        }

    save_json_by_key(
        file_path=f"{results_folder}/job_info.json",
        key=instance_key,
        new_data=job_info,
    )


    shots = sum(counts_int.values())
    final_distribution_int = {key: val / shots for key, val in counts_int.items()}
    final_distribution_bin = {key: val / shots for key, val in counts_bin.items()}

    keys = list(final_distribution_int.keys())
    values = list(final_distribution_int.values())
    most_likely = keys[np.argmax(np.abs(values))]
    most_likely_bitstring = to_bitstring(most_likely, num_qubits)
    most_likely_bitstring.reverse()
    
    print("Result bitstring:", most_likely_bitstring)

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

    solution = bitstring_to_outputed_solution(most_likely_bitstring)
    #solution = bitstring_to_valid_gtsp_solution(most_likely_bitstring, instance.gtsp_set_section)
    cost = calculateSolutionCost(solution, instance)
    return solution, cost, quantum_seconds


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
    
    group = config["runName"]
    
    results_folder = f"results/{group}"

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
