import numpy as np
from qiskit import QuantumCircuit
from Noon_Bean import transform_instance
from QuantumBackends import get_aer_sampler, get_ibm_sampler
from Util.Dataclasses import GTSPInstance


from EdgeBasedEncoding import (
    edge_based_encoding_params,
    tsp_cost_from_bitstring
)


def apply_cost_phase(qc, gamma, cost_matrix, bits_per_city):
    n = qc.num_qubits

    for z in range(2 ** n):
        bitstring = format(z, f"0{n}b")
        cost = tsp_cost_from_bitstring(bitstring, cost_matrix, bits_per_city)
        qc.global_phase += -gamma * cost


def apply_mixer(qc, beta):
    for q in range(qc.num_qubits):
        qc.rx(2 * beta, q)


def build_qaoa_circuit(cost_matrix, gamma, beta):
    N = len(cost_matrix)
    bits_per_city, _, total_qubits = edge_based_encoding_params(N)

    qc = QuantumCircuit(total_qubits)
    qc.h(range(total_qubits))

    apply_cost_phase(qc, gamma, cost_matrix, bits_per_city)
    apply_mixer(qc, beta)

    qc.measure_all()
    return qc


def run_qaoa(cost_matrix, shots=1024):
    gamma = 0.5
    beta = 0.7

    qc = build_qaoa_circuit(cost_matrix, gamma, beta)

    sampler = get_aer_sampler()  # Aer simulator
    result = sampler.run([qc], shots=shots).result()

    # Modern Qiskit: get counts
    counts = result.quasi_dists[0].binary_probabilities()

    bits_per_city, _, _ = edge_based_encoding_params(len(cost_matrix))

    best_bitstring = min(
        counts,
        key=lambda bitstr: tsp_cost_from_bitstring(
            bitstr,
            cost_matrix,
            bits_per_city
        )
    )

    best_cost = tsp_cost_from_bitstring(
        best_bitstring,
        cost_matrix,
        bits_per_city
    )

    return best_bitstring, best_cost


#Sara Tesing 
def main():
    instance = GTSPInstance(
        filepath="data/testinstances/TestInstance.gtsp",
        name="TestInstance",
        problem_type="GTSP",
        comment="Kleine Testinstanz",
        dimension=6,
        gtsp_sets=3,
        edge_weight_type="EXPLICIT",
        edge_weight_format="FULL_MATRIX",
        edge_weights=[
            [0, 10, 15, 20, 25, 30],
            [10, 0, 35, 25, 17, 28],
            [15, 35, 0, 30, 20, 22],
            [20, 25, 30, 0, 14, 19],
            [25, 17, 20, 14, 0, 16],
            [30, 28, 22, 19, 16, 0]
        ],
        gtsp_set_section=[
            [1, 2, 5],
            [0, 3, 4],
            #[5, 3]
        ]
    )

    atsp_matrix = transform_instance(instance)

    bitstring, cost = run_qaoa(atsp_matrix)

    print("Best bitstring:", bitstring)
    print("Cost:", cost)


if __name__ == "__main__":
    main()
