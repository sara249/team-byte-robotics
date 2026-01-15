"""
run_local.py

Local execution helpers for the QAOA p=1 MVP.

- Runs a parametrized circuit with concrete (gamma, beta)
- Returns shot-based counts (bitstring -> count)
- Computes the expected Ising energy from counts and the best observed bitstring

Prefers Qiskit Aer (AerSimulator) if installed; otherwise falls back to the reference
primitive StatevectorSampler.

Quick test:
    python run_local.py
"""

from __future__ import annotations

from typing import Dict, List

from qiskit import transpile
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter


from .qaoa_circuit import IsingModel, build_qaoa_p1_circuit

from qiskit_aer import AerSimulator
backend = AerSimulator(method="matrix_product_state")  # oder "mps"


def run_counts_local(
    circuit: QuantumCircuit,
    gamma_param: Parameter,
    beta_param: Parameter,
    gamma_val: float,
    beta_val: float,
    shots: int = 2000,
) -> Dict[str, int]:
    """Execute the circuit locally and return measurement counts."""
    bound = circuit.assign_parameters(
        {gamma_param: float(gamma_val), beta_param: float(beta_val)},
        inplace=False,
    )

    n = bound.num_qubits

    try:
        from qiskit_aer import AerSimulator  # type: ignore

        # Für größere n: MPS statt Statevector
        method = "matrix_product_state" if n > 30 else "automatic"
        backend = AerSimulator(method=method)

        tqc = transpile(bound, backend=backend, optimization_level=1)
        result = backend.run(tqc, shots=int(shots)).result()
        return result.get_counts()
    
        """from qiskit_aer import AerSimulator  # type: ignore

        n = bound.num_qubits
        method = "matrix_product_state" if n > 30 else "automatic"
        backend = AerSimulator(method=method)

        # WICHTIG: nicht gegen backend-target transpilen (sonst coupling_map-limit)
        tqc = transpile(bound, basis_gates=backend.configuration().basis_gates, optimization_level=1)

        result = backend.run(tqc, shots=int(shots)).result()
        return result.get_counts()"""
        

    except ImportError:
        # Aer nicht installiert: Statevector nur für kleine n praktikabel
        if n > 30:
            raise RuntimeError(
                f"qiskit-aer not installed and n={n} too large for StatevectorSampler. "
                f"Install qiskit-aer or run a smaller instance."
            )

        from qiskit.primitives import StatevectorSampler
        sampler = StatevectorSampler()
        job = sampler.run([(bound, None)], shots=int(shots))
        pub_result = job.result()[0]
        return pub_result.data.meas.get_counts()


def _bitstring_to_z(bitstring: str, n: int, reverse_bits: bool = True) -> List[int]:
    """Convert measured bitstring to z-values in {+1,-1}."""
    s = bitstring.replace(" ", "")
    if len(s) != n:
        raise ValueError(f"Bitstring length {len(s)} does not match n={n}: '{bitstring}'")
    if reverse_bits:
        s = s[::-1]
    return [1 if b == "0" else -1 for b in s]


def ising_energy_of_bitstring(ising: IsingModel, bitstring: str, reverse_bits: bool = True) -> float:
    z = _bitstring_to_z(bitstring, ising.n, reverse_bits=reverse_bits)
    e = ising.offset
    for i, h_i in ising.h.items():
        e += h_i * z[i]
    for (i, j), J_ij in ising.J.items():
        e += J_ij * z[i] * z[j]
    return float(e)


def summarize_counts(ising: IsingModel, counts: Dict[str, int], reverse_bits: bool = True) -> Dict[str, object]:
    shots = int(sum(counts.values()))
    energies = {b: ising_energy_of_bitstring(ising, b, reverse_bits=reverse_bits) for b in counts}
    expected_energy = sum(energies[b] * c for b, c in counts.items()) / max(shots, 1)
    best_bitstring = min(energies, key=lambda b: energies[b])
    return {
        "shots": shots,
        "expected_energy": float(expected_energy),
        "best_bitstring": best_bitstring,
        "best_energy": float(energies[best_bitstring]),
    }


if __name__ == "__main__":
    # Toy example to validate the plumbing (replace with QUBO team's output later)
    ising = IsingModel(
        n=4,
        h={0: 0.7, 1: -0.2, 2: 0.3},
        J={(0, 1): 0.9, (1, 2): -0.4},
        offset=0.0,
    )
    qc, gamma, beta = build_qaoa_p1_circuit(ising)
    counts = run_counts_local(qc, gamma, beta, gamma_val=0.8, beta_val=0.6, shots=4000)
    summary = summarize_counts(ising, counts)
    print("Shots:", summary["shots"])
    print("Expected energy:", summary["expected_energy"])
    print("Best bitstring:", summary["best_bitstring"])
    print("Best energy:", summary["best_energy"])
