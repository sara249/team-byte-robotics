"""
QAOA p=1 skeleton for QUBO/Ising in Qiskit.

- Build parametrized circuit:
  H on all qubits
  Cost block: Z terms + ZZ terms (RZ / RZZ)
  Mixer block: RX on all qubits
  Measure all

- Run locally (Aer if available, otherwise StatevectorSampler)
- Compute expected Ising energy from counts
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple, Optional

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter


# ---------------------------
# Term representations
# ---------------------------

@dataclass(frozen=True)
class IsingModel:
    """
    H(z) = offset + sum_i h[i] * z_i + sum_{i<j} J[(i,j)] * z_i * z_j
    where z_i in {+1, -1} corresponds to measurement eigenvalues of Z:
      bit 0 -> z=+1, bit 1 -> z=-1  (z = 1 - 2*bit)
    """
    n: int
    h: Dict[int, float]                  # Z terms
    J: Dict[Tuple[int, int], float]      # ZZ terms (i<j)
    offset: float = 0.0


def qubo_terms_to_ising(
    n: int,
    linear_terms: Iterable[Tuple[int, float]],          # a_i * x_i
    quadratic_terms: Iterable[Tuple[int, int, float]],  # b_ij * x_i x_j, i<j recommended
) -> IsingModel:
    """
    Convert QUBO in {0,1} variables to Ising in {+1,-1} using x = (1 - z)/2.

    QUBO: E(x) = sum_i a_i x_i + sum_{i<j} b_ij x_i x_j
    Ising: E(z) = offset + sum_i h_i z_i + sum_{i<j} J_ij z_i z_j
    """
    h: Dict[int, float] = {i: 0.0 for i in range(n)}
    J: Dict[Tuple[int, int], float] = {}
    offset = 0.0

    # linear: a_i x_i = a_i/2 - (a_i/2) z_i
    for i, a in linear_terms:
        offset += a / 2.0
        h[i] += -a / 2.0

    # quadratic: b x_i x_j = b/4 - (b/4) z_i - (b/4) z_j + (b/4) z_i z_j
    for i, j, b in quadratic_terms:
        if i == j:
            raise ValueError("Quadratic term requires i != j. Put diagonals into linear_terms if needed.")
        if i > j:
            i, j = j, i
        offset += b / 4.0
        h[i] += -b / 4.0
        h[j] += -b / 4.0
        J[(i, j)] = J.get((i, j), 0.0) + (b / 4.0)

    # remove exact zeros for tidiness
    h = {i: val for i, val in h.items() if abs(val) > 0.0}
    J = {k: val for k, val in J.items() if abs(val) > 0.0}

    return IsingModel(n=n, h=h, J=J, offset=offset)


# ---------------------------
# QAOA p=1 circuit builder
# ---------------------------

def build_qaoa_p1_circuit(ising: IsingModel) -> Tuple[QuantumCircuit, Parameter, Parameter]:
    """
    Implements U = Mixer(beta) ∘ Cost(gamma) ∘ H^{⊗n}, then measure_all.

    Conventions:
    - For Ising cost H = sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j
      We implement exp(-i gamma H) using:
        RZ(2*gamma*h_i) because RZ(theta)=exp(-i theta/2 Z)
        RZZ(2*gamma*J_ij) because RZZ(theta)=exp(-i theta/2 Z⊗Z)
    - Mixer exp(-i beta sum_i X_i) implemented by RX(2*beta) on each qubit.
    """
    n = ising.n
    gamma = Parameter("gamma")
    beta = Parameter("beta")

    qc = QuantumCircuit(n)
    qc.h(range(n))

    # Cost block: Z terms
    for i, h_i in ising.h.items():
        qc.rz(2.0 * gamma * h_i, i)

    # Cost block: ZZ terms
    for (i, j), J_ij in ising.J.items():
        qc.rzz(2.0 * gamma * J_ij, i, j)

    # Mixer block: X terms
    qc.rx(2.0 * beta, range(n))

    qc.measure_all()
    return qc, gamma, beta


# ---------------------------
# Running locally (Aer preferred; fallback to StatevectorSampler)
# ---------------------------

def run_local_counts(
    circuit: QuantumCircuit,
    gamma_param: Parameter,
    beta_param: Parameter,
    gamma_val: float,
    beta_val: float,
    shots: int = 2000,
) -> Dict[str, int]:
    """
    Returns measurement counts as dict(bitstring -> count).
    """
    bound = circuit.assign_parameters({gamma_param: gamma_val, beta_param: beta_val}, inplace=False)

    # Try Aer (shot-based) first
    try:
        from qiskit_aer import AerSimulator
        backend = AerSimulator()
        tqc = transpile(bound, backend=backend, optimization_level=1)
        job = backend.run(tqc, shots=shots)
        result = job.result()
        return result.get_counts()
    except Exception:
        # Fallback: reference primitive sampler (statevector-based)
        from qiskit.primitives import StatevectorSampler
        sampler = StatevectorSampler()
        job = sampler.run([(bound, None)], shots=shots)  # PUB: (circuit, parameter_values)
        pub_result = job.result()[0]
        return pub_result.data.meas.get_counts()


# ---------------------------
# Scoring: expected Ising energy from counts
# ---------------------------

def _bitstring_to_z_list(bitstring: str, n: int, reverse: bool = True) -> List[int]:
    """
    Qiskit count keys are typically ordered with qubit 0 as the rightmost bit.
    reverse=True interprets the rightmost char as qubit 0 (common, measure_all()).
    """
    s = bitstring.replace(" ", "")
    if len(s) != n:
        raise ValueError(f"Bitstring length {len(s)} does not match n={n}: '{bitstring}'")
    if reverse:
        s = s[::-1]
    # bit '0' -> z=+1, bit '1' -> z=-1
    return [1 if b == "0" else -1 for b in s]


def ising_energy_from_bitstring(ising: IsingModel, bitstring: str, reverse: bool = True) -> float:
    z = _bitstring_to_z_list(bitstring, ising.n, reverse=reverse)
    e = ising.offset
    for i, h_i in ising.h.items():
        e += h_i * z[i]
    for (i, j), J_ij in ising.J.items():
        e += J_ij * z[i] * z[j]
    return float(e)


def summarize_counts(
    ising: IsingModel,
    counts: Dict[str, int],
    reverse_bits: bool = True,
) -> Dict[str, object]:
    shots = sum(counts.values())
    energies = {b: ising_energy_from_bitstring(ising, b, reverse=reverse_bits) for b in counts}
    exp_energy = sum(energies[b] * c for b, c in counts.items()) / max(shots, 1)
    best_bitstring = min(energies, key=lambda b: energies[b])
    return {
        "shots": shots,
        "expected_energy": exp_energy,
        "best_bitstring": best_bitstring,
        "best_energy": energies[best_bitstring],
    }


# ---------------------------
# Example usage (toy model)
# ---------------------------

if __name__ == "__main__":
    # Example: build a tiny Ising model directly (replace later with QUBO->Ising from your other team)
    ising = IsingModel(
        n=4,
        h={0: 0.7, 1: -0.2, 2: 0.3},
        J={(0, 1): 0.9, (1, 2): -0.4},
        offset=0.0,
    )

    qc, gamma, beta = build_qaoa_p1_circuit(ising)
    counts = run_local_counts(qc, gamma, beta, gamma_val=0.8, beta_val=0.6, shots=4000)
    summary = summarize_counts(ising, counts)

    print("Expected energy:", summary["expected_energy"])
    print("Best bitstring:", summary["best_bitstring"])
    print("Best energy:", summary["best_energy"])
