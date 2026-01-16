"""
qaoa_circuit.py

QAOA (p=1) circuit builder for QUBO/Ising-style cost functions.

Design goals:
- Minimal, stable "contract" between the QUBO-producing team and the QAOA team:
    n (number of variables/qubits)
    linear terms:    a_i * x_i
    quadratic terms: b_ij * x_i * x_j, with i < j
- Build a parametrized QAOA p=1 circuit:
    H^{⊗n} -> Cost(gamma) -> Mixer(beta) -> measure_all()

Notes:
- Internally, we run QAOA on an Ising model in Z/ZZ form, because that maps naturally to gates.
- We provide a QUBO -> Ising converter (x in {0,1} -> z in {+1,-1}).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter


@dataclass(frozen=True)
class IsingModel:
    """Ising cost model in Z-basis eigenvalues.

    Energy function:
        E(z) = offset + sum_i h[i] * z_i + sum_{i<j} J[(i,j)] * z_i * z_j

    where z_i ∈ {+1, -1} corresponds to measuring Z on qubit i:
        bit 0 -> z = +1
        bit 1 -> z = -1
      i.e., z = 1 - 2*bit
    """
    n: int
    h: Dict[int, float]                  # Z terms
    J: Dict[Tuple[int, int], float]      # ZZ terms (i<j)
    offset: float = 0.0


def qubo_terms_to_ising(
    n: int,
    linear_terms: Iterable[Tuple[int, float]],
    quadratic_terms: Iterable[Tuple[int, int, float]],
) -> IsingModel:
    """Convert QUBO terms (x in {0,1}) to an Ising model (z in {+1,-1}).

    Uses x = (1 - z)/2.

    QUBO:
        E(x) = sum_i a_i x_i + sum_{i<j} b_ij x_i x_j
    Ising:
        E(z) = offset + sum_i h_i z_i + sum_{i<j} J_ij z_i z_j

    Notes:
    - Diagonal terms (i==j) should be folded into linear_terms by the caller.
    - If you pass i>j we normalize to i<j and merge coefficients.
    """
    h: Dict[int, float] = {i: 0.0 for i in range(n)}
    J: Dict[Tuple[int, int], float] = {}
    offset = 0.0

    for i, a in linear_terms:
        if not (0 <= i < n):
            raise ValueError(f"Linear term index out of range: i={i} with n={n}")
        offset += a / 2.0
        h[i] += -a / 2.0

    for i, j, b in quadratic_terms:
        if i == j:
            raise ValueError("Quadratic term requires i != j. Put diagonals into linear_terms.")
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError(f"Quadratic term index out of range: ({i},{j}) with n={n}")
        if i > j:
            i, j = j, i

        offset += b / 4.0
        h[i] += -b / 4.0
        h[j] += -b / 4.0
        J[(i, j)] = J.get((i, j), 0.0) + (b / 4.0)

    h = {i: val for i, val in h.items() if val != 0.0}
    J = {k: val for k, val in J.items() if val != 0.0}

    return IsingModel(n=n, h=h, J=J, offset=offset)


def build_qaoa_p1_circuit(ising: IsingModel) -> tuple[QuantumCircuit, Parameter, Parameter]:
    """Build a parametrized QAOA p=1 circuit.

    Cost unitary for Ising H = sum h_i Z_i + sum J_ij Z_i Z_j is implemented via:
      RZ(2*gamma*h_i)  since RZ(theta)=exp(-i theta/2 Z)
      RZZ(2*gamma*J_ij) since RZZ(theta)=exp(-i theta/2 Z⊗Z)

    Mixer is RX(2*beta) on each qubit.

    Returns:
        (qc, gamma, beta)
    """
    n = ising.n
    gamma = Parameter("gamma")
    beta = Parameter("beta")

    qc = QuantumCircuit(n)
    qc.h(range(n))

    for i, h_i in ising.h.items():
        qc.rz(2.0 * gamma * h_i, i)

    for (i, j), J_ij in ising.J.items():
        qc.rzz(2.0 * gamma * J_ij, i, j)

    qc.rx(2.0 * beta, range(n))
    qc.measure_all()
    return qc, gamma, beta
