"""qaoa_circuit.py

QAOA circuit builder utilities.

This module is intentionally *small* and defines a stable interface between
"problem → QUBO" code and "QAOA execution" code.

Key additions compared to the original p=1 MVP:
  1) Optional measurement: build circuits with or without final measurement.
     - With measurement: for Sampler/counts workflows.
     - Without measurement: for Estimator workflows (recommended on IBM hardware).
  2) Constraint-preserving mixer (CPM) for common GTSP/QUBO "one-hot" constraints.
     - Implemented as a per-partition XY mixer which preserves Hamming-weight
       inside each partition.

Important caveats (why this can still fail later):
  - A CPM only preserves the constraints it was designed for (here: one-hot per
    partition). If your feasibility check includes additional constraints
    (e.g., subtour elimination), you still need post-processing/repair.
  - On real hardware, noise can still produce infeasible bitstrings even if the
    *ideal* unitary preserves feasibility. Keep feasibility checks for
    diagnostics/post-processing.
  - XY mixers require 2-qubit interactions; depth and routing can grow quickly
    if partitions are not mapped to nearby qubits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterVector


# -----------------------------
# Problem model
# -----------------------------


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
    h: Dict[int, float]  # Z terms
    J: Dict[Tuple[int, int], float]  # ZZ terms (i<j)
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
      - Diagonal quadratic terms (i==j) must be folded into linear_terms by the caller.
      - If quadratic terms are provided with i>j we normalize to i<j and merge.
    """

    if n <= 0:
        raise ValueError(f"n must be positive, got n={n}")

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

    # Drop exact zeros for cleanliness and circuit stability.
    h = {i: val for i, val in h.items() if val != 0.0}
    J = {k: val for k, val in J.items() if val != 0.0}

    return IsingModel(n=n, h=h, J=J, offset=offset)


# -----------------------------
# Constraint specification (one-hot)
# -----------------------------


@dataclass(frozen=True)
class OneHotConstraints:
    """One-hot constraints expressed as disjoint partitions of qubits.

    partitions is a list of groups; each group must have exactly one qubit in state |1>.

    Example (three clusters):
        partitions = [[0,1,2], [3,4], [5,6,7,8]]
    """

    partitions: Tuple[Tuple[int, ...], ...]

    @staticmethod
    def from_partitions(partitions: Sequence[Sequence[int]]) -> "OneHotConstraints":
        return OneHotConstraints(tuple(tuple(int(q) for q in part) for part in partitions))


def onehot_constraints_for_steps(n_nodes: int, n_steps: int) -> OneHotConstraints:
    """Build one-hot constraints for a Step×Node encoding.

    Assumes variable index mapping:
        idx(step, node) = step * n_nodes + node

    Returns disjoint one-hot groups per step:
        {step*n_nodes + 0, ..., step*n_nodes + (n_nodes-1)}

    This matches your directGTSP QUBO encoding with an N×K assignment matrix.
    """
    n_nodes = int(n_nodes)
    n_steps = int(n_steps)
    if n_nodes <= 0 or n_steps <= 0:
        raise ValueError(f"n_nodes and n_steps must be positive, got n_nodes={n_nodes}, n_steps={n_steps}")
    parts = [[t * n_nodes + i for i in range(n_nodes)] for t in range(n_steps)]
    return OneHotConstraints.from_partitions(parts)



def onehot_constraints_for_steps(N: int, K: int) -> OneHotConstraints:
    """Convenience helper for step×node encodings.

    For encodings with variables x[t,i] flattened as idx(t,i)=t*N+i, this returns
    disjoint one-hot partitions per step t:
        partitions[t] = { idx(t,0), ..., idx(t,N-1) }.

    This is suitable for mixer='xy_onehot' (or the alias mixer='xy_step').
    """
    return OneHotConstraints.from_partitions([[t * int(N) + i for i in range(int(N))] for t in range(int(K))])



def _validate_one_hot_constraints(n: int, constraints: OneHotConstraints) -> None:
    if n <= 0:
        raise ValueError(f"n must be positive, got n={n}")
    if not constraints.partitions:
        raise ValueError("OneHotConstraints.partitions must be non-empty")

    seen: set[int] = set()
    for g, part in enumerate(constraints.partitions):
        if len(part) == 0:
            raise ValueError(f"Partition {g} is empty")
        if len(set(part)) != len(part):
            raise ValueError(f"Partition {g} contains duplicate qubits: {part}")
        for q in part:
            if not (0 <= q < n):
                raise ValueError(f"Qubit index {q} in partition {g} out of range for n={n}")
            if q in seen:
                raise ValueError(
                    f"Qubit {q} appears in multiple partitions. "
                    "OneHotConstraints must be disjoint."
                )
            seen.add(q)


def _prepare_one_hot_basis_state(
    qc: QuantumCircuit,
    constraints: OneHotConstraints,
    choice: Union[str, Mapping[int, int]] = "first",
) -> None:
    """Prepare a feasible computational basis state for one-hot partitions.

    By default, sets the first qubit in each partition to |1>.

    Args:
        qc: circuit (assumed empty / at start)
        constraints: OneHotConstraints
        choice:
            - "first": choose the first index in each partition
            - dict {partition_index -> qubit_index}: choose explicitly
              (qubit_index must be contained in that partition)
    """

    if choice == "first":
        for part in constraints.partitions:
            qc.x(part[0])
        return

    if isinstance(choice, Mapping):
        for g, part in enumerate(constraints.partitions):
            if g not in choice:
                raise ValueError(
                    f"Missing choice for partition {g}. Provide all partitions or use choice='first'."
                )
            q = int(choice[g])
            if q not in part:
                raise ValueError(f"Chosen qubit {q} not in partition {g}: {part}")
            qc.x(q)
        return

    raise ValueError("choice must be 'first' or a mapping {partition_index: qubit}")


# -----------------------------
# Circuit layers
# -----------------------------


def add_cost_layer(qc: QuantumCircuit, ising: IsingModel, gamma: Parameter) -> None:
    """Append the Ising cost layer U_C(gamma) to qc."""

    # Deterministic ordering improves reproducibility and transpilation caching.
    for i in sorted(ising.h.keys()):
        h_i = ising.h[i]
        # RZ(theta) = exp(-i theta/2 Z). We need exp(-i gamma * h_i Z)
        # -> theta = 2*gamma*h_i.
        qc.rz(2.0 * gamma * h_i, i)

    for (i, j) in sorted(ising.J.keys()):
        J_ij = ising.J[(i, j)]
        # RZZ(theta) = exp(-i theta/2 Z⊗Z). Need exp(-i gamma * J_ij Z⊗Z)
        # -> theta = 2*gamma*J_ij.
        qc.rzz(2.0 * gamma * J_ij, i, j)


def add_x_mixer_layer(qc: QuantumCircuit, beta: Parameter) -> None:
    """Append the standard X mixer layer U_M(beta) = exp(-i beta Σ X_i)."""

    qc.rx(2.0 * beta, range(qc.num_qubits))


def _pair_edges_for_partition(part: Sequence[int], topology: str) -> List[Tuple[int, int]]:
    if len(part) < 2:
        return []
    if topology == "ring":
        edges = [(part[i], part[i + 1]) for i in range(len(part) - 1)]
        edges.append((part[-1], part[0]))
        return edges
    if topology == "chain":
        return [(part[i], part[i + 1]) for i in range(len(part) - 1)]
    if topology == "complete":
        return [(part[i], part[j]) for i in range(len(part)) for j in range(i + 1, len(part))]
    raise ValueError("topology must be one of {'ring','chain','complete'}")


def add_xy_onehot_mixer_layer(
    qc: QuantumCircuit,
    beta: Parameter,
    constraints: OneHotConstraints,
    *,
    topology: str = "ring",
) -> None:
    """Constraint-preserving mixer for one-hot partitions.

    Implements a per-partition XY mixer:
        U_M(beta) = exp(-i beta * Σ_{(u,v) in E(part)} (X_u X_v + Y_u Y_v))

    This preserves the Hamming weight within each partition as long as edges do
    not connect different partitions.

    Implementation: for each edge (u,v), apply RXX(2*beta) and RYY(2*beta).
    For a fixed pair, XX and YY commute, so this exactly matches exp(-i beta(XX+YY)).

    topology controls E(part):
      - 'ring':  u0-u1-u2-...-u_{m-1}-u0  (good mixing, low depth)
      - 'chain': u0-u1-...-u_{m-1}        (lowest gate count)
      - 'complete': all pairs             (best mixing, expensive)
    """

    _validate_one_hot_constraints(qc.num_qubits, constraints)

    for part in constraints.partitions:
        edges = _pair_edges_for_partition(part, topology)
        if not edges:
            # A size-1 partition is incompatible with one-hot (it would force that qubit to be 1 always).
            # We do not error hard because it might be intentional, but it usually indicates a bug.
            continue

        for (u, v) in edges:
            # Use method calls if available; otherwise append gates.
            try:
                qc.rxx(2.0 * beta, u, v)
            except AttributeError:  # pragma: no cover
                from qiskit.circuit.library import RXXGate

                qc.append(RXXGate(2.0 * beta), [u, v])

            try:
                qc.ryy(2.0 * beta, u, v)
            except AttributeError:  # pragma: no cover
                from qiskit.circuit.library import RYYGate

                qc.append(RYYGate(2.0 * beta), [u, v])


# -----------------------------
# Public builders
# -----------------------------


def build_qaoa_circuit(
    ising: IsingModel,
    *,
    p: int = 1,
    mixer: str = "x",
    constraints: Optional[OneHotConstraints] = None,
    initial_state: str = "uniform",
    onehot_choice: Union[str, Mapping[int, int]] = "first",
    measure: bool = True,
    insert_barriers: bool = False,
    xy_topology: str = "ring",
) -> tuple[QuantumCircuit, Sequence[Parameter], Sequence[Parameter]]:
    """Build a parametrized QAOA circuit.

    Args:
        ising: IsingModel in Z/ZZ form.
        p: QAOA depth.
        mixer:
            - 'x': standard RX mixer
            - 'xy_onehot': constraint-preserving XY mixer within one-hot partitions
            - 'xy_step': alias for 'xy_onehot' (use with onehot_constraints_for_steps)
        constraints: required when mixer='xy_onehot'.
        initial_state:
            - 'uniform': applies H^{⊗n} (compatible with mixer='x')
            - 'onehot_basis': prepares a feasible basis state (required for 'xy_onehot')
        onehot_choice: only used for initial_state='onehot_basis'.
        measure: if True, add measure_all() at the end.
        insert_barriers: insert barriers between blocks (useful for debugging; can hurt transpilation).
        xy_topology: edge pattern within each one-hot partition.

    Returns:
        (qc, gammas, betas) where gammas/betas are sequences of Parameters.

    Notes on IBM hardware:
      - If you transpile and then evaluate an observable (Estimator), you must apply the circuit layout
        to the observable externally (SparsePauliOp.apply_layout).
      - For Sampler/counts workflows, qubit/bit ordering is still your responsibility.
    """

    if p <= 0:
        raise ValueError(f"p must be >= 1, got p={p}")
    n = int(ising.n)
    if n <= 0:
        raise ValueError(f"ising.n must be positive, got n={n}")

    qc = QuantumCircuit(n)

    mixer = mixer.lower().strip()
    if mixer == "xy_step":
        # Alias: step-preserving XY mixer. Requires step one-hot constraints.
        mixer = "xy_onehot"
    initial_state = initial_state.lower().strip()

    if mixer == "x":
        if initial_state != "uniform":
            raise ValueError("For mixer='x', initial_state must be 'uniform' (H^n)")
        qc.h(range(n))
    elif mixer == "xy_onehot":
        if constraints is None:
            raise ValueError("mixer='xy_onehot' requires constraints=OneHotConstraints")
        _validate_one_hot_constraints(n, constraints)
        if initial_state != "onehot_basis":
            raise ValueError(
                "For mixer='xy_onehot', initial_state must be 'onehot_basis' "
                "(start in the feasible subspace)."
            )
        _prepare_one_hot_basis_state(qc, constraints, choice=onehot_choice)
    else:
        raise ValueError("mixer must be one of {'x','xy_onehot'}")

    if p == 1:
        gammas: Sequence[Parameter] = (Parameter("gamma"),)
        betas: Sequence[Parameter] = (Parameter("beta"),)
    else:
        # ParameterVector produces parameters named like gamma[0], gamma[1], ...
        gammas = tuple(ParameterVector("gamma", p))
        betas = tuple(ParameterVector("beta", p))

    for layer in range(p):
        add_cost_layer(qc, ising, gammas[layer])
        if insert_barriers:
            qc.barrier()

        if mixer == "x":
            add_x_mixer_layer(qc, betas[layer])
        else:  # mixer == "xy_onehot"
            # constraints validated above
            add_xy_onehot_mixer_layer(qc, betas[layer], constraints, topology=xy_topology)

        if insert_barriers:
            qc.barrier()

    if measure:
        qc.measure_all()

    return qc, gammas, betas


def build_qaoa_p1_circuit(
    ising: IsingModel,
    *,
    mixer: str = "x",
    constraints: Optional[OneHotConstraints] = None,
    measure: bool = True,
    xy_topology: str = "ring",
) -> tuple[QuantumCircuit, Parameter, Parameter]:
    """Backward compatible p=1 builder.

    Existing code expects: (qc, gamma, beta) and an always-measured circuit.
    Defaults preserve that behavior.
    """

    if mixer.lower().strip() == "x":
        qc, gammas, betas = build_qaoa_circuit(
            ising,
            p=1,
            mixer="x",
            initial_state="uniform",
            measure=measure,
            xy_topology=xy_topology,
        )
    else:
        qc, gammas, betas = build_qaoa_circuit(
            ising,
            p=1,
            mixer=mixer,
            constraints=constraints,
            initial_state="onehot_basis",
            measure=measure,
            xy_topology=xy_topology,
        )

    return qc, gammas[0], betas[0]


# -----------------------------
# Optional: observable helper for Estimator workflows
# -----------------------------


def ising_to_sparse_pauli_op(ising: IsingModel):
    """Convert an IsingModel to a SparsePauliOp and return (op, offset).

    Qiskit convention: in a Pauli string, the *rightmost* character acts on qubit 0.
    """

    try:
        from qiskit.quantum_info import SparsePauliOp
    except Exception as exc:  # pragma: no cover
        raise ImportError("SparsePauliOp is not available. Install a full Qiskit distribution.") from exc

    n = int(ising.n)
    terms: List[Tuple[str, float]] = []

    for i in sorted(ising.h.keys()):
        h_i = float(ising.h[i])
        s = ["I"] * n
        s[n - 1 - i] = "Z"
        terms.append(("".join(s), h_i))

    for (i, j) in sorted(ising.J.keys()):
        J_ij = float(ising.J[(i, j)])
        s = ["I"] * n
        s[n - 1 - i] = "Z"
        s[n - 1 - j] = "Z"
        terms.append(("".join(s), J_ij))

    return SparsePauliOp.from_list(terms), float(ising.offset)
