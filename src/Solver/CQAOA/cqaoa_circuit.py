"""cqaoa_circuit.py — Constrained QAOA (C-QAOA) circuit builder.

This is the core module of the C-QAOA algorithm. It defines the Ising model,
builds the parametrized quantum circuit, and implements both the standard X
mixer and the constraint-preserving XY mixer.

=== Algorithm overview (for reproduction) ===

1.  PROBLEM ENCODING  (Step x Node, N*K qubits)
    Each GTSP tour is encoded as a binary assignment matrix x[t, i]:
        x[t, i] = 1  iff  node i is visited at step t
    Qubit index:  idx(t, i) = t * N + i
    Total qubits: N * K   (N = graph nodes, K = clusters / tour steps)

    A *feasible* bitstring satisfies two constraints:
        (a) One-hot per step:      sum_i x[t,i] = 1  for all t
        (b) Cluster-once:          each cluster is represented in exactly one step

2.  ISING HAMILTONIAN  (cost function in Z-basis)
    The GTSP QUBO (x in {0,1}) is converted to an Ising Hamiltonian
    (z in {+1,-1}) via the substitution  x = (1 - z) / 2:

        H_C = offset + sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j

    Minimizing <H_C> is equivalent to minimizing the GTSP tour cost.

3.  C-QAOA CIRCUIT  (p alternating layers)

    Initial state  |s>:
        - X mixer:  uniform superposition  H^{xn} |0> = |+>^n
        - XY mixer: a *feasible* computational basis state
          (one qubit per step is set to |1>, all others to |0>)

    For each layer l = 1 ... p:
        Cost layer    U_C(gamma_l):  exp(-i * gamma_l * H_C)
        Mixer layer   U_M(beta_l):   see below

    Measurement in the Z basis.

4.  COST LAYER  U_C(gamma)
    Decomposed into single- and two-qubit rotation gates:
        RZ(2*gamma*h_i)      on each qubit i      -- implements exp(-i*gamma*h_i*Z_i)
        RZZ(2*gamma*J_ij)    on each pair (i,j)   -- implements exp(-i*gamma*J_ij*Z_i*Z_j)

5.  MIXER LAYER  U_M(beta)

    (a) Standard X mixer  (mixer='x'):
            U_M(beta) = exp(-i * beta * sum_i X_i)
        Implemented as  RX(2*beta)  on every qubit.
        Does NOT preserve feasibility -- requires penalty-based QUBO enforcement.

    (b) Constraint-Preserving XY mixer  (mixer='xy_step', C-QAOA):
            U_M(beta) = product_{t=0}^{K-1}  exp(-i * beta * H_XY^(t))
        where  H_XY^(t) = sum_{(u,v) in E(t)}  (X_u X_v + Y_u Y_v)
        and E(t) is the edge set *within* the qubit group for step t.

        The XX+YY interaction is the quantum hopping term: it swaps
        amplitude between |...10...> and |...01...> while preserving
        Hamming weight.  Starting from a one-hot initial state, the
        circuit *never leaves the one-hot subspace* (for ideal gates).

        Implemented as  RXX(2*beta) * RYY(2*beta)  per edge.
        Edge topology options: 'ring' (default), 'chain', 'complete'.

        NOTE: On real hardware, noise can still produce infeasible
        bitstrings. Always run postprocessing (solution.py) to filter.

6.  PARAMETER OPTIMIZATION
    gamma and beta are variational parameters optimised classically
    to minimise the expected energy  <psi(gamma,beta)|H_C|psi(gamma,beta)>.
    See run_cqaoa.py for grid search and SPSA implementations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterVector


# =============================================================================
# Ising model  (canonical definition -- import from here, not qubo_parser.py)
# =============================================================================

@dataclass(frozen=True)
class IsingModel:
    """Ising cost Hamiltonian in the Z-basis.

    Energy:  E(z) = offset + sum_i h[i]*z_i + sum_{i<j} J[(i,j)]*z_i*z_j

    Convention:  z_i = +1 when qubit i is measured as |0>,
                 z_i = -1 when qubit i is measured as |1>.
    i.e.  z = 1 - 2*bit
    """
    n: int
    h: Dict[int, float]               # linear Z terms
    J: Dict[Tuple[int, int], float]   # quadratic ZZ terms (i < j)
    offset: float = 0.0


def qubo_terms_to_ising(
    n: int,
    linear_terms: Iterable[Tuple[int, float]],
    quadratic_terms: Iterable[Tuple[int, int, float]],
) -> IsingModel:
    """Convert QUBO terms (x in {0,1}) to an Ising model (z in {+1,-1}).

    Substitution:  x_i = (1 - z_i) / 2

    QUBO:   E(x) = sum_i a_i x_i + sum_{i<j} b_ij x_i x_j
    Ising:  E(z) = offset + sum_i h_i z_i + sum_{i<j} J_ij z_i z_j

    Mapping:
        h_i    += -a_i / 2
        h_i    += -b_ij / 4    (from each quadratic term involving i)
        J_ij    = b_ij / 4
        offset += a_i / 2  +  b_ij / 4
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

    # Drop exact zeros to keep circuits sparse
    h = {i: val for i, val in h.items() if val != 0.0}
    J = {k: val for k, val in J.items() if val != 0.0}

    return IsingModel(n=n, h=h, J=J, offset=offset)


# =============================================================================
# One-hot constraints  (Step x Node encoding)
# =============================================================================

@dataclass(frozen=True)
class OneHotConstraints:
    """Disjoint qubit partitions that must each contain exactly one |1>.

    In the Step x Node encoding, each partition corresponds to one step t
    and contains all qubit indices {idx(t,0), ..., idx(t,N-1)}.

    Example (K=3 steps, N=2 nodes each):
        partitions = ((0,1), (2,3), (4,5))
    """
    partitions: Tuple[Tuple[int, ...], ...]

    @staticmethod
    def from_partitions(partitions: Sequence[Sequence[int]]) -> "OneHotConstraints":
        return OneHotConstraints(tuple(tuple(int(q) for q in part) for part in partitions))


def onehot_constraints_for_steps(N: int, K: int) -> OneHotConstraints:
    """Build one-hot constraints for the Step x Node encoding.

    Variable layout:  idx(t, i) = t * N + i
    Returns K partitions, one per step:
        partitions[t] = {t*N + 0, ..., t*N + (N-1)}

    Args:
        N: number of graph nodes (DIMENSION in the instance file)
        K: number of steps / clusters (GTSP_SETS)
    """
    return OneHotConstraints.from_partitions(
        [[t * int(N) + i for i in range(int(N))] for t in range(int(K))]
    )


def _validate_one_hot_constraints(n: int, constraints: OneHotConstraints) -> None:
    """Raise ValueError if constraints are invalid for a circuit of n qubits."""
    if n <= 0:
        raise ValueError(f"n must be positive, got n={n}")
    if not constraints.partitions:
        raise ValueError("OneHotConstraints.partitions must be non-empty")

    seen: set = set()
    for g, part in enumerate(constraints.partitions):
        if len(part) == 0:
            raise ValueError(f"Partition {g} is empty")
        if len(set(part)) != len(part):
            raise ValueError(f"Partition {g} contains duplicate qubits: {part}")
        for q in part:
            if not (0 <= q < n):
                raise ValueError(f"Qubit {q} in partition {g} out of range for n={n}")
            if q in seen:
                raise ValueError(f"Qubit {q} appears in multiple partitions.")
            seen.add(q)


# =============================================================================
# Initial state preparation
# =============================================================================

def _prepare_one_hot_basis_state(
    qc: QuantumCircuit,
    constraints: OneHotConstraints,
    choice: Union[str, Mapping[int, int]] = "first",
) -> None:
    """Prepare a feasible computational basis state for the XY mixer.

    The XY mixer requires the initial state to already be in the feasible
    subspace (one |1> per partition).  This function sets exactly one qubit
    per partition to |1> by applying X gates.

    Args:
        choice: 'first' sets the first qubit in each partition.
                A dict {partition_index: qubit_index} chooses explicitly.
    """
    if choice == "first":
        for part in constraints.partitions:
            qc.x(part[0])
        return

    if isinstance(choice, Mapping):
        for g, part in enumerate(constraints.partitions):
            if g not in choice:
                raise ValueError(f"Missing choice for partition {g}.")
            q = int(choice[g])
            if q not in part:
                raise ValueError(f"Chosen qubit {q} not in partition {g}: {part}")
            qc.x(q)
        return

    raise ValueError("choice must be 'first' or a mapping {partition_index: qubit}")


# =============================================================================
# Circuit layers
# =============================================================================

def add_cost_layer(qc: QuantumCircuit, ising: IsingModel, gamma: Any) -> None:
    """Append the cost unitary  U_C(gamma) = exp(-i*gamma*H_C)  to qc.

    Gate decomposition:
        RZ(2*gamma*h_i)    on qubit i      for each linear term h_i
        RZZ(2*gamma*J_ij)  on qubits i,j  for each quadratic term J_ij

    This follows from:
        RZ(theta) = exp(-i*(theta/2)*Z)   ->  theta = 2*gamma*h_i
        RZZ(theta) = exp(-i*(theta/2)*ZZ) ->  theta = 2*gamma*J_ij
    """
    for i in sorted(ising.h.keys()):
        qc.rz(2.0 * gamma * ising.h[i], i)

    for (i, j) in sorted(ising.J.keys()):
        qc.rzz(2.0 * gamma * ising.J[(i, j)], i, j)


def add_x_mixer_layer(qc: QuantumCircuit, beta: Any) -> None:
    """Append the standard X mixer  U_M(beta) = exp(-i*beta * sum_i X_i).

    Implemented as  RX(2*beta)  on every qubit.
    Does NOT preserve feasibility -- penalty terms in H_C must enforce constraints.
    """
    qc.rx(2.0 * beta, range(qc.num_qubits))


def _pair_edges_for_partition(part: Sequence[int], topology: str) -> List[Tuple[int, int]]:
    """Return qubit pairs (edges) within a partition for the XY mixer."""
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
    beta: Any,
    constraints: OneHotConstraints,
    *,
    topology: str = "ring",
) -> None:
    """Append the constraint-preserving XY mixer  U_M(beta).

    For each partition t (one per step in the Step x Node encoding):
        U_M^(t)(beta) = exp(-i*beta * sum_{(u,v) in E(t)} (X_u X_v + Y_u Y_v))

    The XX+YY operator is the quantum hopping term: it swaps amplitude between
    |...10...> and |...01...> without changing Hamming weight.  Applied within
    disjoint partitions, it therefore preserves the one-hot property of each
    partition independently.

    Gate decomposition per edge (u, v):
        RXX(2*beta) = exp(-i*beta*X_u X_v)
        RYY(2*beta) = exp(-i*beta*Y_u Y_v)
        Combined:    exp(-i*beta*(X_u X_v + Y_u Y_v))   [XX and YY commute]

    topology options for edges within each partition:
        'ring'     (default) -- good mixing, moderate circuit depth
        'chain'              -- fewest gates, incomplete mixing for large partitions
        'complete'           -- best mixing, quadratic gate count per partition
    """
    _validate_one_hot_constraints(qc.num_qubits, constraints)

    for part in constraints.partitions:
        edges = _pair_edges_for_partition(part, topology)
        if not edges:
            continue
        for (u, v) in edges:
            try:
                qc.rxx(2.0 * beta, u, v)
            except AttributeError:
                from qiskit.circuit.library import RXXGate
                qc.append(RXXGate(2.0 * beta), [u, v])
            try:
                qc.ryy(2.0 * beta, u, v)
            except AttributeError:
                from qiskit.circuit.library import RYYGate
                qc.append(RYYGate(2.0 * beta), [u, v])


# =============================================================================
# Main circuit builders
# =============================================================================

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
) -> Tuple[QuantumCircuit, Sequence[Any], Sequence[Any]]:
    """Build a parametrized C-QAOA circuit with p layers.

    Args:
        ising:          Ising cost Hamiltonian (from cqaoa_circuit.IsingModel).
        p:              Number of QAOA layers (circuit depth).
        mixer:          'x'         -- standard X mixer (uniform initial state)
                        'xy_onehot' -- constraint-preserving XY mixer
                        'xy_step'   -- alias for 'xy_onehot'
        constraints:    Required for XY mixer. Use onehot_constraints_for_steps().
        initial_state:  'uniform'      -- H^n |0> = |+>^n  (for X mixer)
                        'onehot_basis' -- feasible basis state  (for XY mixer)
        onehot_choice:  Controls which qubit per partition is set to |1>
                        in the 'onehot_basis' initial state.
        measure:        Add measure_all() at the end (needed for Sampler).
                        Set False for Estimator-based energy evaluation.
        insert_barriers: Add barriers between layers (helps circuit visualization).
        xy_topology:    Edge pattern within each partition for the XY mixer.

    Returns:
        (qc, gammas, betas)  -- parametrized circuit and parameter sequences.
    """
    if p <= 0:
        raise ValueError(f"p must be >= 1, got p={p}")
    n = int(ising.n)
    if n <= 0:
        raise ValueError(f"ising.n must be positive, got n={n}")

    qc = QuantumCircuit(n)

    mixer = mixer.lower().strip()
    if mixer == "xy_step":
        mixer = "xy_onehot"  # alias
    initial_state = initial_state.lower().strip()

    # --- Initial state ---
    if mixer == "x":
        if initial_state != "uniform":
            raise ValueError("For mixer='x', initial_state must be 'uniform'")
        qc.h(range(n))

    elif mixer == "xy_onehot":
        if constraints is None:
            raise ValueError("mixer='xy_onehot' requires constraints=OneHotConstraints")
        _validate_one_hot_constraints(n, constraints)
        if initial_state != "onehot_basis":
            raise ValueError(
                "For mixer='xy_onehot', initial_state must be 'onehot_basis' "
                "(must start inside the feasible subspace)."
            )
        _prepare_one_hot_basis_state(qc, constraints, choice=onehot_choice)
    else:
        raise ValueError("mixer must be one of {'x', 'xy_onehot', 'xy_step'}")

    # --- Variational parameters ---
    if p == 1:
        gammas: Sequence[Any] = (Parameter("gamma"),)
        betas: Sequence[Any] = (Parameter("beta"),)
    else:
        gammas = tuple(ParameterVector("gamma", p))
        betas = tuple(ParameterVector("beta", p))

    # --- Alternating cost + mixer layers ---
    for layer in range(p):
        add_cost_layer(qc, ising, gammas[layer])
        if insert_barriers:
            qc.barrier()

        if mixer == "x":
            add_x_mixer_layer(qc, betas[layer])
        else:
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
) -> Tuple[QuantumCircuit, Any, Any]:
    """Convenience builder for the p=1 C-QAOA circuit.

    Returns (qc, gamma, beta) -- the single-layer circuit and its two parameters.
    This is the circuit used in all benchmark experiments.
    """
    if mixer.lower().strip() == "x":
        qc, gammas, betas = build_qaoa_circuit(
            ising, p=1, mixer="x", initial_state="uniform",
            measure=measure, xy_topology=xy_topology,
        )
    else:
        qc, gammas, betas = build_qaoa_circuit(
            ising, p=1, mixer=mixer, constraints=constraints,
            initial_state="onehot_basis", measure=measure, xy_topology=xy_topology,
        )
    return qc, gammas[0], betas[0]


# =============================================================================
# Utility: convert IsingModel to SparsePauliOp (for Estimator-based evaluation)
# =============================================================================

def ising_to_sparse_pauli_op(ising: IsingModel):
    """Convert IsingModel to a Qiskit SparsePauliOp and return (op, offset).

    Used by the IBM Estimator path in run_cqaoa.py to evaluate <H_C> without
    measuring.  The offset must be added back to the expectation value.

    Qiskit convention: in a Pauli string, the *rightmost* character acts on qubit 0.
    """
    try:
        from qiskit.quantum_info import SparsePauliOp
    except Exception as exc:
        raise ImportError("Install a full Qiskit distribution to use SparsePauliOp.") from exc

    n = int(ising.n)
    terms: List[Tuple[str, float]] = []

    for i in sorted(ising.h.keys()):
        s = ["I"] * n
        s[n - 1 - i] = "Z"
        terms.append(("".join(s), float(ising.h[i])))

    for (i, j) in sorted(ising.J.keys()):
        s = ["I"] * n
        s[n - 1 - i] = "Z"
        s[n - 1 - j] = "Z"
        terms.append(("".join(s), float(ising.J[(i, j)])))

    return SparsePauliOp.from_list(terms), float(ising.offset)
