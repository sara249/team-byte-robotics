"""solution.py — Bitstring decoding, feasibility checking, and postprocessing.

This module converts raw quantum measurement output (bitstrings and counts)
into GTSP tours, checks whether they satisfy the GTSP constraints, and selects
the best feasible solution.

Pipeline (called after sampling the C-QAOA circuit):

    counts (dict[bitstring -> int])
        |
        v
    [1] decode_step_node()
            Each bitstring is decoded into a list of K chosen nodes,
            one per step, using the Step x Node encoding.
        |
        v
    [2] feasibility_report_step_cluster()
            Two constraints are checked:
            (a) One-hot per step: exactly one node selected per step.
            (b) Cluster-once:     each GTSP cluster visited exactly once.
            Constraint (a) is partially enforced by the XY mixer at the
            circuit level; (b) is always a post-measurement check.
        |
        v
    [3] best_feasible_by_energy()
            Among all feasible bitstrings, the one with the lowest
            Ising energy is selected.  This is the C-QAOA solution.
        |
        v
    [4] postprocess_counts_step_cluster()  (top-level entry point)
            Combines steps 1-3 and returns a PostprocessResult with
            the tour, its cost, and the feasibility rate.

Note on Qiskit bit ordering
---------------------------
Qiskit count keys are big-endian strings where the *rightmost* character
is qubit 0.  All decoding functions reverse the string by default
(bit_order='qiskit') so that x[0] corresponds to qubit 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# =============================================================================
# Section 1 -- Bitstring utilities
# =============================================================================

def normalize_count_key(bitstring: str) -> str:
    """Strip spaces from Qiskit count keys (multi-register circuits add spaces)."""
    return "".join(ch for ch in bitstring.strip() if ch in {"0", "1"})


def bitstring_to_xvec(bitstring: str, n: int, *, bit_order: str = "qiskit") -> List[int]:
    """Convert a Qiskit count key to a 0/1 vector x[0..n-1].

    Args:
        bitstring:  Key from Qiskit counts dict (e.g. '0101').
        n:          Expected number of qubits.
        bit_order:  'qiskit' (default) -- rightmost char is qubit 0 (reverse string).
                    'direct'           -- leftmost char is qubit 0 (no reversal).

    Returns:
        List of ints of length n where x[i] = 1 if qubit i is in state |1>.
    """
    s = normalize_count_key(bitstring)
    if len(s) != n:
        raise ValueError(f"Bitstring length {len(s)} != expected n={n}. key={bitstring!r}")

    if bit_order == "qiskit":
        s = s[::-1]   # Qiskit: qubit 0 is rightmost character
    elif bit_order != "direct":
        raise ValueError(f"Unknown bit_order={bit_order!r}. Use 'qiskit' or 'direct'.")

    return [1 if ch == "1" else 0 for ch in s]


# =============================================================================
# Section 2 -- Step x Node decoding
# =============================================================================

@dataclass(frozen=True)
class StepNodeDecoded:
    """Result of decoding a Step x Node bitstring.

    chosen_node_per_step[t] = the node selected at step t, or -1 if the
    step violated the one-hot constraint (0 or >1 nodes selected).
    """
    chosen_node_per_step: List[int]
    onehot_matrix: List[List[int]]    # shape [K][N]


def decode_step_node(
    bitstring: str,
    *,
    n_nodes: int,
    n_steps: int,
    bit_order: str = "qiskit",
) -> StepNodeDecoded:
    """Decode a Step x Node bitstring into chosen nodes per step.

    Variable layout:  idx(t, i) = t * N + i
    For each step t, reads bits [t*N .. (t+1)*N) and looks for exactly one '1'.

    If a step has 0 or >1 ones, chosen_node_per_step[t] is set to -1
    (one-hot violation; the bitstring is infeasible for that step).
    """
    n = int(n_nodes) * int(n_steps)
    x = bitstring_to_xvec(bitstring, n, bit_order=bit_order)

    matrix: List[List[int]] = []
    chosen: List[int] = []
    for t in range(int(n_steps)):
        row = x[t * int(n_nodes): (t + 1) * int(n_nodes)]
        matrix.append(row)
        ones = [i for i, v in enumerate(row) if v == 1]
        chosen.append(ones[0] if len(ones) == 1 else -1)

    return StepNodeDecoded(chosen_node_per_step=chosen, onehot_matrix=matrix)


# =============================================================================
# Section 3 -- Feasibility checks
# =============================================================================

@dataclass(frozen=True)
class FeasibilityReport:
    """Result of checking both GTSP constraints on a single bitstring."""
    is_step_onehot: bool           # all steps have exactly one selected node
    is_cluster_once: Optional[bool]  # each GTSP cluster visited exactly once
    step_violations: List[int]     # indices of steps that fail one-hot
    cluster_violations: List[int]  # indices of clusters that fail exactly-once


def check_step_onehot(
    bitstring: str, *, n_nodes: int, n_steps: int, bit_order: str = "qiskit"
) -> Tuple[bool, List[int]]:
    """Check constraint (a): sum_i x[t,i] == 1 for all steps t."""
    dec = decode_step_node(bitstring, n_nodes=n_nodes, n_steps=n_steps, bit_order=bit_order)
    bad = [t for t, node in enumerate(dec.chosen_node_per_step) if node < 0]
    return (len(bad) == 0), bad


def check_cluster_once(
    bitstring: str,
    *,
    n_nodes: int,
    n_steps: int,
    clusters: Sequence[Sequence[int]],
    bit_order: str = "qiskit",
) -> Tuple[bool, List[int]]:
    """Check constraint (b): each GTSP cluster is visited exactly once.

    A cluster is 'visited' if exactly one of its nodes appears in chosen_node_per_step.
    If step-onehot is already violated, the cluster check is ill-defined and all
    clusters are reported as violated.
    """
    dec = decode_step_node(bitstring, n_nodes=n_nodes, n_steps=n_steps, bit_order=bit_order)
    if any(node < 0 for node in dec.chosen_node_per_step):
        return False, list(range(len(clusters)))

    cluster_sets = [set(map(int, c)) for c in clusters]
    violations = [
        ci for ci, cset in enumerate(cluster_sets)
        if sum(1 for node in dec.chosen_node_per_step if node in cset) != 1
    ]
    return (len(violations) == 0), violations


def feasibility_report_step_cluster(
    bitstring: str,
    *,
    n_nodes: int,
    n_steps: int,
    clusters: Optional[Sequence[Sequence[int]]] = None,
    bit_order: str = "qiskit",
) -> FeasibilityReport:
    """Combined feasibility check for one bitstring."""
    step_ok, step_bad = check_step_onehot(
        bitstring, n_nodes=n_nodes, n_steps=n_steps, bit_order=bit_order
    )

    if clusters is None:
        return FeasibilityReport(
            is_step_onehot=step_ok, is_cluster_once=None,
            step_violations=step_bad, cluster_violations=[],
        )

    cluster_ok, cluster_bad = check_cluster_once(
        bitstring, n_nodes=n_nodes, n_steps=n_steps,
        clusters=clusters, bit_order=bit_order,
    )
    return FeasibilityReport(
        is_step_onehot=step_ok, is_cluster_once=cluster_ok,
        step_violations=step_bad, cluster_violations=cluster_bad,
    )


def feasible_rate_from_counts(
    counts: Dict[str, int],
    *,
    n_nodes: int,
    n_steps: int,
    clusters: Optional[Sequence[Sequence[int]]] = None,
    bit_order: str = "qiskit",
) -> float:
    """Fraction of shots that produced a fully feasible bitstring."""
    total = sum(int(v) for v in counts.values())
    if total <= 0:
        return 0.0

    good = 0
    for key, c in counts.items():
        rep = feasibility_report_step_cluster(
            key, n_nodes=n_nodes, n_steps=n_steps,
            clusters=clusters, bit_order=bit_order,
        )
        if rep.is_step_onehot and rep.is_cluster_once in (None, True):
            good += int(c)
    return float(good) / float(total)


# =============================================================================
# Section 4 -- Tour scoring
# =============================================================================

def tour_cost_from_chosen_nodes(
    chosen: Sequence[int], D: Sequence[Sequence[float]]
) -> float:
    """Compute the cyclic tour cost for a list of K chosen nodes.

    Cost = sum_{t=0}^{K-1}  D[chosen[t]][chosen[(t+1) % K]]

    Returns inf if any chosen node is -1 (infeasible step).
    """
    if not chosen:
        raise ValueError("chosen nodes list is empty")
    K = len(chosen)
    cost = 0.0
    for t in range(K):
        i, j = int(chosen[t]), int(chosen[(t + 1) % K])
        if i < 0 or j < 0:
            return float("inf")
        cost += float(D[i][j])
    return float(cost)


# =============================================================================
# Section 5 -- Postprocessing pipeline  (main entry point)
# =============================================================================

def ising_energy_from_bitstring(
    ising: Any,
    bitstring: str,
    *,
    bit_order: str = "qiskit",
) -> float:
    """Compute the Ising energy E(z) for a measured bitstring.

    Convention:  z_i = 1 - 2*x_i  (bit 0 -> z=+1, bit 1 -> z=-1)
    Energy:      E = offset + sum_i h_i z_i + sum_{i<j} J_ij z_i z_j
    """
    x = bitstring_to_xvec(bitstring, int(ising.n), bit_order=bit_order)
    z = [1 - 2 * xi for xi in x]
    e = float(getattr(ising, "offset", 0.0))
    for i, h in getattr(ising, "h", {}).items():
        e += float(h) * float(z[int(i)])
    for (i, j), Jij in getattr(ising, "J", {}).items():
        e += float(Jij) * float(z[int(i)]) * float(z[int(j)])
    return float(e)


@dataclass(frozen=True)
class PostprocessResult:
    """Output of the full C-QAOA postprocessing pipeline."""
    feasible_rate: Optional[float]                  # fraction of shots that were feasible
    best_feasible_bitstring: Optional[str]          # raw bitstring with lowest Ising energy
    best_feasible_energy: Optional[float]           # its Ising energy
    best_feasible_chosen_nodes: Optional[List[int]] # decoded tour (node index per step)
    best_feasible_tour_cost: Optional[float]        # GTSP tour cost of the best feasible bitstring
    p_optimal: Optional[float]                      # fraction of shots that hit the best feasible bitstring
    cost_expected_feasible: Optional[float]         # probability-weighted avg tour cost over all feasible bitstrings
    feasible_distribution: Optional[List[Dict]]     # [{probability, tour_cost}] for every feasible bitstring, desc by prob


def best_feasible_by_energy(
    counts: Dict[str, int],
    *,
    ising: Any,
    n_nodes: int,
    n_steps: int,
    clusters: Optional[Sequence[Sequence[int]]] = None,
    bit_order: str = "qiskit",
) -> Tuple[Optional[str], Optional[float], Optional[List[int]]]:
    """Select the feasible bitstring with the lowest Ising energy.

    Among all feasible bitstrings in counts, the one with minimum Ising
    energy is selected.  This is the C-QAOA answer -- the best candidate
    solution the quantum circuit found.

    Returns (best_bitstring, best_energy, chosen_nodes), or (None, None, None)
    if no feasible bitstring was observed.
    """
    best_key: Optional[str] = None
    best_e: Optional[float] = None
    best_nodes: Optional[List[int]] = None

    for key in counts.keys():
        rep = feasibility_report_step_cluster(
            key, n_nodes=n_nodes, n_steps=n_steps,
            clusters=clusters, bit_order=bit_order,
        )
        if not (rep.is_step_onehot and rep.is_cluster_once in (None, True)):
            continue
        e = ising_energy_from_bitstring(ising, key, bit_order=bit_order)
        if best_e is None or e < best_e:
            best_e = float(e)
            best_key = key
            best_nodes = decode_step_node(
                key, n_nodes=n_nodes, n_steps=n_steps, bit_order=bit_order
            ).chosen_node_per_step

    return best_key, best_e, best_nodes


def postprocess_counts_step_cluster(
    counts: Dict[str, int],
    *,
    ising: Any,
    n_nodes: int,
    n_steps: int,
    clusters: Optional[Sequence[Sequence[int]]] = None,
    bit_order: str = "qiskit",
    source_file: Optional[str] = None,
) -> PostprocessResult:
    """Run the full C-QAOA postprocessing pipeline on measurement counts.

    Steps:
        1. Compute the feasibility rate across all shots.
        2. Find the feasible bitstring with minimum Ising energy.
        3. Optionally compute the GTSP tour cost from the instance file.

    Args:
        counts:       Qiskit measurement counts {bitstring: count}.
        ising:        IsingModel used during the QAOA run.
        n_nodes:      N (graph nodes, from problem_meta).
        n_steps:      K (clusters / steps, from problem_meta).
        clusters:     List of cluster node lists for cluster-once check.
        bit_order:    Qiskit bit ordering convention (default 'qiskit').
        source_file:  Path to the .tmp instance file for tour cost calculation.

    Returns:
        PostprocessResult with all solution information.
    """
    if n_nodes <= 0 or n_steps <= 0:
        return PostprocessResult(None, None, None, None, None, None, None, None)

    fr = feasible_rate_from_counts(
        counts, n_nodes=n_nodes, n_steps=n_steps,
        clusters=clusters, bit_order=bit_order,
    )
    best_key, best_e, best_nodes = best_feasible_by_energy(
        counts, ising=ising, n_nodes=n_nodes, n_steps=n_steps,
        clusters=clusters, bit_order=bit_order,
    )

    tour_cost: Optional[float] = None
    p_optimal: Optional[float] = None
    cost_expected_feasible: Optional[float] = None
    feasible_distribution: Optional[List[Dict]] = None

    if source_file and best_nodes is not None:
        from InputParsing.InstanceParser import readInstance
        from Util.Dataclasses import calculateSolutionCost

        inst = readInstance(Path(source_file))
        total_shots = sum(int(v) for v in counts.values())

        # Iterate once over all counts, collecting tour cost for every feasible bitstring
        feasible_entries: List[Dict] = []
        for key, c in counts.items():
            rep = feasibility_report_step_cluster(
                key, n_nodes=n_nodes, n_steps=n_steps,
                clusters=clusters, bit_order=bit_order,
            )
            if not (rep.is_step_onehot and rep.is_cluster_once in (None, True)):
                continue
            dec = decode_step_node(key, n_nodes=n_nodes, n_steps=n_steps, bit_order=bit_order)
            tc = float(calculateSolutionCost(dec.chosen_node_per_step, inst))
            feasible_entries.append({
                "probability": float(c) / total_shots,
                "tour_cost":   tc,
                "bitstring":   key,
            })

        if feasible_entries:
            # Tour cost of the best feasible bitstring (by Ising energy)
            best_entry = next((e for e in feasible_entries if e["bitstring"] == best_key), None)
            if best_entry is not None:
                tour_cost = best_entry["tour_cost"]

            # P(optimal): fraction of shots that landed on the best feasible bitstring
            p_optimal = float(counts.get(best_key, 0)) / total_shots

            # E[tour_cost | feasible]: probability-weighted average, conditioned on feasibility
            total_feasible_prob = sum(e["probability"] for e in feasible_entries)
            if total_feasible_prob > 0:
                cost_expected_feasible = (
                    sum(e["probability"] * e["tour_cost"] for e in feasible_entries)
                    / total_feasible_prob
                )

            # Full distribution sorted by probability descending (bitstring key stripped for storage)
            feasible_distribution = sorted(
                [{"probability": e["probability"], "tour_cost": e["tour_cost"]}
                 for e in feasible_entries],
                key=lambda x: x["probability"],
                reverse=True,
            )

    return PostprocessResult(
        feasible_rate=float(fr),
        best_feasible_bitstring=best_key,
        best_feasible_energy=best_e,
        best_feasible_chosen_nodes=best_nodes,
        best_feasible_tour_cost=tour_cost,
        p_optimal=p_optimal,
        cost_expected_feasible=cost_expected_feasible,
        feasible_distribution=feasible_distribution,
    )
