# QAOA/feasibility.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from QAOA.decoding import bitstring_to_xvec, decode_step_node, normalize_count_key


@dataclass(frozen=True)
class FeasibilityReport:
    is_step_onehot: bool
    is_cluster_once: Optional[bool]
    # Optional diagnostic details:
    step_violations: List[int]          # steps that violate one-hot
    cluster_violations: List[int]       # indices of clusters violating exactly-once (if clusters provided)


def check_step_onehot(bitstring: str, *, n_nodes: int, n_steps: int, bit_order: str = "qiskit") -> Tuple[bool, List[int]]:
    """Constraint: for each step t, sum_i x[t,i] == 1."""
    dec = decode_step_node(bitstring, n_nodes=n_nodes, n_steps=n_steps, bit_order=bit_order)
    bad_steps = [t for t, node in enumerate(dec.chosen_node_per_step) if node < 0]
    return (len(bad_steps) == 0), bad_steps


def check_cluster_once(
    bitstring: str,
    *,
    n_nodes: int,
    n_steps: int,
    clusters: Sequence[Sequence[int]],
    bit_order: str = "qiskit",
) -> Tuple[bool, List[int]]:
    """Constraint: each cluster is visited exactly once across all steps.

    Interprets "visited" as: a node belonging to that cluster is chosen in some step.

    Returns:
        (ok, violating_cluster_indices)
    """
    dec = decode_step_node(bitstring, n_nodes=n_nodes, n_steps=n_steps, bit_order=bit_order)
    # If step-onehot is violated, cluster-once is ill-defined; treat as violation.
    if any(node < 0 for node in dec.chosen_node_per_step):
        return False, list(range(len(clusters)))

    chosen_nodes = dec.chosen_node_per_step
    # count per cluster
    violations: List[int] = []
    cluster_sets = [set(map(int, c)) for c in clusters]
    for ci, cset in enumerate(cluster_sets):
        cnt = sum(1 for node in chosen_nodes if node in cset)
        if cnt != 1:
            violations.append(ci)
    return (len(violations) == 0), violations


def feasibility_report_step_cluster(
    bitstring: str,
    *,
    n_nodes: int,
    n_steps: int,
    clusters: Optional[Sequence[Sequence[int]]] = None,
    bit_order: str = "qiskit",
) -> FeasibilityReport:
    """Combined feasibility check for step-onehot and optional cluster-once."""
    step_ok, step_bad = check_step_onehot(bitstring, n_nodes=n_nodes, n_steps=n_steps, bit_order=bit_order)

    if clusters is None:
        return FeasibilityReport(
            is_step_onehot=step_ok,
            is_cluster_once=None,
            step_violations=step_bad,
            cluster_violations=[],
        )

    cluster_ok, cluster_bad = check_cluster_once(
        bitstring, n_nodes=n_nodes, n_steps=n_steps, clusters=clusters, bit_order=bit_order
    )
    return FeasibilityReport(
        is_step_onehot=step_ok,
        is_cluster_once=cluster_ok,
        step_violations=step_bad,
        cluster_violations=cluster_bad,
    )


def feasible_rate_from_counts(
    counts: Dict[str, int],
    *,
    n_nodes: int,
    n_steps: int,
    clusters: Optional[Sequence[Sequence[int]]] = None,
    bit_order: str = "qiskit",
) -> float:
    """Compute feasible rate from counts."""
    total = sum(int(v) for v in counts.values())
    if total <= 0:
        return 0.0

    good = 0
    for key, c in counts.items():
        rep = feasibility_report_step_cluster(
            key, n_nodes=n_nodes, n_steps=n_steps, clusters=clusters, bit_order=bit_order
        )
        ok = rep.is_step_onehot and (rep.is_cluster_once in (None, True))
        if ok:
            good += int(c)
    return float(good) / float(total)
