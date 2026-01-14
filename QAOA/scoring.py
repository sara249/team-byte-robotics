# QAOA/scoring.py
from __future__ import annotations

from typing import List, Sequence, Optional

from QAOA.decoding import decode_step_node


def tour_cost_from_chosen_nodes(chosen: Sequence[int], D: Sequence[Sequence[float]]) -> float:
    """Compute cyclic tour cost given chosen nodes per step (length K)."""
    if not chosen:
        raise ValueError("chosen nodes list is empty")
    K = len(chosen)
    cost = 0.0
    for t in range(K):
        i = int(chosen[t])
        j = int(chosen[(t + 1) % K])
        if i < 0 or j < 0:
            # infeasible (missing onehot)
            return float("inf")
        cost += float(D[i][j])
    return float(cost)


def decode_and_score_step_node(
    bitstring: str,
    *,
    n_nodes: int,
    n_steps: int,
    D: Sequence[Sequence[float]],
    bit_order: str = "qiskit",
) -> float:
    """Decode Step×Node bitstring and compute cyclic tour cost."""
    dec = decode_step_node(bitstring, n_nodes=n_nodes, n_steps=n_steps, bit_order=bit_order)
    return tour_cost_from_chosen_nodes(dec.chosen_node_per_step, D)
