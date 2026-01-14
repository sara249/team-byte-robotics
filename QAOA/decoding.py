# QAOA/decoding.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


def normalize_count_key(bitstring: str) -> str:
    """Normalize Qiskit count keys.

    Qiskit count keys may contain spaces if multiple classical registers exist.
    For measure_all() they are typically a plain string like '0101'.

    Returns:
        A compact bitstring containing only '0'/'1'.
    """
    return "".join(ch for ch in bitstring.strip() if ch in {"0", "1"})


def bitstring_to_xvec(bitstring: str, n: int, *, bit_order: str = "qiskit") -> List[int]:
    """Convert a measured bitstring to a 0/1 vector x[0..n-1].

    Args:
        bitstring: counts key from Qiskit.
        n: number of qubits / variables expected.
        bit_order:
            - 'qiskit' (default): Qiskit count keys are big-endian with c[n-1]..c0.
              If measure_all maps qubit i -> classical bit i, then qubit0 corresponds to
              the RIGHTMOST character. We therefore reverse the string.
            - 'direct': interpret left-to-right as x[0]..x[n-1] (rarely correct with Qiskit).

    Returns:
        x: list of ints of length n.
    """
    s = normalize_count_key(bitstring)
    if len(s) != n:
        raise ValueError(f"Bitstring length mismatch: got {len(s)} bits, expected n={n}. key={bitstring!r}")

    if bit_order == "qiskit":
        s = s[::-1]
    elif bit_order == "direct":
        pass
    else:
        raise ValueError(f"Unknown bit_order={bit_order!r}. Use 'qiskit' or 'direct'.")

    return [1 if ch == "1" else 0 for ch in s]


@dataclass(frozen=True)
class StepNodeDecoded:
    """Decoded representation for Step×Node encodings (idx(step,node)=step*N+node)."""
    chosen_node_per_step: List[int]
    onehot_matrix: List[List[int]]  # shape [K][N]


def decode_step_node(bitstring: str, *, n_nodes: int, n_steps: int, bit_order: str = "qiskit") -> StepNodeDecoded:
    """Decode Step×Node encoding into (chosen node per step) and one-hot matrix.

    If a step violates one-hot, chosen_node_per_step[t] will be set to -1.
    """
    n = int(n_nodes) * int(n_steps)
    x = bitstring_to_xvec(bitstring, n, bit_order=bit_order)

    matrix: List[List[int]] = []
    chosen: List[int] = []
    for t in range(int(n_steps)):
        row = x[t * int(n_nodes):(t + 1) * int(n_nodes)]
        matrix.append(row)
        ones = [i for i, v in enumerate(row) if v == 1]
        chosen.append(ones[0] if len(ones) == 1 else -1)

    return StepNodeDecoded(chosen_node_per_step=chosen, onehot_matrix=matrix)
