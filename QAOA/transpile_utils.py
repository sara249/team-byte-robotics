# QAOA/transpile_utils.py
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

_TWO_Q_GATES = {"cx", "ecr", "cz", "rzz", "iswap", "swap"}


def _json_safe_op_counts(qc) -> Dict[str, int]:
    ops = qc.count_ops()
    return {str(k): int(v) for k, v in ops.items()}


def extract_layout_mapping(qc) -> Optional[List[List[Any]]]:
    """
    Try to extract a JSON-safe mapping from logical qubits -> physical qubits.

    Returns:
      - list of [logical_index, physical_index] pairs (preferred), or
      - None if layout not available.
    """
    layout = getattr(qc, "layout", None)
    if layout is None:
        return None

    try:
        # Qiskit Layout typically supports get_virtual_bits(): {Bit: physical_index}
        v2p = layout.get_virtual_bits()
        pairs: List[Tuple[Any, int]] = []
        for bit, phys in v2p.items():
            logical = getattr(bit, "index", str(bit))
            pairs.append((logical, int(phys)))

        # sort by logical index if it is an int
        pairs.sort(key=lambda x: x[0] if isinstance(x[0], int) else 10**9)
        return [[p[0], p[1]] for p in pairs]
    except Exception:
        # fallback: at least record something printable
        return [["layout_str", str(layout)]]


def circuit_metrics(qc) -> Dict[str, Any]:
    """
    Backend-agnostic metrics of a (possibly transpiled) circuit.
    """
    op_counts = _json_safe_op_counts(qc)
    twoq = sum(op_counts.get(g, 0) for g in _TWO_Q_GATES)
    swaps = op_counts.get("swap", 0)

    return {
        "num_qubits": int(qc.num_qubits),
        "depth": int(qc.depth()),
        "size": int(qc.size()),
        "op_counts": op_counts,
        "two_qubit_gate_count": int(twoq),
        "swap_count": int(swaps),
        "layout": extract_layout_mapping(qc),
    }
