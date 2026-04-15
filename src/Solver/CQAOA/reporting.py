"""reporting.py — Result serialisation and circuit metrics.

Handles saving optimization results (grid traces, best parameters, final
solution) to CSV and JSON files, and computing circuit complexity metrics.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .cqaoa_circuit import IsingModel


# =============================================================================
# Circuit metrics  (used to assess hardware feasibility before running)
# =============================================================================

_TWO_Q_GATES = {"cx", "ecr", "cz", "rzz", "iswap", "swap"}


def _extract_layout_mapping(qc) -> Optional[List[List[Any]]]:
    """Extract logical->physical qubit mapping from a transpiled circuit."""
    layout = getattr(qc, "layout", None)
    if layout is None:
        return None
    try:
        v2p = layout.get_virtual_bits()
        pairs = [(getattr(bit, "index", str(bit)), int(phys)) for bit, phys in v2p.items()]
        pairs.sort(key=lambda x: x[0] if isinstance(x[0], int) else 10 ** 9)
        return [[p[0], p[1]] for p in pairs]
    except Exception:
        return [["layout_str", str(layout)]]


def circuit_metrics(qc) -> Dict[str, Any]:
    """Compute circuit complexity metrics relevant for hardware feasibility.

    Returns depth, size, gate counts, estimated 2-qubit gate count, SWAP count,
    and the logical->physical qubit layout (for transpiled circuits).
    """
    ops = {str(k): int(v) for k, v in qc.count_ops().items()}
    twoq = sum(ops.get(g, 0) for g in _TWO_Q_GATES)
    return {
        "num_qubits": int(qc.num_qubits),
        "depth": int(qc.depth()),
        "size": int(qc.size()),
        "op_counts": ops,
        "two_qubit_gate_count": int(twoq),
        "swap_count": int(ops.get("swap", 0)),
        "layout": _extract_layout_mapping(qc),
    }


# =============================================================================
# Ising energy statistics  (used to evaluate expected energy from counts)
# =============================================================================

def _bitstring_to_z(bitstring: str, n: int) -> List[int]:
    """Convert a Qiskit bitstring to z-values {+1,-1} (qubit 0 = rightmost)."""
    s = bitstring.replace(" ", "")[::-1]
    if len(s) != n:
        raise ValueError(f"Bitstring length {len(s)} != n={n}")
    return [1 if b == "0" else -1 for b in s]


def ising_energy(ising: IsingModel, bitstring: str) -> float:
    """Compute the Ising energy of a measured bitstring."""
    z = _bitstring_to_z(bitstring, ising.n)
    e = ising.offset
    for i, h_i in ising.h.items():
        e += h_i * z[i]
    for (i, j), J_ij in ising.J.items():
        e += J_ij * z[i] * z[j]
    return float(e)


def shot_distribution_from_counts(
    ising: IsingModel,
    counts: Dict[str, int],
    *,
    top_n: int = 100,
) -> Dict[str, Any]:
    """Analyse the full probability distribution of measured bitstrings.

    Answers the question: did the QPU/simulator reliably produce the
    optimal bitstring, or was it a rare lucky shot?

    Each entry in ``distribution`` is sorted by shot count (descending),
    so rank 1 = most frequently measured.  ``freq_rank`` tells you where
    the lowest-energy bitstring sits in that ordering: rank 1 means it
    was the dominant outcome; a high rank means it appeared rarely.

    Args:
        ising:   IsingModel used during the QAOA run (for energy evaluation).
        counts:  Qiskit measurement counts {bitstring: count}.
        top_n:   Maximum number of entries to include in ``distribution``
                 (sorted by count descending).  Set to 0 for all.

    Returns a dict with:
        total_shots              -- total number of shots
        n_unique_bitstrings      -- number of distinct bitstrings observed
        optimal_bitstring        -- bitstring with the lowest Ising energy
        optimal_energy           -- its Ising energy
        optimal_probability      -- fraction of shots that produced it
        optimal_freq_rank        -- rank by frequency (1 = most common)
        distribution             -- list of up to top_n entries, each:
                                    {bitstring, count, probability, energy,
                                     freq_rank, energy_rank}
    """
    total = int(sum(counts.values()))
    if total <= 0:
        raise ValueError("Empty counts.")

    energies = {b: ising_energy(ising, b) for b in counts}

    # Sort by count descending to assign frequency ranks
    sorted_by_freq = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    # Sort by energy ascending to assign energy ranks
    sorted_by_energy = sorted(energies.items(), key=lambda kv: kv[1])

    energy_rank_map = {b: r + 1 for r, (b, _) in enumerate(sorted_by_energy)}
    optimal_b = sorted_by_energy[0][0]
    optimal_e = sorted_by_energy[0][1]
    optimal_count = counts[optimal_b]

    # Find frequency rank of the optimal bitstring
    optimal_freq_rank = next(
        r + 1 for r, (b, _) in enumerate(sorted_by_freq) if b == optimal_b
    )

    entries = sorted_by_freq if top_n == 0 else sorted_by_freq[:top_n]
    distribution = [
        {
            "bitstring":   b,
            "count":       int(c),
            "probability": float(c) / total,
            "energy":      float(energies[b]),
            "freq_rank":   r + 1,
            "energy_rank": energy_rank_map[b],
        }
        for r, (b, c) in enumerate(entries)
    ]

    return {
        "total_shots":          total,
        "n_unique_bitstrings":  len(counts),
        "optimal_bitstring":    optimal_b,
        "optimal_energy":       float(optimal_e),
        "optimal_probability":  float(optimal_count) / total,
        "optimal_freq_rank":    optimal_freq_rank,
        "distribution":         distribution,
    }


def energy_stats_from_counts(
    ising: IsingModel,
    counts: Dict[str, int],
) -> Dict[str, Any]:
    """Compute expected energy, std deviation, and best observed bitstring from counts.

    Used during the optimization loop to evaluate <H_C>(gamma, beta).
    """
    shots = int(sum(counts.values()))
    if shots <= 0:
        raise ValueError("Empty counts.")

    energies = {b: ising_energy(ising, b) for b in counts}

    exp_e, exp_e2 = 0.0, 0.0
    for b, c in counts.items():
        p = c / shots
        e = energies[b]
        exp_e  += p * e
        exp_e2 += p * (e * e)

    std = max(0.0, exp_e2 - exp_e * exp_e) ** 0.5
    best_b = min(energies, key=lambda b: energies[b])

    return {
        "shots": shots,
        "expected_energy": float(exp_e),
        "energy_std": float(std),
        "best_bitstring": str(best_b),
        "best_energy": float(energies[best_b]),
    }


# =============================================================================
# Serialization helpers
# =============================================================================

def ising_to_jsonable(ising: IsingModel) -> Dict[str, Any]:
    """Convert IsingModel to a JSON-serializable dict."""
    return {
        "n": int(ising.n),
        "h": [[int(i), float(v)] for i, v in sorted(ising.h.items())],
        "J": [[int(i), int(j), float(v)] for (i, j), v in sorted(ising.J.items())],
        "offset": float(ising.offset),
    }


# =============================================================================
# Result saving
# =============================================================================

def save_grid_results(
    outdir: Path,
    *,
    meta: Dict[str, Any],
    ising: IsingModel,
    rows: List[Dict[str, Any]],
    best: Dict[str, Any],
    qc,
    shot_distribution: Optional[Dict[str, Any]] = None,
) -> Dict[str, Path]:
    """Save optimization results to CSV and JSON.

    Files written:
        grid_p1_<timestamp>.csv   -- flat table of all evaluated (gamma, beta) points
        grid_p1_<timestamp>.json  -- full payload: meta, ising, circuit metrics, best,
                                     shot_distribution, rows
    """
    outdir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"grid_p1_{ts}"

    csv_path = outdir / f"{stem}.csv"
    json_path = outdir / f"{stem}.json"

    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    payload = {
        "meta": meta,
        "ising": ising_to_jsonable(ising),
        "circuit_metrics": circuit_metrics(qc),
        "best": best,
        "shot_distribution": shot_distribution,
        "rows": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return {"csv": csv_path, "json": json_path}
