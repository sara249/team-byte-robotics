# QAOA/reporting.py
from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Any

from QAOA.qaoa_circuit import IsingModel


# -----------------------
# Energy / statistics
# -----------------------

def _bitstring_to_z(bitstring: str, n: int, reverse_bits: bool = True) -> List[int]:
    """
    Convert measured bitstring to z-values in {+1,-1}.

    Qiskit count keys are typically ordered with qubit 0 as the rightmost bit.
    reverse_bits=True interprets rightmost char as qubit 0 (common with measure_all()).
    """
    s = bitstring.replace(" ", "")
    if len(s) != n:
        raise ValueError(f"Bitstring length {len(s)} does not match n={n}: '{bitstring}'")
    if reverse_bits:
        s = s[::-1]
    return [1 if b == "0" else -1 for b in s]


def ising_energy(ising: IsingModel, bitstring: str, reverse_bits: bool = True) -> float:
    z = _bitstring_to_z(bitstring, ising.n, reverse_bits=reverse_bits)
    e = ising.offset
    for i, h_i in ising.h.items():
        e += h_i * z[i]
    for (i, j), J_ij in ising.J.items():
        e += J_ij * z[i] * z[j]
    return float(e)


def energy_stats_from_counts(
    ising: IsingModel,
    counts: Dict[str, int],
    reverse_bits: bool = True,
) -> Dict[str, Any]:
    """
    Compute:
      - expected_energy: sample expectation of Ising energy
      - energy_std: sample std-dev (from counts distribution)
      - best_bitstring / best_energy: best observed sample
    """
    shots = int(sum(counts.values()))
    if shots <= 0:
        raise ValueError("No shots / empty counts.")

    energies = {b: ising_energy(ising, b, reverse_bits=reverse_bits) for b in counts}

    # Expectation and second moment from empirical distribution
    exp_e = 0.0
    exp_e2 = 0.0
    for b, c in counts.items():
        p = c / shots
        e = energies[b]
        exp_e += p * e
        exp_e2 += p * (e * e)

    var = max(0.0, exp_e2 - exp_e * exp_e)
    std = var ** 0.5

    best_b = min(energies, key=lambda b: energies[b])
    return {
        "shots": shots,
        "expected_energy": float(exp_e),
        "energy_std": float(std),
        "best_bitstring": str(best_b),
        "best_energy": float(energies[best_b]),
    }


# -----------------------
# Circuit metrics (lightweight, backend-agnostic)
# -----------------------

_TWO_Q_GATES = {"cx", "ecr", "cz", "rzz", "iswap", "swap"}

def circuit_metrics(qc) -> Dict[str, Any]:
    """
    Lightweight metrics that help you reason about hardware feasibility.
    For IBM you will later add *transpiled* metrics too.
    """
    ops = qc.count_ops()
    twoq = sum(int(ops.get(g, 0)) for g in _TWO_Q_GATES)
    return {
        "num_qubits": qc.num_qubits,
        "depth": qc.depth(),
        "size": qc.size(),
        "op_counts": {str(k): int(v) for k, v in ops.items()},
        "two_qubit_gate_count_est": int(twoq),
    }


# -----------------------
# JSON-safe serialization helpers
# -----------------------

def ising_to_jsonable(ising: IsingModel) -> Dict[str, Any]:
    """
    Convert IsingModel to JSON-safe dict (tuple keys are not allowed in JSON).
    """
    return {
        "n": int(ising.n),
        "h": [[int(i), float(v)] for i, v in sorted(ising.h.items())],
        "J": [[int(i), int(j), float(v)] for (i, j), v in sorted(ising.J.items())],
        "offset": float(ising.offset),
    }


# -----------------------
# Result writing
# -----------------------

def save_grid_results(
    outdir: Path,
    *,
    meta: Dict[str, Any],
    ising: IsingModel,
    rows: List[Dict[str, Any]],
    best: Dict[str, Any],
    qc,
) -> Dict[str, Path]:
    """
    Writes:
      - CSV: flat table of rows
      - JSON: meta + model + circuit_metrics + best + rows
    Returns paths.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"grid_p1_{ts}"

    csv_path = outdir / f"{stem}.csv"
    json_path = outdir / f"{stem}.json"

    # CSV
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # JSON
    payload = {
        "meta": meta,
        "ising": ising_to_jsonable(ising),
        "circuit_metrics": circuit_metrics(qc),
        "best": best,
        "rows": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return {"csv": csv_path, "json": json_path}


def save_trace_results(outdir: Path, *, meta, ising, trace_rows, best, qc) -> Dict[str, Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"spsa_p1_{ts}"

    csv_path = outdir / f"{stem}.csv"
    json_path = outdir / f"{stem}.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(trace_rows[0].keys()))
        writer.writeheader()
        writer.writerows(trace_rows)

    payload = {
        "meta": meta,
        "ising": ising_to_jsonable(ising),
        "circuit_metrics": circuit_metrics(qc),
        "best": best,
        "trace": trace_rows,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"csv": csv_path, "json": json_path}
