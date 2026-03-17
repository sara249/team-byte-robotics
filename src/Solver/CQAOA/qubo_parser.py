"""qubo_parser.py — Convert QUBO artifacts to Ising JSON for C-QAOA.

This module bridges the QUBO team's output and the C-QAOA circuit:

    QUBO artifact (.npy / .npz / .json)
        -> load_qubo_artifact()
        -> qubo_terms_to_ising()
        -> IsingModel
        -> save as ising.json
        -> read by run_cqaoa.py

The IsingModel definition lives in cqaoa_circuit.py (single source of truth).

Supported QUBO input formats
-----------------------------
    .npy / .npz     Dense matrix Q  (N x N numpy array, key 'Q' for npz)
    .json           {"Q": [[...]]}                       dense matrix
                    {"n": N, "linear": [...], "quadratic": [...]}  explicit terms
                    {"terms": [[i, j, value], ...]}      sparse terms

Energy convention for dense Q:
    E(x) = sum_i Q[i,i] * x_i + sum_{i<j} (Q[i,j] + Q[j,i]) * x_i x_j
    (off-diagonal entries are symmetrized to be robust against half-filled matrices)

CLI usage
---------
    # Convert a single QUBO file:
    python -m Solver.CQAOA.qubo_parser --qubo-file Q.json --out ising.json

    # Convert all QUBOs in a directory:
    for f in Data/qubos_json/*.json; do
      python -m Solver.CQAOA.qubo_parser --qubo-file "$f" \\
        --out "Data/ising_scaled/$(basename $f .json).ising.json" --scale-max 1.0
    done
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

# IsingModel is defined in cqaoa_circuit -- import from there (single definition)
from .cqaoa_circuit import IsingModel, qubo_terms_to_ising


def _dense_qubo_to_terms(
    Q: np.ndarray,
) -> Tuple[int, List[Tuple[int, float]], List[Tuple[int, int, float]]]:
    """Extract linear and quadratic terms from a dense QUBO matrix."""
    Q = np.asarray(Q, dtype=float)
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError(f"Q must be square 2D array, got shape={Q.shape}")
    n = Q.shape[0]

    linear = [(i, float(Q[i, i])) for i in range(n) if Q[i, i] != 0.0]
    quadratic = [
        (i, j, float(Q[i, j] + Q[j, i]))
        for i in range(n) for j in range(i + 1, n)
        if Q[i, j] + Q[j, i] != 0.0
    ]
    return n, linear, quadratic


def load_qubo_artifact(
    path,
) -> Tuple[int, List[Tuple[int, float]], List[Tuple[int, int, float]]]:
    """Load a QUBO artifact and return (n, linear_terms, quadratic_terms)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    suffix = path.suffix.lower()

    if suffix == ".npy":
        return _dense_qubo_to_terms(np.load(path, allow_pickle=False))

    if suffix == ".npz":
        z = np.load(path, allow_pickle=False)
        if "Q" not in z:
            raise ValueError("NPZ file must contain array under key 'Q'")
        return _dense_qubo_to_terms(z["Q"])

    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))

        if isinstance(data, dict) and "Q" in data:
            return _dense_qubo_to_terms(np.asarray(data["Q"], dtype=float))

        if isinstance(data, dict) and "n" in data and ("linear" in data or "quadratic" in data):
            n = int(data["n"])
            linear = [(int(i), float(v)) for i, v in data.get("linear", [])]
            quadratic = [(int(i), int(j), float(v)) for i, j, v in data.get("quadratic", [])]
            return n, linear, quadratic

        if isinstance(data, dict) and "terms" in data:
            terms = data["terms"]
            max_idx = max((max(int(i), int(j)) for i, j, _ in terms), default=-1)
            n = max_idx + 1
            linear = [(int(i), float(v)) for i, j, v in terms if int(i) == int(j)]
            quadratic = [(int(i), int(j), float(v)) for i, j, v in terms if int(i) != int(j)]
            return n, linear, quadratic

        raise ValueError(
            "Unsupported JSON structure. Expected {'Q':...}, "
            "{'n':...,'linear':...,'quadratic':...}, or {'terms':...}."
        )

    raise ValueError(f"Unsupported file extension: {suffix}. Use .npy, .npz, or .json.")


def ising_to_json_dict(ising: IsingModel) -> dict:
    """Serialise an IsingModel to a JSON-safe dict."""
    return {
        "n": int(ising.n),
        "h": [[int(i), float(v)] for i, v in sorted(ising.h.items())],
        "J": [[int(i), int(j), float(v)] for (i, j), v in sorted(ising.J.items())],
        "offset": float(ising.offset),
    }


def scale_ising(ising: IsingModel, target_max: float) -> IsingModel:
    """Scale all Ising coefficients so that max(|h|, |J|) == target_max.

    Scaling keeps the optimal parameters unchanged in angle-space but maps
    coefficients into a numerically stable range for the quantum hardware.
    """
    if target_max <= 0:
        raise ValueError("target_max must be > 0")
    max_coeff = max(
        (max((abs(v) for v in ising.h.values()), default=0.0)),
        (max((abs(v) for v in ising.J.values()), default=0.0)),
    )
    if max_coeff == 0.0:
        return ising
    s = target_max / max_coeff
    return IsingModel(
        n=ising.n,
        h={i: float(v * s) for i, v in ising.h.items()},
        J={k: float(v * s) for k, v in ising.J.items()},
        offset=float(ising.offset * s),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Convert QUBO artifacts to ising.json for C-QAOA.")
    p.add_argument("--qubo-file", required=True, help="Path to QUBO file (.npy/.npz/.json).")
    p.add_argument("--out", required=True, help="Output path for ising.json.")
    p.add_argument("--scale-max", type=float, default=None,
                   help="If set, scale so that max(|h|,|J|) = value.")
    args = p.parse_args(argv)

    n, linear, quadratic = load_qubo_artifact(args.qubo_file)
    ising = qubo_terms_to_ising(n, linear, quadratic)

    if args.scale_max is not None:
        ising = scale_ising(ising, args.scale_max)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ising_to_json_dict(ising), indent=2), encoding="utf-8")

    print(f"Wrote: {out_path}")
    print(f"n={ising.n}, |h|={len(ising.h)}, |J|={len(ising.J)}, offset={ising.offset:.4f}")
    if args.scale_max is not None:
        print(f"Scaled to max(|h|,|J|)={args.scale_max}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
