"""
mkdir -p src/Solver/QAOA/Data/isings

for f in src/Solver/QAOA/Data/qubos_json/*.json; do
  base=$(basename "$f" .json)
  PYTHONPATH=src python3 -m Solver.QAOA.qubo_parser \
    --qubo-file "$f" \
    --out "src/Solver/QAOA/Data/isings/${base}.ising.json"
done


Purpose
-------
Convert a QUBO (x in {0,1}) into an Ising model (z in {+1,-1}) suitable for the
QAOA pipeline (Z / ZZ terms + offset).

Why this exists
---------------
Your QAOA stack should not depend on the internal QUBO construction details of
the other team. This module defines a clean contract:

  QUBO artifact  ->  Ising JSON  ->  QAOA (Estimator/Sampler)

Supported input formats
-----------------------
1) Dense numpy matrix: .npy or .npz (default key: "Q")
2) JSON:
   a) {"Q": [[...], [...], ...]}  dense matrix
   b) {"n": int, "linear": [[i, a_i], ...], "quadratic": [[i, j, b_ij], ...]}
   c) {"terms": [[i, j, value], ...]} where i==j denotes linear/diagonal
3) (Optional) dimod BQM .json (if dimod is installed). This is best-effort.

Important conventions
---------------------
- Energy convention assumed for dense Q is: E(x) = sum_i Q_ii x_i + sum_{i<j} (Q_ij + Q_ji) x_i x_j
  i.e., off-diagonals are symmetrized by SUM to be robust against “half-filled”
  matrices.

- Mapping uses: x = (1 - z)/2, with z = +1 for bit 0, z = -1 for bit 1.

CLI
---
python -m QAOA.qubo_parser --qubo-file path/to/Q.npy --out ising.json

or (explicit N,K metadata only needed for your mixer; not needed here):
python -m QAOA.qubo_parser --qubo-file qubo.json --out ising.json --scale-max 1.0
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


@dataclass(frozen=True)
class IsingModel:
    n: int
    h: Dict[int, float]
    J: Dict[Tuple[int, int], float]
    offset: float = 0.0


def qubo_terms_to_ising(
    n: int,
    linear_terms: Iterable[Tuple[int, float]],
    quadratic_terms: Iterable[Tuple[int, int, float]],
) -> IsingModel:
    """
    Convert QUBO terms (x in {0,1}) to Ising terms (z in {+1,-1}).

    QUBO:
        E(x) = sum_i a_i x_i + sum_{i<j} b_ij x_i x_j
    with x_i = (1 - z_i)/2.

    Ising:
        E(z) = offset + sum_i h_i z_i + sum_{i<j} J_ij z_i z_j
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")

    h: Dict[int, float] = {i: 0.0 for i in range(n)}
    J: Dict[Tuple[int, int], float] = {}
    offset = 0.0

    for i, a in linear_terms:
        if not (0 <= i < n):
            raise ValueError(f"Linear index out of range: i={i}, n={n}")
        a = float(a)
        offset += a / 2.0
        h[i] += -a / 2.0

    for i, j, b in quadratic_terms:
        if i == j:
            raise ValueError("Quadratic term requires i != j. Put diagonals into linear_terms.")
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError(f"Quadratic indices out of range: ({i},{j}), n={n}")
        if i > j:
            i, j = j, i
        b = float(b)

        offset += b / 4.0
        h[i] += -b / 4.0
        h[j] += -b / 4.0
        J[(i, j)] = J.get((i, j), 0.0) + (b / 4.0)

    # Drop exact zeros for cleanliness
    h = {i: v for i, v in h.items() if v != 0.0}
    J = {k: v for k, v in J.items() if v != 0.0}

    return IsingModel(n=n, h=h, J=J, offset=float(offset))


def _dense_qubo_to_terms(Q: np.ndarray) -> Tuple[int, List[Tuple[int, float]], List[Tuple[int, int, float]]]:
    Q = np.asarray(Q, dtype=float)
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError(f"Q must be square 2D array, got shape={Q.shape}")
    n = Q.shape[0]

    linear: List[Tuple[int, float]] = []
    for i in range(n):
        if Q[i, i] != 0.0:
            linear.append((i, float(Q[i, i])))

    quadratic: List[Tuple[int, int, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            b = float(Q[i, j] + Q[j, i])  # robust symmetrization
            if b != 0.0:
                quadratic.append((i, j, b))

    return n, linear, quadratic


def load_qubo_artifact(path: Union[str, Path]) -> Tuple[int, List[Tuple[int, float]], List[Tuple[int, int, float]]]:
    """
    Load a QUBO artifact from disk and return (n, linear_terms, quadratic_terms).

    See module docstring for supported formats.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    suffix = path.suffix.lower()

    if suffix == ".npy":
        Q = np.load(path, allow_pickle=False)
        return _dense_qubo_to_terms(Q)

    if suffix == ".npz":
        z = np.load(path, allow_pickle=False)
        if "Q" not in z:
            raise ValueError("NPZ file must contain array under key 'Q'")
        return _dense_qubo_to_terms(z["Q"])

    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))

        # Case (a): {"Q": dense matrix}
        if isinstance(data, dict) and "Q" in data:
            return _dense_qubo_to_terms(np.asarray(data["Q"], dtype=float))

        # Case (b): explicit term lists
        if isinstance(data, dict) and "n" in data and ("linear" in data or "quadratic" in data):
            n = int(data["n"])
            linear = [(int(i), float(v)) for i, v in data.get("linear", [])]
            quadratic = [(int(i), int(j), float(v)) for i, j, v in data.get("quadratic", [])]
            return n, linear, quadratic

        # Case (c): {"terms": [[i, j, value], ...]}
        if isinstance(data, dict) and "terms" in data:
            terms = data["terms"]
            # infer n
            max_idx = -1
            for i, j, _ in terms:
                max_idx = max(max_idx, int(i), int(j))
            n = max_idx + 1

            linear: List[Tuple[int, float]] = []
            quadratic: List[Tuple[int, int, float]] = []
            for i, j, v in terms:
                i, j, v = int(i), int(j), float(v)
                if i == j:
                    linear.append((i, v))
                else:
                    quadratic.append((i, j, v))
            return n, linear, quadratic

        if isinstance(data, dict) and data.get("type") in {"BinaryQuadraticModel", "bqm"}:
            try:
                import dimod  # type: ignore
            except Exception as exc:
                raise ValueError(
                    "This JSON looks like a dimod BQM, but dimod is not installed in this environment."
                ) from exc
            bqm = dimod.serialization.json.loads(data)
            n = bqm.num_variables
            # variables might not be 0..n-1; we remap to 0..n-1
            vars_sorted = sorted(bqm.variables)
            index = {v: i for i, v in enumerate(vars_sorted)}
            linear = [(index[v], float(bqm.linear[v])) for v in vars_sorted if bqm.linear[v] != 0.0]
            quadratic = []
            for (u, v), bias in bqm.quadratic.items():
                iu, iv = index[u], index[v]
                if iu > iv:
                    iu, iv = iv, iu
                if bias != 0.0:
                    quadratic.append((iu, iv, float(bias)))
            return n, linear, quadratic

        raise ValueError(
            "Unsupported JSON structure. Expected {'Q':...} or {'n':...,'linear':...,'quadratic':...} "
            "or {'terms':...} or a dimod BQM JSON."
        )

    raise ValueError(f"Unsupported file extension: {suffix}. Use .npy, .npz, or .json.")


def ising_to_json_dict(ising: IsingModel) -> dict:
    return {
        "n": int(ising.n),
        "h": [[int(i), float(v)] for i, v in sorted(ising.h.items())],
        "J": [[int(i), int(j), float(v)] for (i, j), v in sorted(ising.J.items())],
        "offset": float(ising.offset),
    }


def scale_ising(ising: IsingModel, target_max: float) -> IsingModel:
    """
    Scale all coefficients (h, J, offset) so that max(|h|,|J|) == target_max.
    If the model is all-zero (rare), returns unchanged.
    """
    target_max = float(target_max)
    if target_max <= 0:
        raise ValueError("target_max must be > 0")

    max_coeff = 0.0
    if ising.h:
        max_coeff = max(max_coeff, max(abs(v) for v in ising.h.values()))
    if ising.J:
        max_coeff = max(max_coeff, max(abs(v) for v in ising.J.values()))

    if max_coeff == 0.0:
        return ising

    s = target_max / max_coeff
    h = {i: float(v * s) for i, v in ising.h.items()}
    J = {k: float(v * s) for k, v in ising.J.items()}
    return IsingModel(n=ising.n, h=h, J=J, offset=float(ising.offset * s))


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Convert QUBO artifacts to ising.json for the QAOA pipeline.")
    p.add_argument("--qubo-file", required=True, help="Path to QUBO file (.npy/.npz/.json).")
    p.add_argument("--out", required=True, help="Output path for ising.json.")
    p.add_argument("--scale-max", type=float, default=None, help="If set, scale coefficients so max(|h|,|J|)=value.")

    args = p.parse_args(argv)

    n, linear, quadratic = load_qubo_artifact(args.qubo_file)
    ising = qubo_terms_to_ising(n, linear, quadratic)

    if args.scale_max is not None:
        ising = scale_ising(ising, args.scale_max)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ising_to_json_dict(ising), indent=2), encoding="utf-8")

    print(f"Wrote ising.json to: {out_path}")
    print(f"n={ising.n}, |h|={len(ising.h)} terms, |J|={len(ising.J)} terms, offset={ising.offset}")
    if args.scale_max is not None:
        print(f"Scaled to max(|h|,|J|)={args.scale_max}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
