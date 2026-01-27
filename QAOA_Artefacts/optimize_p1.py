"""
Run with 'python3 -m QAOA.optimize_p1 --mode local --shots 4000 --grid 11 ' 
or 'python3 -m QAOA.optimize_p1 --mode local --optimizer spsa --shots 4000 --iters 30'
or 'python3 -m QAOA.optimize_p1 --mode ibm --backend-name <ibm_backend> --optimizer spsa --shots 2000 --iters 10'
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from QAOA.qaoa_circuit import IsingModel, build_qaoa_p1_circuit
from QAOA.run_local import run_counts_local
from QAOA.reporting import energy_stats_from_counts, save_grid_results


# -----------------------------
# Model loading (Ising JSON)
# -----------------------------
def load_ising_json(path: Path) -> IsingModel:
    """
    Expected JSON format:
    {
      "n": 4,
      "h": [[0, 0.7], [1, -0.2]],
      "J": [[0, 1, 0.9], [1, 2, -0.4]],
      "offset": 0.0
    }
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    n = int(data["n"])
    h = {int(i): float(v) for i, v in data.get("h", [])}
    J = {}
    for i, j, v in data.get("J", []):
        ii, jj = int(i), int(j)
        if ii == jj:
            # if someone put diagonal terms into J, treat them as linear by default
            h[ii] = h.get(ii, 0.0) + float(v)
            continue
        if ii > jj:
            ii, jj = jj, ii
        J[(ii, jj)] = J.get((ii, jj), 0.0) + float(v)
    offset = float(data.get("offset", 0.0))
    return IsingModel(n=n, h=h, J=J, offset=offset)


def default_toy_ising() -> IsingModel:
    return IsingModel(
        n=4,
        h={0: 0.7, 1: -0.2, 2: 0.3},
        J={(0, 1): 0.9, (1, 2): -0.4},
        offset=0.0,
    )


# -----------------------------
# Grid search utilities
# -----------------------------
def make_grid(num: int, lo: float, hi: float) -> List[float]:
    if num < 2:
        return [lo]
    step = (hi - lo) / (num - 1)
    return [lo + k * step for k in range(num)]


def grid_search_p1(
    ising: IsingModel,
    executor: Callable[[float, float], Dict[str, int]],
    gammas: List[float],
    betas: List[float],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    best: Optional[Dict[str, Any]] = None

    for g in gammas:
        for b in betas:
            counts = executor(float(g), float(b))
            stats = energy_stats_from_counts(ising, counts)

            row = {
                "gamma": float(g),
                "beta": float(b),
                "shots": int(stats["shots"]),
                "expected_energy": float(stats["expected_energy"]),
                "energy_std": float(stats["energy_std"]),
                "best_bitstring": str(stats["best_bitstring"]),
                "best_energy": float(stats["best_energy"]),
            }
            rows.append(row)

            if best is None or row["expected_energy"] < best["expected_energy"]:
                best = row

    assert best is not None
    return best, rows


# -----------------------------
# Angle wrapping (p=1 defaults)
# -----------------------------
def wrap_gamma(g: float) -> float:
    return float(g) % math.pi


def wrap_beta(b: float) -> float:
    return float(b) % (math.pi / 2.0)


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="QAOA p=1 optimizer (grid or SPSA) in local or IBM mode.")
    ap.add_argument("--mode", choices=["local", "ibm"], default="local")
    ap.add_argument("--optimizer", choices=["grid", "spsa"], default="grid")

    ap.add_argument("--ising-file", type=str, default=None)
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--outdir", type=str, default="results")

    # Grid config
    ap.add_argument("--grid", type=int, default=11, help="Grid resolution per axis for grid search.")
    ap.add_argument("--gamma-min", type=float, default=0.0)
    ap.add_argument("--gamma-max", type=float, default=math.pi)
    ap.add_argument("--beta-min", type=float, default=0.0)
    ap.add_argument("--beta-max", type=float, default=math.pi / 2.0)

    # IBM-specific (only if --mode ibm)
    ap.add_argument("--backend-name", type=str, default=None)
    ap.add_argument("--ibm-opt-level", type=int, default=1)

    # SPSA config (only if --optimizer spsa)
    ap.add_argument("--iters", type=int, default=30, help="SPSA max iterations.")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--init-gamma", type=float, default=math.pi / 2.0)
    ap.add_argument("--init-beta", type=float, default=math.pi / 4.0)
    ap.add_argument(
        "--spsa-learning-rate",
        type=float,
        default=None,
        help="If set, constant learning_rate for SPSA. If omitted, SPSA may run a calibration phase.",
    )
    ap.add_argument(
        "--spsa-perturbation",
        type=float,
        default=None,
        help="If set, constant perturbation for SPSA. If omitted, SPSA may run a calibration phase.",
    )

    args = ap.parse_args()

    # Load model
    ising = load_ising_json(Path(args.ising_file)) if args.ising_file else default_toy_ising()

    # Build parametrized circuit once
    qc, gamma_param, beta_param = build_qaoa_p1_circuit(ising)

    # Executor selection (local vs IBM)
    meta_extra: Dict[str, Any] = {}
    if args.mode == "local":

        def executor(g: float, b: float) -> Dict[str, int]:
            return run_counts_local(
                qc,
                gamma_param,
                beta_param,
                gamma_val=wrap_gamma(g),
                beta_val=wrap_beta(b),
                shots=int(args.shots),
            )

    else:
        from QAOA.run_ibm import compile_once_ibm, run_counts_ibm_compiled

        compiled = compile_once_ibm(
            qc,
            backend_name=args.backend_name,
            shots=int(args.shots),
            optimization_level=int(args.ibm_opt_level),
        )
        meta_extra["backend_name"] = compiled.backend_name
        meta_extra["ibm_opt_level"] = int(args.ibm_opt_level)

        # Optional: include transpiled circuit metrics in the run metadata
        try:
            from QAOA.transpile_utils import circuit_metrics

            meta_extra["transpiled_metrics"] = circuit_metrics(compiled.isa_circuit)
        except Exception as _:
            # metrics are nice-to-have; don't fail the run if something changes in Qiskit internals
            meta_extra["transpiled_metrics"] = {"error": "failed_to_extract_metrics"}

        def executor(g: float, b: float) -> Dict[str, int]:
            return run_counts_ibm_compiled(compiled, gamma_val=wrap_gamma(g), beta_val=wrap_beta(b))

    # Shared meta
    meta: Dict[str, Any] = {
        "mode": args.mode,
        "optimizer": args.optimizer,
        "p": 1,
        "shots": int(args.shots),
        "ising_file": args.ising_file,
        **meta_extra,
    }

    outdir = Path(args.outdir)

    # -----------------------------
    # Optimizer: GRID
    # -----------------------------
    if args.optimizer == "grid":
        gammas = make_grid(int(args.grid), float(args.gamma_min), float(args.gamma_max))
        betas = make_grid(int(args.grid), float(args.beta_min), float(args.beta_max))

        best, rows = grid_search_p1(ising, executor, gammas, betas)

        meta.update(
            {
                "grid": int(args.grid),
                "gamma_range": [float(args.gamma_min), float(args.gamma_max)],
                "beta_range": [float(args.beta_min), float(args.beta_max)],
            }
        )

        paths = save_grid_results(outdir, meta=meta, ising=ising, rows=rows, best=best, qc=qc)
        print("Best (by expected_energy):")
        print(best)
        print(f"Saved CSV to:  {paths['csv']}")
        print(f"Saved JSON to: {paths['json']}")
        return

    # -----------------------------
    # Optimizer: SPSA (Qiskit Algorithms)
    # -----------------------------
    try:
        import numpy as np
        from qiskit_algorithms.optimizers import SPSA
        from qiskit_algorithms.utils import algorithm_globals
    except Exception as e:
        raise RuntimeError(
            "SPSA selected, but required packages are missing.\n"
            "Install with: pip install qiskit-algorithms numpy\n"
            f"Original error: {e}"
        )

    algorithm_globals.random_seed = int(args.seed)

    trace_rows: List[Dict[str, Any]] = []

    # SPSA callback signature (Qiskit Algorithms):
    # callback(nfev, parameters, value, stepsize, accepted)
    def callback(nfev, parameters, value, stepsize, accepted) -> None:
        g = wrap_gamma(float(parameters[0]))
        b = wrap_beta(float(parameters[1]))
        trace_rows.append(
            {
                "nfev": int(nfev),
                "gamma": g,
                "beta": b,
                "value": float(value),
                "stepsize": float(stepsize),
                "accepted": bool(accepted),
            }
        )

    def loss(x: Any) -> float:
        g = wrap_gamma(float(x[0]))
        b = wrap_beta(float(x[1]))
        counts = executor(g, b)
        stats = energy_stats_from_counts(ising, counts)
        return float(stats["expected_energy"])

    spsa = SPSA(
        maxiter=int(args.iters),
        learning_rate=args.spsa_learning_rate,
        perturbation=args.spsa_perturbation,
        callback=callback,
    )

    x0 = np.array([float(args.init_gamma), float(args.init_beta)], dtype=float)
    result = spsa.minimize(loss, x0=x0)

    best_g = wrap_gamma(float(result.x[0]))
    best_b = wrap_beta(float(result.x[1]))

    # Evaluate best point once more to store full stats (including best bitstring)
    best_counts = executor(best_g, best_b)
    best_stats = energy_stats_from_counts(ising, best_counts)
    best = {
        "gamma": best_g,
        "beta": best_b,
        "shots": int(best_stats["shots"]),
        "expected_energy": float(best_stats["expected_energy"]),
        "energy_std": float(best_stats["energy_std"]),
        "best_bitstring": str(best_stats["best_bitstring"]),
        "best_energy": float(best_stats["best_energy"]),
    }

    meta.update(
        {
            "iters": int(args.iters),
            "seed": int(args.seed),
            "init_gamma": float(args.init_gamma),
            "init_beta": float(args.init_beta),
            "spsa_learning_rate": args.spsa_learning_rate,
            "spsa_perturbation": args.spsa_perturbation,
            "nit": int(getattr(result, "nit", int(args.iters))),
            "nfev": int(getattr(result, "nfev", len(trace_rows))),
        }
    )

    paths = save_grid_results(outdir, meta=meta, ising=ising, rows=trace_rows, best=best, qc=qc)
    print("Best (SPSA):")
    print(best)
    print(f"Saved CSV to:  {paths['csv']}")
    print(f"Saved JSON to: {paths['json']}")


if __name__ == "__main__":
    main()
