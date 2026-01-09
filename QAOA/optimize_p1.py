# QAOA/optimize_p1.py
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable, Any

from QAOA.qaoa_circuit import IsingModel, build_qaoa_p1_circuit
from QAOA.run_local import run_counts_local
from QAOA.reporting import energy_stats_from_counts, save_grid_results


def load_ising_json(path: Path) -> IsingModel:
    data = json.loads(path.read_text(encoding="utf-8"))
    n = int(data["n"])
    h = {int(i): float(v) for i, v in data.get("h", [])}
    J = {
        (int(i), int(j)) if int(i) < int(j) else (int(j), int(i)): float(v)
        for i, j, v in data.get("J", [])
    }
    offset = float(data.get("offset", 0.0))
    return IsingModel(n=n, h=h, J=J, offset=offset)


def default_toy_ising() -> IsingModel:
    return IsingModel(
        n=4,
        h={0: 0.7, 1: -0.2, 2: 0.3},
        J={(0, 1): 0.9, (1, 2): -0.4},
        offset=0.0,
    )


def make_grid(num: int, lo: float, hi: float) -> List[float]:
    if num < 2:
        return [lo]
    step = (hi - lo) / (num - 1)
    return [lo + k * step for k in range(num)]


def grid_search_p1(
    ising: IsingModel,
    qc,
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


def main() -> None:
    ap = argparse.ArgumentParser(description="QAOA p=1 grid-search optimizer (local or IBM).")
    ap.add_argument("--mode", choices=["local", "ibm"], default="local")
    ap.add_argument("--ising-file", type=str, default=None)
    ap.add_argument("--shots", type=int, default=4000)

    ap.add_argument("--grid", type=int, default=11)
    ap.add_argument("--gamma-min", type=float, default=0.0)
    ap.add_argument("--gamma-max", type=float, default=math.pi)
    ap.add_argument("--beta-min", type=float, default=0.0)
    ap.add_argument("--beta-max", type=float, default=math.pi / 2.0)

    # IBM-specific (only used if --mode ibm)
    ap.add_argument("--backend-name", type=str, default=None)
    ap.add_argument("--ibm-opt-level", type=int, default=1)

    ap.add_argument("--outdir", type=str, default="results")
    args = ap.parse_args()

    ising = load_ising_json(Path(args.ising_file)) if args.ising_file else default_toy_ising()

    # Build parametrized circuit once
    qc, gamma_param, beta_param = build_qaoa_p1_circuit(ising)

    # Build executor depending on mode
    meta_extra: Dict[str, Any] = {}

    if args.mode == "local":
        def executor(g: float, b: float) -> Dict[str, int]:
            return run_counts_local(qc, gamma_param, beta_param, gamma_val=g, beta_val=b, shots=args.shots)

    else:
        from QAOA.run_ibm import compile_once_ibm, run_counts_ibm_compiled
        from QAOA.transpile_utils import circuit_metrics

        compiled = compile_once_ibm(
            qc,
            backend_name=args.backend_name,
            shots=args.shots,
            optimization_level=args.ibm_opt_level,
        )
        meta_extra["transpiled_metrics"] = circuit_metrics(compiled.isa_circuit)
        print("Transpiled metrics:", meta_extra["transpiled_metrics"])

        meta_extra["backend_name"] = compiled.backend_name
        meta_extra["ibm_opt_level"] = int(args.ibm_opt_level)

        def executor(g: float, b: float) -> Dict[str, int]:
            return run_counts_ibm_compiled(compiled, gamma_val=g, beta_val=b)

    gammas = make_grid(args.grid, args.gamma_min, args.gamma_max)
    betas = make_grid(args.grid, args.beta_min, args.beta_max)

    best, rows = grid_search_p1(ising, qc, executor, gammas, betas)

    meta = {
        "mode": args.mode,
        "p": 1,
        "shots": int(args.shots),
        "grid": int(args.grid),
        "gamma_range": [float(args.gamma_min), float(args.gamma_max)],
        "beta_range": [float(args.beta_min), float(args.beta_max)],
        "ising_file": args.ising_file,
        **meta_extra,
    }

    paths = save_grid_results(Path(args.outdir), meta=meta, ising=ising, rows=rows, best=best, qc=qc)

    print("Best (by expected_energy):")
    print(best)
    print(f"Saved CSV to:  {paths['csv']}")
    print(f"Saved JSON to: {paths['json']}")


if __name__ == "__main__":
    main()
