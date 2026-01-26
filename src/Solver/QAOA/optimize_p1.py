from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .qaoa_circuit import (
    IsingModel,
    OneHotConstraints,
    build_qaoa_p1_circuit,
    ising_to_sparse_pauli_op,
    onehot_constraints_for_steps,
)
from .reporting import energy_stats_from_counts, save_grid_results
from .transpile_utils import circuit_metrics

from .run_local import run_counts_local
from .run_ibm import (
    compile_once_ibm,
    compile_once_ibm_estimator,
    run_counts_ibm_compiled,
    run_energies_ibm_compiled,
)

from .optimizers import SPSAConfig, spsa_optimize_2d_batched
from .postprocess import postprocess_counts_step_cluster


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
    J: Dict[Tuple[int, int], float] = {}
    for i, j, v in data.get("J", []):
        ii, jj = int(i), int(j)
        if ii == jj:
            raise ValueError("Ising J terms must be off-diagonal (i != j).")
        if ii > jj:
            ii, jj = jj, ii
        J[(ii, jj)] = J.get((ii, jj), 0.0) + float(v)

    offset = float(data.get("offset", 0.0))
    return IsingModel(n=n, h=h, J=J, offset=offset)


# -----------------------------
# Utilities
# -----------------------------
def make_grid(num: int, lo: float, hi: float) -> List[float]:
    if num < 2:
        return [float(lo)]
    step = (hi - lo) / (num - 1)
    return [float(lo + k * step) for k in range(num)]


def wrap_gamma(g: float) -> float:
    return float(g) % math.pi


def wrap_beta(b: float) -> float:
    return float(b) % (math.pi / 2.0)


def _batched(points: List[Tuple[float, float]], batch_size: int) -> List[List[Tuple[float, float]]]:
    if batch_size <= 0:
        return [points]
    return [points[i : i + batch_size] for i in range(0, len(points), batch_size)]


# -----------------------------
# Grid search (energy objective)
# -----------------------------
def grid_search_energy(
    objective_batch: Callable[[List[Tuple[float, float]]], List[float]],
    gammas: List[float],
    betas: List[float],
    *,
    batch_size: int = 200,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    points: List[Tuple[float, float]] = [(float(g), float(b)) for g in gammas for b in betas]

    energies: List[float] = []
    for chunk in _batched(points, batch_size=batch_size):
        energies.extend(objective_batch(chunk))

    rows: List[Dict[str, Any]] = []
    best: Optional[Dict[str, Any]] = None

    for (g, b), e in zip(points, energies):
        row = {"gamma": float(g), "beta": float(b), "expected_energy": float(e)}
        rows.append(row)
        if best is None or row["expected_energy"] < best["expected_energy"]:
            best = row

    assert best is not None
    return best, rows


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="QAOA p=1 optimizer (grid or SPSA) in local or IBM mode.")
    ap.add_argument("--mode", choices=["local", "ibm"], default="local")
    ap.add_argument("--optimizer", choices=["grid", "spsa"], default="grid")

    ap.add_argument("--ising-file", type=str, required=True)
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--outdir", type=str, default="results")

    ap.add_argument(
        "--problem-meta",
        type=str,
        default=None,
        help="Optional JSON with extra info for decoding/feasibility (e.g., clusters).",
    )
    ap.add_argument(
        "--bit-order",
        choices=["qiskit", "direct"],
        default="qiskit",
        help="How to interpret count keys when converting to x[0..n-1]. Use 'qiskit' for standard Qiskit counts.",
    )

    # Mixer selection
    ap.add_argument("--mixer", choices=["x", "xy_step"], default="x")
    ap.add_argument("--n-nodes", type=int, default=None, help="Required for --mixer xy_step (Step×Node encoding).")
    ap.add_argument("--n-steps", type=int, default=None, help="Required for --mixer xy_step (Step×Node encoding).")

    # Grid config
    ap.add_argument("--grid", type=int, default=11, help="Grid resolution per axis for grid search.")
    ap.add_argument("--gamma-min", type=float, default=0.0)
    ap.add_argument("--gamma-max", type=float, default=math.pi)
    ap.add_argument("--beta-min", type=float, default=0.0)
    ap.add_argument("--beta-max", type=float, default=math.pi / 2.0)
    ap.add_argument("--grid-batch", type=int, default=200, help="Batch size for energy evaluations (IBM mode).")

    # SPSA config
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--spsa-learning-rate", type=float, default=0.2)  # cfg.a
    ap.add_argument("--spsa-perturbation", type=float, default=0.1)  # cfg.c
    ap.add_argument("--spsa-stability", type=float, default=10.0)  # cfg.A
    ap.add_argument("--spsa-alpha", type=float, default=0.602)  # cfg.alpha
    ap.add_argument("--spsa-gamma", type=float, default=0.101)  # cfg.gamma
    ap.add_argument(
        "--warmstart-grid",
        type=int,
        default=7,
        help="If >=2, do a coarse grid first and start SPSA from its best.",
    )

    # IBM options
    ap.add_argument("--backend-name", type=str, default=None)
    ap.add_argument("--ibm-opt-level", type=int, default=1)
    ap.add_argument("--resilience-level", type=int, default=1)

    ap.add_argument(
        "--ibm-sample-only",
        action="store_true",
        help=(
            "IBM mode: skip Estimator-based energy evaluation and only sample once at fixed "
            "(gamma_min,beta_min). Requires: --optimizer grid, --grid 1, and gamma/beta min==max."
        ),
    )

    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    ising = load_ising_json(Path(args.ising_file))

    # Optional problem meta (clusters, encoding_type, etc.)
    problem_meta: Dict[str, Any] = {}
    if args.problem_meta is not None:
        problem_meta = json.loads(Path(args.problem_meta).read_text(encoding="utf-8"))

    # -----------------------------
    # Mixer / constraints
    # -----------------------------
    constraints: Optional[OneHotConstraints] = None
    if args.mixer == "xy_step":
        if args.n_nodes is None or args.n_steps is None:
            raise ValueError("--mixer xy_step requires --n-nodes and --n-steps")
        n_nodes = int(args.n_nodes)
        n_steps = int(args.n_steps)
        if n_nodes * n_steps != int(ising.n):
            raise ValueError(
                f"xy_step requires n_nodes*n_steps == ising.n, got {n_nodes}*{n_steps} != {ising.n}"
            )
        constraints = onehot_constraints_for_steps(n_nodes, n_steps)

    # Build circuits:
    # - objective circuit: no measurement (Estimator-friendly)
    # - sampling circuit: includes measurement (Sampler/counts)
    qc_obj, gamma_p, beta_p = build_qaoa_p1_circuit(
        ising,
        mixer=("xy_step" if args.mixer == "xy_step" else "x"),
        constraints=constraints,
        measure=False,
        xy_topology="ring",
    )
    qc_sample, gamma_s, beta_s = build_qaoa_p1_circuit(
        ising,
        mixer=("xy_step" if args.mixer == "xy_step" else "x"),
        constraints=constraints,
        measure=True,
        xy_topology="ring",
    )

    # -----------------------------
    # Objective functions
    # -----------------------------
    meta_extra: Dict[str, Any] = {}

    if args.mode == "ibm":
        if args.ibm_sample_only:
            meta_extra["objective_mode"] = "sampler_only"

            def objective_batch(points: List[Tuple[float, float]]) -> List[float]:
                raise RuntimeError(
                    "Objective evaluation is disabled by --ibm-sample-only. "
                    "Use --optimizer grid --grid 1 with fixed gamma/beta."
                )

        else:
            observable, offset = ising_to_sparse_pauli_op(ising)

            compiled_est = compile_once_ibm_estimator(
                qc_obj,
                observable,
                offset=offset,
                backend_name=args.backend_name,
                shots=int(args.shots),
                optimization_level=int(args.ibm_opt_level),
                resilience_level=int(args.resilience_level),
            )
            try:
                meta_extra["transpiled_metrics_objective"] = circuit_metrics(compiled_est.isa_circuit)
            except Exception:
                meta_extra["transpiled_metrics_objective"] = {"error": "failed_to_extract_metrics"}

            def objective_batch(points: List[Tuple[float, float]]) -> List[float]:
                pts = [(wrap_gamma(g), wrap_beta(b)) for (g, b) in points]
                return run_energies_ibm_compiled(compiled_est, pts)

        compiled_sampler = compile_once_ibm(
            qc_sample,
            backend_name=args.backend_name,
            shots=int(args.shots),
            optimization_level=int(args.ibm_opt_level),
        )
        meta_extra["backend_name"] = compiled_sampler.backend_name
        try:
            meta_extra["transpiled_metrics_sampling"] = circuit_metrics(compiled_sampler.isa_circuit)
        except Exception:
            meta_extra["transpiled_metrics_sampling"] = {"error": "failed_to_extract_metrics"}

        def final_counts(g: float, b: float) -> Dict[str, int]:
            return run_counts_ibm_compiled(compiled_sampler, gamma_val=wrap_gamma(g), beta_val=wrap_beta(b))

    else:
        # Local: objective uses shot-based expected energy from counts.
        def objective_batch(points: List[Tuple[float, float]]) -> List[float]:
            out: List[float] = []
            for (g, b) in points:
                counts = run_counts_local(
                    qc_sample,
                    gamma_s,
                    beta_s,
                    gamma_val=wrap_gamma(g),
                    beta_val=wrap_beta(b),
                    shots=int(args.shots),
                )
                stats = energy_stats_from_counts(ising, counts)
                out.append(float(stats["expected_energy"]))
            return out

        def final_counts(g: float, b: float) -> Dict[str, int]:
            return run_counts_local(
                qc_sample,
                gamma_s,
                beta_s,
                gamma_val=wrap_gamma(g),
                beta_val=wrap_beta(b),
                shots=int(args.shots),
            )

    # -----------------------------
    # Run optimizer
    # -----------------------------
    gammas = make_grid(int(args.grid), float(args.gamma_min), float(args.gamma_max))
    betas = make_grid(int(args.grid), float(args.beta_min), float(args.beta_max))

    trace_rows: List[Dict[str, Any]] = []
    best_params: Dict[str, Any]

    if args.mode == "ibm" and args.ibm_sample_only:
        # In sampler-only mode we do not run an Estimator-based objective.
        # We only sample once at a fixed parameter point.
        if args.optimizer != "grid" or int(args.grid) != 1:
            raise ValueError("--ibm-sample-only requires --optimizer grid and --grid 1")
        if float(args.gamma_min) != float(args.gamma_max) or float(args.beta_min) != float(args.beta_max):
            raise ValueError("--ibm-sample-only requires gamma_min==gamma_max and beta_min==beta_max")

        best_params = {
            "gamma": float(args.gamma_min),
            "beta": float(args.beta_min),
            "objective": float("nan"),
        }
        trace_rows = []
    else:
        if args.optimizer == "grid":
            best, rows = grid_search_energy(objective_batch, gammas, betas, batch_size=int(args.grid_batch))
            best_params = {"gamma": best["gamma"], "beta": best["beta"], "objective": best["expected_energy"]}
            trace_rows = rows

        else:
            # Warmstart grid for SPSA if requested
            if int(args.warmstart_grid) >= 2:
                g0s = make_grid(int(args.warmstart_grid), float(args.gamma_min), float(args.gamma_max))
                b0s = make_grid(int(args.warmstart_grid), float(args.beta_min), float(args.beta_max))
                warm_best, _warm_rows = grid_search_energy(objective_batch, g0s, b0s, batch_size=int(args.grid_batch))
                init_gamma = float(warm_best["gamma"])
                init_beta = float(warm_best["beta"])
                meta_extra["warmstart"] = {"grid": int(args.warmstart_grid), "gamma": init_gamma, "beta": init_beta}
            else:
                init_gamma = float(math.pi / 2.0)
                init_beta = float(math.pi / 4.0)

            cfg = SPSAConfig(
                iters=int(args.iters),
                a=float(args.spsa_learning_rate),
                c=float(args.spsa_perturbation),
                A=float(args.spsa_stability),
                alpha=float(args.spsa_alpha),
                gamma=float(args.spsa_gamma),
            )

            result = spsa_optimize_2d_batched(
                objective_batch,
                x0=(init_gamma, init_beta),
                cfg=cfg,
                bounds_gamma=(float(args.gamma_min), float(args.gamma_max)),
                bounds_beta=(float(args.beta_min), float(args.beta_max)),
                wrap=True,
                seed=int(args.seed),
            )

            best_params = {
                "gamma": float(result["best_params"]["gamma"]),
                "beta": float(result["best_params"]["beta"]),
                "objective": float(result["best_value"]),
            }

            # Convert trace into rows compatible with save_grid_results (generic rows list)
            trace_rows = []
            for t in result["trace"]:
                trace_rows.append(
                    {
                        "iter": int(t.get("iter", -1)),
                        "gamma": float(t["gamma"]),
                        "beta": float(t["beta"]),
                        "expected_energy": float(t["y_curr"]),
                        "y_plus": float(t.get("y_plus", float("nan"))),
                        "y_minus": float(t.get("y_minus", float("nan"))),
                        "ak": float(t.get("ak", float("nan"))),
                        "ck": float(t.get("ck", float("nan"))),
                        "best_so_far": float(t.get("best_so_far", float("nan"))),
                    }
                )

    # -----------------------------
    # Final sampling + stats + postprocess
    # -----------------------------
    counts = final_counts(best_params["gamma"], best_params["beta"])
    final_stats = energy_stats_from_counts(ising, counts)

    if args.mode == "ibm" and args.ibm_sample_only:
        # Use the shot-based expected energy as the recorded objective in sampler-only mode.
        best_params["objective"] = float(final_stats["expected_energy"])
        trace_rows = [
            {
                "gamma": float(best_params["gamma"]),
                "beta": float(best_params["beta"]),
                "expected_energy": float(best_params["objective"]),
            }
        ]

    postproc = None
    if args.mixer == "xy_step":
        clusters = problem_meta.get("clusters", None)

        postproc = postprocess_counts_step_cluster(
            counts,
            ising=ising,
            n_nodes=int(args.n_nodes),
            n_steps=int(args.n_steps),
            clusters=clusters,
            bit_order=args.bit_order,
            source_file=problem_meta.get("source_file"),
        )

    best = {
        "gamma": float(best_params["gamma"]),
        "beta": float(best_params["beta"]),
        "objective_expected_energy": float(best_params["objective"]),
        "final_expected_energy": float(final_stats["expected_energy"]),
        "final_energy_std": float(final_stats["energy_std"]),
        "final_best_bitstring": str(final_stats["best_bitstring"]),
        "final_best_energy": float(final_stats["best_energy"]),
        "feasible_rate": (None if postproc is None else float(postproc.feasible_rate)),
        "best_feasible_bitstring": (None if postproc is None else postproc.best_feasible_bitstring),
        "best_feasible_energy": (None if postproc is None else postproc.best_feasible_energy),
        "best_feasible_chosen_nodes": (None if postproc is None else postproc.best_feasible_chosen_nodes),
        "best_feasible_tour_cost": (None if postproc is None else postproc.best_feasible_tour_cost),
    }

    meta: Dict[str, Any] = {
        "mode": args.mode,
        "optimizer": args.optimizer,
        "p": 1,
        "shots": int(args.shots),
        "mixer": args.mixer,
        "ising_file": args.ising_file,
        "problem_meta": args.problem_meta,
        "bit_order": args.bit_order,
        "grid": int(args.grid),
        "gamma_range": [float(args.gamma_min), float(args.gamma_max)],
        "beta_range": [float(args.beta_min), float(args.beta_max)],
        "ibm_sample_only": bool(args.ibm_sample_only),
    }
    meta.update(meta_extra)

    paths = save_grid_results(outdir, meta=meta, ising=ising, rows=trace_rows, best=best, qc=qc_sample)

    print("Best summary:")
    print(best)
    print(f"Saved CSV to:  {paths['csv']}")
    print(f"Saved JSON to: {paths['json']}")


if __name__ == "__main__":
    main()
