"""run_cqaoa.py — C-QAOA p=1 entry point.

This is the main executable for the Constrained QAOA (C-QAOA) algorithm.
It runs the full optimization pipeline for a single GTSP instance and saves
results to JSON and CSV.

=== Full algorithm flow ===

    1. Load Ising model from <instance>.ising.json
       (pre-computed from the GTSP QUBO via qubo_parser.py)

    2. Load problem metadata from <instance>.problem_meta.json
       (n_nodes, n_steps, cluster assignments)

    3. Build two parametrized circuits (cqaoa_circuit.py):
         qc_obj    -- no measurement, for Estimator-based energy evaluation
         qc_sample -- with measurement, for Sampler-based shot counts

    4. Optimize variational parameters (gamma, beta):
         Grid search: sweep all (gamma, beta) points on a discrete grid,
                      evaluate <H_C>(gamma, beta) at each point,
                      pick the minimum energy point.
         SPSA:        gradient-free stochastic optimization, optionally
                      warm-started from the best grid point.

    5. Sample the circuit at the best (gamma, beta):
         Run the sampling circuit with many shots to collect bitstrings.

    6. Postprocess (solution.py):
         Decode each bitstring -> chosen node per step
         Check feasibility: one-hot per step AND cluster-once
         Select the feasible bitstring with the lowest Ising energy
         Compute the GTSP tour cost

    7. Save results to <outdir>/grid_p1_<timestamp>.{json,csv}

=== CLI usage ===

    # Local simulation (Aer):
    python -m Solver.CQAOA.run_cqaoa \\
        --ising-file Data/ising_scaled/21.ising.json \\
        --problem-meta Data/problem_meta/21.problem_meta.json \\
        --mixer xy_step --optimizer grid --grid 10 \\
        --gamma-min 0.5 --gamma-max 2.0 --beta-min 0.1 --beta-max 1.2 \\
        --shots 500 --outdir results/my_run

    # IBM Runtime:
    python -m Solver.CQAOA.run_cqaoa \\
        --mode ibm --backend-name ibm_marrakesh \\
        --ising-file Data/ising_scaled/21.ising.json \\
        --problem-meta Data/problem_meta/21.problem_meta.json \\
        --mixer xy_step --optimizer grid --grid 5 --shots 500 \\
        --outdir results/ibm_run
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .cqaoa_circuit import (
    IsingModel,
    OneHotConstraints,
    build_qaoa_circuit,
    ising_to_sparse_pauli_op,
    onehot_constraints_for_steps,
)
from .reporting import energy_stats_from_counts, save_grid_results
from .backends import (
    run_counts_local,
    compile_once_ibm,
    compile_once_ibm_estimator,
    run_counts_ibm_compiled,
    run_energies_ibm_compiled,
)
from .optimizers import SPSAConfig, spsa_optimize_2d_batched, grid_search_energy
from .solution import postprocess_counts_step_cluster


# =============================================================================
# Ising JSON loading
# =============================================================================

def load_ising_json(path: Path) -> IsingModel:
    """Load an Ising model from a JSON file produced by qubo_parser.py.

    Expected format:
        {"n": 21, "h": [[0, -0.77], ...], "J": [[0, 1, 0.9], ...], "offset": 0.0}
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    n = int(data["n"])
    h = {int(i): float(v) for i, v in data.get("h", [])}
    J: Dict[Tuple[int, int], float] = {}
    for i, j, v in data.get("J", []):
        ii, jj = int(i), int(j)
        if ii > jj:
            ii, jj = jj, ii
        J[(ii, jj)] = J.get((ii, jj), 0.0) + float(v)
    return IsingModel(n=n, h=h, J=J, offset=float(data.get("offset", 0.0)))


def _make_grid(num: int, lo: float, hi: float) -> List[float]:
    if num < 2:
        return [float(lo)]
    step = (hi - lo) / (num - 1)
    return [float(lo + k * step) for k in range(num)]


def _wrap_gamma(g: float) -> float:
    return float(g) % math.pi


def _wrap_beta(b: float) -> float:
    return float(b) % (math.pi / 2.0)


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(
        description="C-QAOA p=1 optimizer (grid or SPSA) on local Aer or IBM Runtime."
    )

    # Execution backend
    ap.add_argument("--mode", choices=["local", "ibm"], default="local",
                    help="'local' uses Aer simulator; 'ibm' uses IBM Runtime.")
    ap.add_argument("--optimizer", choices=["grid", "spsa"], default="grid")
    ap.add_argument("--p", type=int, default=1,
                    help="Number of QAOA layers. p=1: grid search ok. p>1: use spsa.")

    # Required inputs
    ap.add_argument("--ising-file", type=str, required=True,
                    help="Path to <instance>.ising.json (from qubo_parser.py).")
    ap.add_argument("--problem-meta", type=str, default=None,
                    help="Path to <instance>.problem_meta.json (for decoding and feasibility).")
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--outdir", type=str, default="results")

    # Mixer selection  (key choice for C-QAOA)
    ap.add_argument("--mixer", choices=["x", "xy_step"], default="x",
                    help="'xy_step' = constraint-preserving XY mixer (C-QAOA); "
                         "'x' = standard X mixer.")
    ap.add_argument("--n-nodes", type=int, default=None,
                    help="Required for --mixer xy_step. Graph nodes N.")
    ap.add_argument("--n-steps", type=int, default=None,
                    help="Required for --mixer xy_step. Tour steps K.")

    # Bit ordering
    ap.add_argument("--bit-order", choices=["qiskit", "direct"], default="qiskit")

    # Grid search parameters
    ap.add_argument("--grid", type=int, default=11,
                    help="Grid resolution per axis (grid^2 total evaluations).")
    ap.add_argument("--gamma-min", type=float, default=0.0)
    ap.add_argument("--gamma-max", type=float, default=math.pi)
    ap.add_argument("--beta-min", type=float, default=0.0)
    ap.add_argument("--beta-max", type=float, default=math.pi / 2.0)
    ap.add_argument("--grid-batch", type=int, default=200,
                    help="Points per batch call to the objective (IBM mode).")

    # SPSA parameters
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--spsa-learning-rate", type=float, default=0.2)
    ap.add_argument("--spsa-perturbation", type=float, default=0.1)
    ap.add_argument("--spsa-stability", type=float, default=10.0)
    ap.add_argument("--spsa-alpha", type=float, default=0.602)
    ap.add_argument("--spsa-gamma", type=float, default=0.101)
    ap.add_argument("--warmstart-grid", type=int, default=7,
                    help="Coarse grid size to warm-start SPSA (0 to disable).")

    # IBM-specific options
    ap.add_argument("--backend-name", type=str, default=None)
    ap.add_argument("--ibm-opt-level", type=int, default=1)
    ap.add_argument("--resilience-level", type=int, default=1)
    ap.add_argument("--ibm-sample-only", action="store_true",
                    help="Skip energy optimization; sample once at (gamma_min, beta_min).")

    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # --- Load inputs ---
    ising = load_ising_json(Path(args.ising_file))

    problem_meta: Dict[str, Any] = {}
    if args.problem_meta is not None:
        problem_meta = json.loads(Path(args.problem_meta).read_text(encoding="utf-8"))

    # --- Build XY mixer constraints (C-QAOA) ---
    # For the XY mixer, we need to know which qubits form each step partition.
    # n_nodes * n_steps must equal ising.n.
    constraints: Optional[OneHotConstraints] = None
    if args.mixer == "xy_step":
        if args.n_nodes is None or args.n_steps is None:
            raise ValueError("--mixer xy_step requires --n-nodes and --n-steps")
        n_nodes, n_steps = int(args.n_nodes), int(args.n_steps)
        if n_nodes * n_steps != int(ising.n):
            raise ValueError(
                f"xy_step: n_nodes*n_steps ({n_nodes}*{n_steps}={n_nodes*n_steps}) "
                f"must equal ising.n ({ising.n})"
            )
        constraints = onehot_constraints_for_steps(n_nodes, n_steps)

    # --- Build circuits ---
    # Two circuits are built for the same (gamma, beta) parameters:
    #   qc_obj:    no measurement -- used with Estimator to evaluate <H_C>
    #              during the optimization loop (cheaper than sampling)
    #   qc_sample: with measurement -- used for the final shot-based sampling
    initial_state = "onehot_basis" if args.mixer == "xy_step" else "uniform"
    qc_obj, _, _ = build_qaoa_circuit(
        ising, mixer=args.mixer, constraints=constraints, measure=False, p=args.p,
        initial_state=initial_state,
    )
    qc_sample, _, _ = build_qaoa_circuit(
        ising, mixer=args.mixer, constraints=constraints, measure=True, p=args.p,
        initial_state=initial_state,
    )

    meta_extra: Dict[str, Any] = {}

    # --- Set up objective and sampling functions ---
    if args.mode == "ibm":
        if args.ibm_sample_only:
            meta_extra["objective_mode"] = "sampler_only"

            def objective_batch(points):
                raise RuntimeError("Objective evaluation disabled by --ibm-sample-only.")
        else:
            # Compile Estimator circuit once; reuse across all grid/SPSA evaluations
            observable, offset = ising_to_sparse_pauli_op(ising)
            compiled_est = compile_once_ibm_estimator(
                qc_obj, observable, offset=offset,
                backend_name=args.backend_name, shots=int(args.shots),
                optimization_level=int(args.ibm_opt_level),
                resilience_level=int(args.resilience_level),
            )
            try:
                from .reporting import circuit_metrics
                meta_extra["transpiled_metrics_objective"] = circuit_metrics(compiled_est.isa_circuit)
            except Exception:
                meta_extra["transpiled_metrics_objective"] = {"error": "failed"}

            def objective_batch(points):
                pts = [(_wrap_gamma(g), _wrap_beta(b)) for g, b in points]
                return run_energies_ibm_compiled(compiled_est, pts)

        # Compile Sampler circuit once for the final shot collection
        compiled_sampler = compile_once_ibm(
            qc_sample, backend_name=args.backend_name, shots=int(args.shots),
            optimization_level=int(args.ibm_opt_level),
        )
        meta_extra["backend_name"] = compiled_sampler.backend_name
        try:
            from .reporting import circuit_metrics
            meta_extra["transpiled_metrics_sampling"] = circuit_metrics(compiled_sampler.isa_circuit)
        except Exception:
            meta_extra["transpiled_metrics_sampling"] = {"error": "failed"}

        def final_counts(g, b):
            return run_counts_ibm_compiled(compiled_sampler, gamma_val=_wrap_gamma(g), beta_val=_wrap_beta(b))

    else:
        # Local: evaluate expected energy from shot-based counts (no Estimator needed)
        def objective_batch(points):
            out = []
            for (g, b) in points:
                counts = run_counts_local(qc_sample, _wrap_gamma(g), _wrap_beta(b), int(args.shots))
                out.append(float(energy_stats_from_counts(ising, counts)["expected_energy"]))
            return out

        def final_counts(g, b):
            return run_counts_local(qc_sample, _wrap_gamma(g), _wrap_beta(b), int(args.shots))

    # --- Parameter optimization ---
    gammas = _make_grid(int(args.grid), float(args.gamma_min), float(args.gamma_max))
    betas  = _make_grid(int(args.grid), float(args.beta_min),  float(args.beta_max))

    trace_rows: List[Dict[str, Any]] = []

    if args.mode == "ibm" and args.ibm_sample_only:
        # Skip optimization: sample at the fixed point (gamma_min, beta_min)
        if int(args.grid) != 1 or args.gamma_min != args.gamma_max or args.beta_min != args.beta_max:
            raise ValueError("--ibm-sample-only requires --grid 1 and gamma_min==gamma_max, beta_min==beta_max")
        best_params: Dict[str, Any] = {
            "gamma": float(args.gamma_min), "beta": float(args.beta_min), "objective": float("nan")
        }

    elif args.optimizer == "grid":
        # Grid search: evaluate <H_C> at every (gamma, beta) point, pick the minimum
        best, rows = grid_search_energy(objective_batch, gammas, betas, batch_size=int(args.grid_batch))
        best_params = {"gamma": best["gamma"], "beta": best["beta"], "objective": best["expected_energy"]}
        trace_rows = rows

    else:
        # SPSA: optionally warm-start from the best coarse-grid point
        if int(args.warmstart_grid) >= 2:
            g0s = _make_grid(int(args.warmstart_grid), float(args.gamma_min), float(args.gamma_max))
            b0s = _make_grid(int(args.warmstart_grid), float(args.beta_min),  float(args.beta_max))
            warm_best, _ = grid_search_energy(objective_batch, g0s, b0s, batch_size=int(args.grid_batch))
            init_gamma, init_beta = float(warm_best["gamma"]), float(warm_best["beta"])
            meta_extra["warmstart"] = {"grid": int(args.warmstart_grid), "gamma": init_gamma, "beta": init_beta}
        else:
            init_gamma, init_beta = math.pi / 2.0, math.pi / 4.0

        cfg = SPSAConfig(
            iters=int(args.iters), a=float(args.spsa_learning_rate),
            c=float(args.spsa_perturbation), A=float(args.spsa_stability),
            alpha=float(args.spsa_alpha), gamma=float(args.spsa_gamma),
        )
        result = spsa_optimize_2d_batched(
            objective_batch, x0=(init_gamma, init_beta), cfg=cfg,
            bounds_gamma=(float(args.gamma_min), float(args.gamma_max)),
            bounds_beta=(float(args.beta_min), float(args.beta_max)),
            wrap=True, seed=int(args.seed),
        )
        best_params = {
            "gamma": float(result["best_params"]["gamma"]),
            "beta":  float(result["best_params"]["beta"]),
            "objective": float(result["best_value"]),
        }
        trace_rows = [
            {"iter": t.get("iter", -1), "gamma": t["gamma"], "beta": t["beta"],
             "expected_energy": t["y_curr"], "y_plus": t.get("y_plus", float("nan")),
             "y_minus": t.get("y_minus", float("nan")), "ak": t.get("ak", float("nan")),
             "ck": t.get("ck", float("nan")), "best_so_far": t.get("best_so_far", float("nan"))}
            for t in result["trace"]
        ]

    # --- Final sampling at best parameters ---
    counts = final_counts(best_params["gamma"], best_params["beta"])
    final_stats = energy_stats_from_counts(ising, counts)

    if args.mode == "ibm" and args.ibm_sample_only:
        best_params["objective"] = float(final_stats["expected_energy"])
        trace_rows = [{"gamma": best_params["gamma"], "beta": best_params["beta"],
                       "expected_energy": best_params["objective"]}]

    # --- Postprocessing: decode, check feasibility, select best feasible tour ---
    postproc = None
    if args.mixer == "xy_step":
        clusters = problem_meta.get("clusters", None)
        postproc = postprocess_counts_step_cluster(
            counts, ising=ising, n_nodes=int(args.n_nodes), n_steps=int(args.n_steps),
            clusters=clusters, bit_order=args.bit_order,
            source_file=problem_meta.get("source_file"),
        )

    # --- Assemble final result ---
    best = {
        "gamma": float(best_params["gamma"]),
        "beta":  float(best_params["beta"]),
        "objective_expected_energy": float(best_params["objective"]),
        "final_expected_energy":     float(final_stats["expected_energy"]),
        "final_energy_std":          float(final_stats["energy_std"]),
        "final_best_bitstring":      str(final_stats["best_bitstring"]),
        "final_best_energy":         float(final_stats["best_energy"]),
        "feasible_rate":             (None if postproc is None else float(postproc.feasible_rate)),
        "best_feasible_bitstring":   (None if postproc is None else postproc.best_feasible_bitstring),
        "best_feasible_energy":      (None if postproc is None else postproc.best_feasible_energy),
        "best_feasible_chosen_nodes":(None if postproc is None else postproc.best_feasible_chosen_nodes),
        "best_feasible_tour_cost":   (None if postproc is None else postproc.best_feasible_tour_cost),
        "sample_distribution":       (None if postproc is None else postproc.sample_distribution),
        "total_shots":               (None if postproc is None else postproc.total_shots),
        "full_distribution":         (None if postproc is None else postproc.full_distribution),
    }

    meta: Dict[str, Any] = {
        "algorithm": "C-QAOA",
        "mode": args.mode, "optimizer": args.optimizer, "p": args.p,
        "shots": int(args.shots), "mixer": args.mixer,
        "ising_file": args.ising_file, "problem_meta": args.problem_meta,
        "bit_order": args.bit_order, "grid": int(args.grid),
        "gamma_range": [float(args.gamma_min), float(args.gamma_max)],
        "beta_range":  [float(args.beta_min),  float(args.beta_max)],
    }
    meta.update(meta_extra)

    paths = save_grid_results(outdir, meta=meta, ising=ising, rows=trace_rows, best=best, qc=qc_sample, p=args.p)

    print("Best result:")
    print(best)
    print(f"Saved JSON: {paths['json']}")
    print(f"Saved CSV:  {paths['csv']}")


if __name__ == "__main__":
    main()
