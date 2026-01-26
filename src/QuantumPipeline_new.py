# quantumPipeline_new.py
#
# Drop-in replacement for src/QuantumPipeline.py with the following improvements:
# - Robust handling of instance IDs that contain dots (no split(".")[0] assumptions here)
# - Config defaults (avoids KeyError if justPlot is missing)
# - Artifact preflight supports both "ising_scaled" and "isings_scaled" directory naming
# - Separation of solve vs. validation errors (keeps cost/tour even if validation fails)
# - Lazy plotting imports + plotting wrapped in try/except (pipeline doesn't crash due to plotting)

from pathlib import Path
import json
import traceback
from tqdm import tqdm

from InputParsing.InstanceParser import readInstance
from InputParsing.PipelineIO import saveResults
from Util.ConfigLoader import load_config
from Util.Dataclasses import validateSolution
from Util.Normalizer import calculateLowerBoundSolutionCost, calculateUpperBoundWorstInterClusterSum
from Util.Randomizer import Randomizer

from Solver.QAOAGTSPSolver import QAOAGTSPSolver


def _as_repo_path(repo_root: Path, maybe_path: str) -> Path:
    """Interpret config path as absolute if absolute, else relative to repo_root."""
    p = Path(maybe_path)
    return p if p.is_absolute() else (repo_root / p)


def _resolve_ising_dir(qaoa_root: Path, preferred_subdir: str) -> Path:
    """
    Support both historical folder names:
      - ising_scaled
      - isings_scaled
    Prefers 'preferred_subdir' if it exists, otherwise falls back.
    """
    preferred = qaoa_root / preferred_subdir
    if preferred.is_dir():
        return preferred

    # common fallback
    fallback = qaoa_root / ("isings_scaled" if preferred_subdir == "ising_scaled" else "ising_scaled")
    if fallback.is_dir():
        return fallback

    # last resort: return preferred (caller will error with useful message)
    return preferred


def _infer_inst_id(instance) -> str:
    """
    InstanceParser.readInstance() typically sets instance.name already as a stem-like identifier
    (without .tmp). We keep it as-is and *never* split on '.'.
    """
    return str(instance.name)


def _preflight_qaoa_artifacts(
    repo_root: Path,
    dataset_dir: Path,
    ising_dir: Path,
    meta_dir: Path,
    limit: int = 10,
) -> list:
    """Load instances, verify ising/meta existence and dimensional consistency."""
    gtsp_problems = [
        inst
        for path in dataset_dir.rglob("*.tmp")
        if (inst := readInstance(path)) is not None
    ]

    gtsp_problems.sort(key=calculateLowerBoundSolutionCost)
    gtsp_problems = gtsp_problems[:limit]

    missing = []
    mismatch = []

    for ins in gtsp_problems:
        inst_id = _infer_inst_id(ins)
        ising_path = ising_dir / f"{inst_id}.ising.json"
        meta_path = meta_dir / f"{inst_id}.problem_meta.json"

        if not ising_path.is_file():
            missing.append(f"missing ising: {ising_path}")
            continue
        if not meta_path.is_file():
            missing.append(f"missing meta:  {meta_path}")
            continue

        try:
            ising = json.loads(ising_path.read_text(encoding="utf-8"))
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

            ising_n = int(ising["n"])
            n_nodes = int(meta["n_nodes"])
            n_steps = int(meta["n_steps"])

            expected = n_nodes * n_steps

            # Primary consistency check
            if ising_n != expected:
                mismatch.append(
                    f"{inst_id}: ising.n={ising_n} != meta.n_nodes*n_steps={n_nodes}*{n_steps}={expected}"
                )

            # Secondary check: meta vs parsed instance (only if types make sense)
            dim = getattr(ins, "dimension", None)
            if isinstance(dim, int) and dim != n_nodes:
                mismatch.append(f"{inst_id}: meta.n_nodes={n_nodes} != instance.dimension={dim}")

            sets = getattr(ins, "gtsp_sets", None)
            if isinstance(sets, (list, tuple)) and len(sets) != n_steps:
                mismatch.append(f"{inst_id}: meta.n_steps={n_steps} != len(instance.gtsp_sets)={len(sets)}")


        except Exception as e:
            mismatch.append(f"{inst_id}: could not validate ising/meta dimensions ({e})")

    if missing or mismatch:
        parts = []
        if missing:
            parts.append("QAOA artifacts missing:\n  - " + "\n  - ".join(missing[:80]))
        if mismatch:
            parts.append("QAOA dimension mismatch:\n  - " + "\n  - ".join(mismatch[:80]))
        raise RuntimeError("\n\n".join(parts))

    return gtsp_problems


def runPipeline(config: dict, results_folder: Path, filename: str) -> list:
    repo_root = Path(__file__).resolve().parent.parent

    # -------- Dataset & QAOA artifact locations (configurable, with safe defaults) --------
    dataset_dir = _as_repo_path(
        repo_root,
        config.get("dataset_path", "Dataset/Cluster_subsample_Instances/3_5_Nodes"),
    )

    qaoa_root = _as_repo_path(
        repo_root,
        config.get("qaoa_artifacts_path", "src/Solver/QAOA/Data_subsample_3_5"),
    )

    preferred_ising_subdir = config.get("qaoa_ising_subdir", "ising_scaled")
    meta_subdir = config.get("qaoa_meta_subdir", "problem_meta")

    ising_dir = _resolve_ising_dir(qaoa_root, preferred_ising_subdir)
    meta_dir = qaoa_root / meta_subdir

    # -------- Preflight: ensure artifacts exist and are consistent (first N instances) --------
    gtsp_problems = _preflight_qaoa_artifacts(
        repo_root=repo_root,
        dataset_dir=dataset_dir,
        ising_dir=ising_dir,
        meta_dir=meta_dir,
        limit=int(config.get("pipeline_limit", 10)),
    )

    solvers = [
        QAOAGTSPSolver(),
    ]

    results = []

    for solver in solvers:
        for instance in tqdm(
            gtsp_problems,
            desc=f"Solving GTSP instances with {solver.__class__.__name__}",
            unit="instance",
            dynamic_ncols=True,
        ):
            lb = calculateLowerBoundSolutionCost(instance)
            penalty = 10 * calculateUpperBoundWorstInterClusterSum(instance)

            # 1) Solve: capture solver errors separately
            try:
                tour, cost, classical_time, quantum_time = solver.solve(instance, penalty, config)
            except Exception as e:
                traceback.print_exc()
                row = {
                    "instance": instance.name,
                    "dimension": getattr(instance, "dimension", None),
                    "clusters": getattr(instance, "gtsp_sets", None),
                    "solver": solver.__class__.__name__,
                    "cost": None,
                    "lower_bound": lb,
                    "normalized_cost": None,
                    "valid": False,
                    "error": f"SOLVE_ERROR: {e}",
                    "classical_time": 0,
                    "quantum_time": 0,
                    "tour": [],
                }
                results.append(row)
                saveResults(row, results_folder, filename)
                continue

            # 2) Validate: keep cost/tour even if invalid
            try:
                valid = validateSolution(tour, instance)
                validation_error = None
            except Exception as e:
                valid = False
                validation_error = f"VALIDATION_ERROR: {e}"

            # Avoid ZeroDivision and keep normalization only if feasible
            normalized_cost = None
            if cost is not None and lb not in (None, 0) and lb != 0:
                try:
                    normalized_cost = cost / lb
                except Exception:
                    normalized_cost = None

            row = {
                "instance": instance.name,
                "dimension": getattr(instance, "dimension", None),
                "clusters": getattr(instance, "gtsp_sets", None),
                "solver": solver.__class__.__name__,
                "cost": cost,
                "lower_bound": lb,
                "normalized_cost": normalized_cost,
                "valid": bool(valid),
                "error": validation_error,
                "classical_time": classical_time,
                "quantum_time": quantum_time,
                "tour": tour,
            }

            results.append(row)
            saveResults(row, results_folder, filename)

    return results


def _safe_plot(results_folder: Path, filename: str):
    """
    Plotting is non-critical; if seaborn/palette issues occur, do not crash the pipeline.
    """
    try:
        from Plotting.QuantumPlots import (
            plot_normalized_costs,
            plot_runtime,
            plot_normalized_costs_by_dimension_boxplot,
        )
    except Exception as e:
        print(f"[WARN] Plotting imports failed; skipping plots. Reason: {e}")
        return

    try:
        plot_normalized_costs(filename, results_folder)
    except Exception as e:
        print(f"[WARN] plot_normalized_costs failed: {e}")

    try:
        plot_runtime(filename, results_folder)
    except Exception as e:
        print(f"[WARN] plot_runtime failed: {e}")

    # This one previously failed due to palette dict missing keys; keep it non-fatal.
    try:
        plot_normalized_costs_by_dimension_boxplot(filename, results_folder)
    except Exception as e:
        print(f"[WARN] plot_normalized_costs_by_dimension_boxplot failed: {e}")


if __name__ == "__main__":
    Randomizer.setSeed(5)
    config = load_config()

    group = config.get("group", "qaoa_pipeline_test")
    justPlot = bool(config.get("justPlot", False))

    results_folder = Path(__file__).resolve().parent.parent / "results" / group
    results_folder.mkdir(parents=True, exist_ok=True)

    filename = "QuantumPipelineResults.csv"
    results_file = results_folder / filename

    if justPlot:
        if not results_file.is_file():
            raise FileNotFoundError(f"Results file not found: {results_file}")
        _safe_plot(results_folder, filename)
    else:
        # Remove old results file if it exists
        if results_file.is_file():
            results_file.unlink(missing_ok=True)

        _ = runPipeline(config, results_folder, filename)
        _safe_plot(results_folder, filename)
