from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from Util.Dataclasses import calculateSolutionCost


class QAOAGTSPSolver:
    """
    Pipeline-kompatibler Solver-Wrapper für euren QAOA-Flow (Option A):
    - Ruft "python -m Solver.QAOA.optimize_p1 ..." als Subprocess auf
    - Liest die erzeugte Result-JSON aus dem outdir
    - Gibt (tour, cost, classical_time, quantum_time) an die Pipeline zurück

    Erwartet, dass pro Instanz bereits Dateien existieren:
      src/Solver/QAOA/Data/isings/<inst_id>.ising.json
      src/Solver/QAOA/Data/meta/<inst_id>.problem_meta.json

    inst_id wird aus instance.name via Path(...).stem abgeleitet.
    """

    def __init__(self) -> None:
        pass

    def solve(
        self,
        instance: Any,
        penalty: float,
        config: dict,
        wandb_run=None,
    ) -> Tuple[List[int], float, float, float]:
        t0_total = time.time()

        # --- Repo Root (Datei liegt: <repo>/src/Solver/QAOAGTSPSolver.py) ---
        repo_root = Path(__file__).resolve().parents[2]

        # --- Instanz-ID robust ableiten (z.B. "21.tmp" -> "21") ---
        inst_id = Path(str(getattr(instance, "name", "unknown"))).stem

        # --- Default-Pfade für ising/meta (wie bei eurem CLI-Call) ---
        ising_path = repo_root / "src" / "Solver" / "QAOA" / "Data_subsample_3_20" / "ising_scaled" / f"{inst_id}.ising.json"
        meta_path  = repo_root / "src" / "Solver" / "QAOA" / "Data_subsample_3_20" / "problem_meta" / f"{inst_id}.problem_meta.json"

        if not ising_path.is_file():
            raise FileNotFoundError(f"Missing ising file for instance '{inst_id}': {ising_path}")
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing problem meta file for instance '{inst_id}': {meta_path}")

        # --- QAOA-Konfiguration lesen (nested unter config['qaoa']) ---
        qcfg: Dict[str, Any] = config.get("qaoa", {}) if isinstance(config, dict) else {}

        mode = str(qcfg.get("mode", "local"))  # "ibm" oder "local"

        optimizer = str(qcfg.get("optimizer", "grid"))  # "grid" oder "spsa"
        mixer = str(qcfg.get("mixer", "xy_step"))  # "xy_step" für Step-Cluster

        shots = int(qcfg.get("shots", 200))
        backend_name = qcfg.get("backend_name", None)

        # Grid params
        grid = int(qcfg.get("grid", 1))
        grid_batch = int(qcfg.get("grid_batch", 1))

        gamma_min = float(qcfg.get("gamma_min", 1.2))
        gamma_max = float(qcfg.get("gamma_max", gamma_min))
        beta_min = float(qcfg.get("beta_min", 0.7))
        beta_max = float(qcfg.get("beta_max", beta_min))

        # SPSA params (optional)
        iters = qcfg.get("iters", None)
        seed = qcfg.get("seed", None)
        spsa_lr = qcfg.get("spsa_learning_rate", None)
        spsa_pert = qcfg.get("spsa_perturbation", None)

        # IBM transpile/runtime knobs (optional)
        ibm_opt_level = int(qcfg.get("ibm_opt_level", 1))
        resilience_level = int(qcfg.get("resilience_level", 1))

        # Für xy_step: n_nodes=dimension, n_steps=#cluster
        meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_n_nodes = int(meta_json["n_nodes"])
        meta_n_steps = int(meta_json["n_steps"])

        # Config darf überschreiben, Default kommt aus Meta (Single Source of Truth)
        n_nodes = int(qcfg.get("n_nodes", meta_n_nodes))
        n_steps = int(qcfg.get("n_steps", meta_n_steps))


        if mixer == "xy_step":
            # Konsistenzcheck: ising.n == n_nodes*n_steps (sonst läuft QAOA nicht sinnvoll)
            try:
                ising_json = json.loads(ising_path.read_text(encoding="utf-8"))
                ising_n = int(ising_json["n"])
                expected = n_nodes * n_steps
                if ising_n != expected:
                    raise ValueError(
                        f"Dimension mismatch for xy_step: expected ising.n={expected} "
                        f"(n_nodes={n_nodes}, n_steps={n_steps}) but got ising.n={ising_n} "
                        f"for instance '{inst_id}'."
                    )
            except KeyError:
                raise ValueError(f"Invalid ising JSON (missing key 'n') for instance '{inst_id}': {ising_path}")

        if mode == "ibm" and not backend_name:
            raise ValueError("config['qaoa']['backend_name'] is required when mode == 'ibm'.")

        # --- Outdir pro Instanz/Run (damit keine Kollisionen) ---
        run_tag = time.strftime("%Y%m%d_%H%M%S")
        outdir = repo_root / "results" / "qaoa_pipeline" / f"{inst_id}_{run_tag}"
        outdir.mkdir(parents=True, exist_ok=True)

        # --- Subprocess Command: python -m Solver.QAOA.optimize_p1 ---
        cmd: List[str] = [
            sys.executable,
            "-m",
            "Solver.QAOA.optimize_p1",
            "--mode",
            mode,
            "--optimizer",
            optimizer,
            "--ising-file",
            str(ising_path),
            "--problem-meta",
            str(meta_path),
            "--mixer",
            mixer,
            "--shots",
            str(shots),
            "--outdir",
            str(outdir),
        ]

        # Mixer-spezifische Parameter
        if mixer == "xy_step":
            cmd += ["--n-nodes", str(n_nodes), "--n-steps", str(n_steps)]

        # Optimizer-spezifische Parameter
        if optimizer == "grid":
            cmd += [
                "--grid",
                str(grid),
                "--grid-batch",
                str(grid_batch),
                "--gamma-min",
                str(gamma_min),
                "--gamma-max",
                str(gamma_max),
                "--beta-min",
                str(beta_min),
                "--beta-max",
                str(beta_max),
            ]
        elif optimizer == "spsa":
            if iters is not None:
                cmd += ["--iters", str(int(iters))]
            if seed is not None:
                cmd += ["--seed", str(int(seed))]
            if spsa_lr is not None:
                cmd += ["--spsa-learning-rate", str(float(spsa_lr))]
            if spsa_pert is not None:
                cmd += ["--spsa-perturbation", str(float(spsa_pert))]

        # IBM-spezifische Parameter
        if mode == "ibm":
            cmd += [
                "--backend-name",
                str(backend_name),
                "--ibm-opt-level",
                str(ibm_opt_level),
                "--resilience-level",
                str(resilience_level),
            ]

        # --- Umgebung setzen: wichtig, damit "Solver.*" unter src/ gefunden wird ---
        env = os.environ.copy()
        src_path = str(repo_root / "src")
        env["PYTHONPATH"] = src_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

        # --- Run + Times ---
        t0_q = time.time()
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
        )
        quantum_time = time.time() - t0_q

        # Persistiere Logs zur Debugbarkeit (IBM-Fehler/Queue/Runtime)
        (outdir / "stdout.txt").write_text(proc.stdout or "", encoding="utf-8")
        (outdir / "stderr.txt").write_text(proc.stderr or "", encoding="utf-8")

        if proc.returncode != 0:
            raise RuntimeError(
                f"QAOA subprocess failed for instance '{inst_id}' (returncode={proc.returncode}). "
                f"See logs: {outdir / 'stderr.txt'}"
            )

        # --- Result JSON finden (optimize_p1 schreibt typischerweise *p1*.json) ---
        candidates = sorted(outdir.glob("*p1*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            # Fallback: irgendein json (ausgenommen logfiles)
            candidates = sorted(
                [p for p in outdir.glob("*.json") if p.name not in ("stdout.txt", "stderr.txt")],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        if not candidates:
            raise FileNotFoundError(f"No result JSON produced in outdir for instance '{inst_id}': {outdir}")

        result_path = candidates[0]
        result = json.loads(result_path.read_text(encoding="utf-8"))

        best = result.get("best", {}) if isinstance(result, dict) else {}

        # Direkt aus optimize_p1: Tour + Cost
        tour = best.get("best_feasible_chosen_nodes") or []
        cost = best.get("best_feasible_tour_cost")

        # Minimaler Fallback: falls optimize_p1 keine Kosten schreiben konnte (z.B. source_file Pfadproblem)
        if cost is None and tour:
            cost = float(calculateSolutionCost(tour, instance))

        if cost is None:
            cost = 1e18  # Pipeline bleibt stabil; valid wird dann ohnehin False

        # Optionales WandB-Logging (wenn verfügbar)
        try:
            if wandb_run is not None and hasattr(wandb_run, "log"):
                wandb_run.log(
                    {
                        "qaoa/instance": inst_id,
                        "qaoa/outdir": str(outdir),
                        "qaoa/result_json": str(result_path),
                        "qaoa/feasible_rate": best.get("feasible_rate"),
                        "qaoa/best_feasible_cost": cost if cost != 1e18 else None,
                        "qaoa/quantum_time_s": quantum_time,
                    }
                )
        except Exception:
            pass

        total_time = time.time() - t0_total
        classical_time = max(0.0, total_time - quantum_time)

        return tour, float(cost), classical_time, quantum_time
