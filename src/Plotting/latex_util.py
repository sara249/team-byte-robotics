"""Generate LaTeX tables from a named experiment run.

Usage
-----
    from src.Plotting.latex_util import generate_latex_tables
    generate_latex_tables("sara_TEST_2204")

Or run directly:
    python src/Plotting/latex_util.py sara_TEST_2204

Two tables are produced per experiment group and written to
results/<run_name>/tables/tables_<group>.tex:
  1. QPU time per instance per solver
  2. Percentage of feasible shots per instance per solver.
     Cells where no shot data exists show the failure reason instead.
"""

from pathlib import Path
from typing import Optional
import json
import sys

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# NN2C variants are never included in any table
_SOLVERS = ["CQAOASolver", "DirectGTSPQuboSolver"]

_SOLVER_DISPLAY = {
    "CQAOASolver": "C-QAOA",
    "DirectGTSPQuboSolver": "QUBO",
}

# Ordered list of (substring-to-match, short cell label) for failure reasons
_ERROR_PATTERNS = [
    ("timed out",         "Timeout"),
    ("timeout",           "Timeout"),
    ("not represented",   "Invalid tour"),
    ("no valid solution", "Invalid tour"),
    ("no embedding",      "Could not transpile"),
]


# ── helpers ──────────────────────────────────────────────────────────────────

def _esc(s) -> str:
    """Escape characters that are special in LaTeX."""
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def _failure_reason(err) -> str:
    """Map a raw error string to a short cell label, or empty string if no error."""
    if pd.isna(err) or str(err).strip() == "":
        return ""
    s = str(err).lower()
    for pattern, label in _ERROR_PATTERNS:
        if pattern in s:
            return label
    return "Error"


def _feasible_rate_from_json(json_path: Path) -> Optional[float]:
    """Return the fraction of feasible shots [0, 1] from a result JSON.

    - C-QAOA JSONs store this directly in best.feasible_rate.
    - QUBO JSONs do not; we compute it from the top-level full_distribution.
    Returns None if the file is missing or the field cannot be read.
    """
    if not json_path.exists():
        return None
    try:
        data = json.loads(json_path.read_text())
        algo = data.get("meta", {}).get("algorithm", "")
        if "C-QAOA" in algo:
            # CQAOA stores feasible_rate directly
            return data["best"].get("feasible_rate")
        # QUBO: compute from top-level full_distribution
        dist = data.get("full_distribution", [])
        if not dist:
            return None
        total = sum(entry["count"] for entry in dist)
        feasible = sum(entry["count"] for entry in dist if entry.get("feasible", False))
        return feasible / total if total > 0 else None
    except Exception:
        return None


def _find_json(results_dir: Path, instance: str, solver: str, rep: int) -> Path:
    """Locate the result JSON for a given (instance, solver, repetition).

    Tries an exact filename match first; falls back to scanning all files
    with the right solver/rep suffix and checking meta.instance_id.

    The fallback compares both the full CSV instance name AND its stem
    (extension stripped) against meta.instance_id, because some solvers
    strip file extensions like .tsp when writing the JSON (e.g. CSV has
    "4ulysses16.tsp" but JSON stores instance_id "4ulysses16").

    Returns a (possibly non-existent) Path so callers can check .exists().
    """
    direct = results_dir / f"{instance}_{solver}_rep{rep}.result.json"
    if direct.exists():
        return direct
    instance_stem = Path(instance).stem  # "4ulysses16.tsp" -> "4ulysses16"
    for candidate in sorted(results_dir.glob(f"*_{solver}_rep{rep}.result.json")):
        try:
            d = json.loads(candidate.read_text())
            json_id = d.get("meta", {}).get("instance_id", "")
            if json_id in (instance, instance_stem):
                return candidate
        except Exception:
            continue
    return direct  # non-existent; caller sees feasible_rate = None


def _booktabs_table(caption: str, label: str, col_fmt: str, header: str, rows: list) -> str:
    """Render a booktabs-style LaTeX table string."""
    body = "\n".join(f"    {r}" for r in rows)
    return (
        "\\begin{table}[htbp]\n"
        "  \\centering\n"
        f"  \\caption{{{caption}}}\n"
        f"  \\label{{{label}}}\n"
        f"  \\begin{{tabular}}{{{col_fmt}}}\n"
        "    \\toprule\n"
        f"    {header} \\\\\n"
        "    \\midrule\n"
        f"{body}\n"
        "    \\bottomrule\n"
        "  \\end{tabular}\n"
        "\\end{table}"
    )


# ── main function ─────────────────────────────────────────────────────────────

def generate_latex_tables(run_name: str, output_dir: Optional[Path] = None) -> None:
    """Generate two LaTeX tables per experiment group for a named run.

    Tables written to results/<run_name>/tables/ (or output_dir if given):
      tables_<group>.tex  —  QPU time and feasible shots %.

    Parameters
    ----------
    run_name:
        Folder name inside results/, e.g. "sara_TEST_2204".
    output_dir:
        Where to write .tex files. Defaults to results/<run_name>/tables/.
    """
    run_folder = _REPO_ROOT / "results" / run_name
    csv_path = run_folder / f"all_experiments_{run_name}.csv"

    if not csv_path.exists():
        print(f"[generate_latex_tables] CSV not found: {csv_path}")
        return

    if output_dir is None:
        output_dir = run_folder / "tables"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)

    # Map each base solver to its NN2C fallback for error lookup
    _NN2C_FALLBACK = {s: f"{s}_NN2C" for s in _SOLVERS}

    for group in sorted(df["experiment_group"].unique()):
        gdf_all = df[df["experiment_group"] == group]   # includes NN2C — used for error fallback
        gdf = gdf_all[gdf_all["solver"].isin(_SOLVERS)]  # non-NN2C only — used for data
        json_dir = run_folder / group / "raw_distributions" / "results"
        group_label = group.replace("_", "-").lower()

        # Instances sorted by dimension (then name to break ties).
        # Use gdf_all so instances that only appear as NN2C runs are still included.
        instances = list(
            gdf_all.drop_duplicates("instance")
            .sort_values(["dimension", "instance"])[["instance", "dimension"]]
            .itertuples(index=False, name=None)
        )

        tables = []

        # ── Table 1: QPU time ─────────────────────────────────────────────
        # CSV stores CQAOASolver.quantum_time in seconds and
        # DirectGTSPQuboSolver.quantum_time in milliseconds (copied verbatim
        # from JSON meta.quantum_time_ms).  Units are shown in column headers.
        qpu_headers = ["Instance", "$n$"] + [
            f"{_SOLVER_DISPLAY[s]} (s)" if "CQAOA" in s else f"{_SOLVER_DISPLAY[s]} (ms)"
            for s in _SOLVERS
        ]
        rows = []
        for inst, dim in instances:
            cells = [_esc(inst), str(int(dim))]
            for solver in _SOLVERS:
                match = gdf[(gdf["instance"] == inst) & (gdf["solver"] == solver)]
                if match.empty:
                    # Check if the NN2C variant ran and failed — show its error reason
                    nn2c = gdf_all[(gdf_all["instance"] == inst) & (gdf_all["solver"] == _NN2C_FALLBACK[solver])]
                    reason = _failure_reason(nn2c.iloc[0]["error"]) if not nn2c.empty else ""
                    cells.append(reason if reason else "---")
                    continue
                t = match["quantum_time"].mean()
                cells.append("---" if pd.isna(t) or t == 0 else f"{t:.2f}")
            rows.append(" & ".join(cells) + r" \\")

        tables.append(_booktabs_table(
            caption=(
                f"QPU time per instance for experiment group \\textit{{{_esc(group)}}}. "
                "C-QAOA values are wall-clock circuit execution time (seconds); "
                "QUBO values are D-Wave QPU access time (milliseconds)."
            ),
            label=f"tab:qpu-time-{group_label}",
            col_fmt="ll" + "r" * len(_SOLVERS),
            header=" & ".join(qpu_headers),
            rows=rows,
        ))

        # ── Table 2: Feasible shots % ─────────────────────────────────────
        # C-QAOA:  best.feasible_rate from JSON (already computed by the solver).
        # QUBO:    computed from full_distribution[*].feasible counts in JSON.
        # If no feasibility data exists, the cell shows the failure reason from
        # the CSV error column (Timeout / Invalid tour / Could not transpile).
        feas_headers = ["Instance", "$n$"] + [
            f"{_SOLVER_DISPLAY[s]} (\\%)" for s in _SOLVERS
        ]
        rows = []
        for inst, dim in instances:
            cells = [_esc(inst), str(int(dim))]
            for solver in _SOLVERS:
                match = gdf[(gdf["instance"] == inst) & (gdf["solver"] == solver)]
                if match.empty:
                    # Check if the NN2C variant ran and failed — show its error reason
                    nn2c = gdf_all[(gdf_all["instance"] == inst) & (gdf_all["solver"] == _NN2C_FALLBACK[solver])]
                    reason = _failure_reason(nn2c.iloc[0]["error"]) if not nn2c.empty else ""
                    cells.append(reason if reason else "---")
                    continue
                rep = int(match.iloc[0].get("repetition", 1))
                jp = _find_json(json_dir, inst, solver, rep)
                fr = _feasible_rate_from_json(jp)
                if fr is not None:
                    cells.append(f"{fr * 100:.1f}")
                else:
                    reason = _failure_reason(match.iloc[0]["error"])
                    if reason:
                        # Solver ran but failed — show why
                        cells.append(reason)
                    else:
                        # Solver ran and valid=True but JSON could not be located
                        cells.append("N/A")
            rows.append(" & ".join(cells) + r" \\")

        tables.append(_booktabs_table(
            caption=(
                f"Percentage of feasible shots per instance for experiment group "
                f"\\textit{{{_esc(group)}}}. "
                "A shot is feasible if it encodes a valid GTSP tour. "
                "Cells without shot data show the failure reason."
            ),
            label=f"tab:feasible-{group_label}",
            col_fmt="ll" + "r" * len(_SOLVERS),
            header=" & ".join(feas_headers),
            rows=rows,
        ))

        # ── Write ─────────────────────────────────────────────────────────
        preamble = (
            f"% Auto-generated tables for run: {run_name}, group: {group}\n"
            "% Required LaTeX packages: booktabs\n\n"
        )
        out_path = output_dir / f"tables_{group}.tex"
        out_path.write_text(preamble + "\n\n".join(tables) + "\n")
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python latex_util.py <run_name>")
        sys.exit(1)
    generate_latex_tables(sys.argv[1])
