"""Generate missing ising.json and problem_meta.json files for CQAOA.

Reads .gtsp_qubo (Python literal matrix) and .tmp (TSPLIB-style) files,
converts to the formats expected by CQAOASolver, and writes to
src/Solver/CQAOA/Data_subsample_3_20/.
"""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).parent
OUT_ISING = ROOT / "src" / "Solver" / "CQAOA" / "Data_subsample_3_20" / "ising_scaled"
OUT_META  = ROOT / "src" / "Solver" / "CQAOA" / "Data_subsample_3_20" / "problem_meta"

MISSING = [
    ROOT / "Dataset" / "Cluster_subsample_Instances" / "3_5_Nodes" / "4ulysses16.tsp_nodes_4",
    ROOT / "Dataset" / "Cluster_subsample_Instances" / "3_5_Nodes" / "5ulysses22.tsp_nodes_4",
    ROOT / "Dataset" / "Cluster_subsample_Instances" / "3_20_Nodes" / "5ulysses22.tsp_nodes_3",
]


def qubo_file_to_ising_json(qubo_path: Path, scale_max: float = 1.0) -> dict:
    Q = ast.literal_eval(qubo_path.read_text(encoding="utf-8").strip())
    n = len(Q)

    # Extract linear and quadratic terms (symmetrize off-diagonal)
    linear = [(i, float(Q[i][i])) for i in range(n) if Q[i][i] != 0.0]
    quadratic = [
        (i, j, float(Q[i][j] + Q[j][i]))
        for i in range(n) for j in range(i + 1, n)
        if Q[i][j] + Q[j][i] != 0.0
    ]

    # QUBO -> Ising  (x = (1 - z) / 2)
    h = {i: 0.0 for i in range(n)}
    J = {}
    offset = 0.0

    for i, a in linear:
        offset += a / 2.0
        h[i]   += -a / 2.0

    for i, j, b in quadratic:
        key = (min(i, j), max(i, j))
        offset   += b / 4.0
        h[i]     += -b / 4.0
        h[j]     += -b / 4.0
        J[key]    = J.get(key, 0.0) + b / 4.0

    # Remove zero h entries
    h = {i: v for i, v in h.items() if v != 0.0}

    # Scale so max(|h|, |J|) == scale_max
    max_coeff = max(
        max((abs(v) for v in h.values()), default=0.0),
        max((abs(v) for v in J.values()), default=0.0),
    )
    if max_coeff > 0.0:
        s = scale_max / max_coeff
        h      = {i: v * s for i, v in h.items()}
        J      = {k: v * s for k, v in J.items()}
        offset *= s

    return {
        "n": n,
        "h": [[i, v] for i, v in sorted(h.items())],
        "J": [[i, j, v] for (i, j), v in sorted(J.items())],
        "offset": offset,
    }


def tmp_file_to_meta_json(tmp_path: Path) -> dict:
    lines = tmp_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    n_nodes = n_steps = None
    clusters = []
    in_sets = False

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.upper().startswith("DIMENSION:"):
            n_nodes = int(line.split(":", 1)[1].strip())
        elif line.upper().startswith("GTSP_SETS:"):
            n_steps = int(line.split(":", 1)[1].strip())
        elif line.upper().startswith("GTSP_SET_SECTION"):
            in_sets = True
        elif in_sets:
            if line.upper() == "EOF":
                break
            parts = line.split()
            if "-1" not in parts:
                continue
            end = parts.index("-1")
            clusters.append([int(t) - 1 for t in parts[1:end]])  # 1-based -> 0-based

    return {
        "encoding_type": "direct_gtsp_step",
        "n_nodes": n_nodes,
        "n_steps": n_steps,
        "clusters": clusters,
        "source_file": str(tmp_path),
    }


def main():
    OUT_ISING.mkdir(parents=True, exist_ok=True)
    OUT_META.mkdir(parents=True, exist_ok=True)

    for base in MISSING:
        stem = base.name
        qubo_path = Path(str(base) + ".gtsp_qubo")
        tmp_path  = Path(str(base) + ".tmp")

        print(f"\n=== {stem} ===")

        # Ising
        ising_out = OUT_ISING / f"{stem}.ising.json"
        ising_dict = qubo_file_to_ising_json(qubo_path)
        ising_out.write_text(json.dumps(ising_dict, indent=2), encoding="utf-8")
        print(f"  Wrote ising:  {ising_out}  (n={ising_dict['n']}, |h|={len(ising_dict['h'])}, |J|={len(ising_dict['J'])})")

        # Problem meta
        meta_out = OUT_META / f"{stem}.problem_meta.json"
        meta_dict = tmp_file_to_meta_json(tmp_path)
        meta_out.write_text(json.dumps(meta_dict, indent=2), encoding="utf-8")
        print(f"  Wrote meta:   {meta_out}  (n_nodes={meta_dict['n_nodes']}, n_steps={meta_dict['n_steps']})")

    print("\nDone.")


if __name__ == "__main__":
    main()
