"""generate_cqaoa_artifacts.py

One-shot script to generate missing ising.json and problem_meta.json files
for all instances used in the QuantumPipeline experiments (config.yml).

Run from repo root:
    python generate_cqaoa_artifacts.py

Outputs land in:
    src/Solver/CQAOA/Data_subsample_3_20/ising_scaled/<inst_id>.ising.json
    src/Solver/CQAOA/Data_subsample_3_20/problem_meta/<inst_id>.problem_meta.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent
sys.path.insert(0, str(repo_root / "src"))

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from InputParsing.InstanceParser import readInstance


# --- Inlined from cqaoa_circuit.py (avoids qiskit import) ---

@dataclass(frozen=True)
class IsingModel:
    n: int
    h: Dict[int, float]
    J: Dict[Tuple[int, int], float]
    offset: float = 0.0


def qubo_terms_to_ising(n, linear_terms, quadratic_terms) -> IsingModel:
    h = {i: 0.0 for i in range(n)}
    J: Dict[Tuple[int, int], float] = {}
    offset = 0.0
    for i, a in linear_terms:
        offset += a / 2.0
        h[i] += -a / 2.0
    for i, j, b in quadratic_terms:
        if i > j:
            i, j = j, i
        offset += b / 4.0
        h[i] += -b / 4.0
        h[j] += -b / 4.0
        J[(i, j)] = J.get((i, j), 0.0) + (b / 4.0)
    h = {i: v for i, v in h.items() if v != 0.0}
    J = {k: v for k, v in J.items() if v != 0.0}
    return IsingModel(n=n, h=h, J=J, offset=offset)


def ising_to_json_dict(ising: IsingModel) -> dict:
    return {
        "n": int(ising.n),
        "h": [[int(i), float(v)] for i, v in sorted(ising.h.items())],
        "J": [[int(i), int(j), float(v)] for (i, j), v in sorted(ising.J.items())],
        "offset": float(ising.offset),
    }


def scale_ising(ising: IsingModel, target_max: float) -> IsingModel:
    max_coeff = max(
        max((abs(v) for v in ising.h.values()), default=0.0),
        max((abs(v) for v in ising.J.values()), default=0.0),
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


def build_gtsp_qubo(instance):
    """Inline copy of GTSPQuboMatrix.build_gtsp_qubo (avoids dimod/neal imports)."""
    N = instance.dimension
    K = instance.gtsp_sets
    D = instance.edge_weights
    clusters = instance.gtsp_set_section

    all_edges = [w for row in D for w in row]
    penalty = sum(sorted(all_edges, reverse=True)[:K]) + 1

    Q = np.zeros((N * K, N * K))

    def idx(step, node):
        return step * N + node

    # Cost: edge weights
    for step in range(K):
        next_step = (step + 1) % K
        for i in range(N):
            for j in range(N):
                Q[idx(step, i), idx(next_step, j)] += D[i][j]

    # Constraint 1: exactly one node per step
    for step in range(K):
        nodes_at_step = [idx(step, i) for i in range(N)]
        for u in nodes_at_step:
            Q[u, u] -= penalty
        for a in range(len(nodes_at_step)):
            for b in range(a + 1, len(nodes_at_step)):
                Q[nodes_at_step[a], nodes_at_step[b]] += penalty

    # Constraint 2: each cluster visited exactly once
    for s1 in range(K):
        for s2 in range(s1 + 1, K):
            for cluster in clusters:
                for u in cluster:
                    for v in cluster:
                        Q[idx(s1, u), idx(s2, v)] += penalty

    # Constraint 3: no zero-weight edges (except self-loops)
    for step in range(K):
        next_step = (step + 1) % K
        for i in range(N):
            for j in range(N):
                if D[i][j] == 0 and i != j:
                    u, v = idx(step, i), idx(next_step, j)
                    Q[min(u, v), max(u, v)] += penalty

    return Q


from Util.NN2_extended import nn2c_get_reducedInstance

SCALE_MAX = 1.0

DATASETS = [
    {"path": "Dataset/PreprocessInstances/GTSPLIB_originals/3_5_Nodes",  "preprocessing": True},
    {"path": "Dataset/PreprocessInstances/GTSPLIB_originals/3_20_Nodes", "preprocessing": True},
    {"path": "Dataset/Cluster_subsample_Instances/3_5_Nodes",            "preprocessing": False},
    {"path": "Dataset/Cluster_subsample_Instances/3_20_Nodes",           "preprocessing": False},
]

out_ising = repo_root / "src" / "Solver" / "CQAOA" / "Data_subsample_3_20" / "ising_scaled"
out_meta  = repo_root / "src" / "Solver" / "CQAOA" / "Data_subsample_3_20" / "problem_meta"
out_ising.mkdir(parents=True, exist_ok=True)
out_meta.mkdir(parents=True, exist_ok=True)

generated = 0
skipped   = 0
errors    = 0

for dataset in DATASETS:
    dataset_path = repo_root / dataset["path"]
    preprocessing = dataset["preprocessing"]

    tmp_files = sorted(dataset_path.rglob("*.tmp"))
    if not tmp_files:
        print(f"[WARN] No .tmp files found in {dataset_path}")
        continue

    print(f"\n--- {dataset_path.name} (preprocessing={preprocessing}) ---")

    for tmp_path in tmp_files:
        instance = readInstance(tmp_path)
        if instance is None:
            print(f"  SKIP (parse failed): {tmp_path.name}")
            errors += 1
            continue

        if preprocessing:
            instance = nn2c_get_reducedInstance(instance)

        inst_id   = Path(str(instance.name)).stem
        ising_path = out_ising / f"{inst_id}.ising.json"
        meta_path  = out_meta  / f"{inst_id}.problem_meta.json"

        if ising_path.exists() and meta_path.exists():
            print(f"  skip (exists): {inst_id}")
            skipped += 1
            continue

        try:
            # Build QUBO (N*K × N*K dense matrix)
            Q = build_gtsp_qubo(instance)
            n = Q.shape[0]

            linear = [
                (i, float(Q[i, i]))
                for i in range(n) if Q[i, i] != 0.0
            ]
            quadratic = [
                (i, j, float(Q[i, j] + Q[j, i]))
                for i in range(n)
                for j in range(i + 1, n)
                if Q[i, j] + Q[j, i] != 0.0
            ]

            ising = qubo_terms_to_ising(n, linear, quadratic)
            ising = scale_ising(ising, SCALE_MAX)

            ising_path.write_text(
                json.dumps(ising_to_json_dict(ising), indent=2), encoding="utf-8"
            )

            meta = {
                "encoding_type": "direct_gtsp_step",
                "n_nodes": instance.dimension,
                "n_steps": instance.gtsp_sets,
                "clusters": instance.gtsp_set_section,
                "source_file": str(tmp_path),
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

            print(
                f"  generated: {inst_id}"
                f"  (n_nodes={instance.dimension}, n_steps={instance.gtsp_sets},"
                f"  ising.n={ising.n})"
            )
            generated += 1

        except Exception as e:
            print(f"  ERROR {inst_id}: {e}")
            errors += 1

print(f"\nDone. generated={generated}, skipped={skipped}, errors={errors}")
