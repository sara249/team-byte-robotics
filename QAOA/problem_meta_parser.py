"""
problem_meta_parser.py

Generate problem_meta.json files from GTSP .tmp instances (TSPLIB-style).

This is intended to bridge "instance space" (DIMENSION, GTSP_SET_SECTION, clusters)
into the QAOA postprocessing stage (decode / feasibility checks).

What it extracts
----------------
- n_nodes  : DIMENSION
- n_steps  : GTSP_SETS
- clusters : from GTSP_SET_SECTION (converted from 1-based -> 0-based indices)

Output format (JSON)
--------------------
{
  "encoding_type": "direct_gtsp_step",
  "n_nodes": 5,
  "n_steps": 3,
  "clusters": [[2,3,4],[0],[1]],
  "source_file": "path/to/instance.tmp"
}

CLI examples
------------
Parse a single file:
  python -m QAOA.problem_meta_parser --input instance.tmp --out-dir QAOA/Data

Parse all .tmp files in a directory:
  python -m QAOA.problem_meta_parser --input QAOA/Data/instances --glob "*.tmp" --out-dir QAOA/Data/meta

By default output name is "<stem>.problem_meta.json".
Use --adjacent to write next to the instance file.

Notes / pitfalls
----------------
- GTSP_SET_SECTION node IDs are typically 1-based. We convert to 0-based.
- This parser does NOT depend on the QUBO / Ising conversion (separate contract).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class GtspMeta:
    n_nodes: int
    n_steps: int
    clusters: List[List[int]]  # 0-based node indices


def parse_gtsp_tmp_text(lines: Sequence[str]) -> GtspMeta:
    n_nodes: Optional[int] = None
    n_steps: Optional[int] = None
    clusters: List[List[int]] = []

    in_sets = False

    for raw in lines:
        line = raw.strip()
        if not line:
            continue

        # Header fields
        if line.upper().startswith("DIMENSION:"):
            n_nodes = int(line.split(":", 1)[1].strip())
            continue

        if line.upper().startswith("GTSP_SETS:"):
            n_steps = int(line.split(":", 1)[1].strip())
            continue

        # Section start
        if line.upper().startswith("GTSP_SET_SECTION"):
            in_sets = True
            continue

        if in_sets:
            if line.upper() == "EOF":
                break

            parts = line.split()
            if "-1" not in parts:
                # some files can have line breaks; we keep it strict for now
                continue

            end = parts.index("-1")
            if end < 2:
                # Must contain at least: <cluster_id> <node> -1
                raise ValueError(f"Malformed GTSP_SET_SECTION line: {raw!r}")

            # parts[0] is cluster_id (label), parts[1:end] are nodes (1-based)
            node_tokens = parts[1:end]
            cluster_nodes = [int(t) - 1 for t in node_tokens]  # 1-based -> 0-based
            if any(v < 0 for v in cluster_nodes):
                raise ValueError(f"Found node id 0 in GTSP_SET_SECTION (expected 1-based). Line: {raw!r}")
            clusters.append(cluster_nodes)

    if n_nodes is None:
        raise ValueError("Missing DIMENSION header.")
    if n_steps is None:
        raise ValueError("Missing GTSP_SETS header.")
    if len(clusters) != n_steps:
        raise ValueError(f"Parsed {len(clusters)} clusters, but GTSP_SETS={n_steps}.")

    # Sanity: nodes within range
    for c in clusters:
        for v in c:
            if not (0 <= v < n_nodes):
                raise ValueError(f"Cluster node index out of range after 0-based conversion: {v} not in [0,{n_nodes-1}]")

    return GtspMeta(n_nodes=n_nodes, n_steps=n_steps, clusters=clusters)


def parse_gtsp_tmp_file(path: Path) -> GtspMeta:
    text = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    return parse_gtsp_tmp_text(text)


def make_meta_json(meta: GtspMeta, source_file: Path, encoding_type: str = "direct_gtsp_step") -> dict:
    return {
        "encoding_type": str(encoding_type),
        "n_nodes": int(meta.n_nodes),
        "n_steps": int(meta.n_steps),
        "clusters": [[int(x) for x in cl] for cl in meta.clusters],
        "source_file": str(source_file),
    }


def write_meta(
    source_file: Path,
    out_dir: Optional[Path],
    *,
    adjacent: bool,
    encoding_type: str,
    overwrite: bool,
) -> Path:
    meta = parse_gtsp_tmp_file(source_file)
    payload = make_meta_json(meta, source_file, encoding_type=encoding_type)

    if adjacent:
        target = source_file.with_name(f"{source_file.stem}.problem_meta.json")
        target.parent.mkdir(parents=True, exist_ok=True)
    else:
        if out_dir is None:
            raise ValueError("out_dir must be set when not using --adjacent")
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / f"{source_file.stem}.problem_meta.json"

    if target.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {target} (use --overwrite)")

    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def collect_inputs(input_path: Path, glob_pat: str) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(input_path.glob(glob_pat))
    raise FileNotFoundError(input_path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Generate problem_meta.json from GTSP .tmp instances.")
    p.add_argument("--input", required=True, help="Path to a .tmp file OR a directory containing .tmp files.")
    p.add_argument("--glob", default="*.tmp", help="Glob pattern when --input is a directory (default: *.tmp).")
    p.add_argument("--out-dir", default=None, help="Directory to write meta JSON files (ignored with --adjacent).")
    p.add_argument("--adjacent", action="store_true", help="Write meta next to each instance file.")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing meta files.")
    p.add_argument("--encoding-type", default="direct_gtsp_step", help="Value to store in 'encoding_type' field.")

    args = p.parse_args(argv)

    input_path = Path(args.input)
    out_dir = Path(args.out_dir) if args.out_dir is not None else None

    files = collect_inputs(input_path, args.glob)
    if not files:
        print(f"No files found for input={input_path} glob={args.glob}", file=sys.stderr)
        return 2

    ok = 0
    failed: List[Tuple[Path, str]] = []
    for f in files:
        try:
            target = write_meta(
                f,
                out_dir,
                adjacent=bool(args.adjacent),
                encoding_type=str(args.encoding_type),
                overwrite=bool(args.overwrite),
            )
            ok += 1
            print(f"[OK] {f} -> {target}")
        except Exception as exc:
            failed.append((f, str(exc)))
            print(f"[FAIL] {f}: {exc}", file=sys.stderr)

    if failed:
        print(f"\nCompleted with {len(failed)} failures out of {len(files)} files.", file=sys.stderr)
        return 1

    print(f"\nCompleted successfully: wrote {ok} meta files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
