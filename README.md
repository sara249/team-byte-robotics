# Quantum Optimization for the Generalized Traveling Salesman Problem (GTSP)

This repository accompanies our paper **“Quantum Optimization for the Generalized Traveling Salesman Problem”** (Melinda Braun, Michael Ertl, Tommy Kiss, Sara Juarez Oropeza, LMU Munich).
It provides a **benchmarking pipeline** that compares multiple **classical** and **quantum** solvers for small GTSP instances (typically **< 20 nodes**), including QAOA variants and (where included) additional quantum baselines.

> **Main entry point:** `src/QuantumPipeline.py`  
> The pipeline runs a solver suite on a dataset folder, stores results to CSV, and produces plots.

---



## 1. Generalized Traveling Salesman Problem (GTSP)

The **Generalized Traveling Salesman Problem (GTSP)** is a generalization of the classical Traveling Salesman Problem (TSP).

* The goal is to find a **minimum-cost tour** that:

  * starts at some node,
  * visits **exactly one node from each cluster**,
  * and returns to the starting node (depending on the variant).

GTSP arises naturally in many applications where we have **groups of locations** and need to choose exactly one representative from each group (e.g. neighborhoods, regions, task variants, alternative service points).

---

## 2. Byte Robotics Use Case

This project is motivated by a real-world sequence-planning problem in industrial robotics at **Byte Robotics**. In many applications, a robot has to perform a series of subtasks in sequence – for example cutting, drilling, welding, or polishing. Each subtask can typically be executed in multiple ways:

- different **entry points** (e.g. one of the corners of a rectangle), and  
- different **robot configurations** (e.g. elbow up / elbow down, multiple inverse kinematics solutions).

From a GTSP perspective:

- Each **cluster** corresponds to a **subtask** (e.g. “cut out this rectangle”).
- Each **node inside a cluster** represents one **variant** of how this subtask can be executed, i.e. a specific combination of entry point and robot configuration.

The resulting GTSP instance asks for a tour that:

1. selects **exactly one node from each cluster** (each subtask is executed exactly once), and  
2. **minimizes the total cost**, where the cost is composed of:
   - the distance in the robot’s joint (axis) space (≥ 6 dimensions for a 6-axis robot),
   - plus penalties or avoidance of **inadmissible motions**, such as collisions.

---

## 3) What this code does

- Loads GTSP instances (`.tmp`) from a dataset folder.
- Runs a **suite of solvers** (classical + quantum) in a consistent evaluation setup.
- Collects per-instance results (tour cost, feasibility, runtime metrics, etc.).
- Writes results to a CSV and generates plots used for evaluation in the paper.

The solver suite is intended to be **balanced**: no single solver is treated as the “default” or primary result. QAOA variants (including constrained and direct encodings) are evaluated alongside classical baselines.

---

## 4) Installation

### 4.1 Python environment

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

Install dependencies (either from `requirements.txt` or manually). 

Optional (only if used by your plotting/logging setup):

```bash
pip install wandb
```

### 4.2 Make `src/` importable

Most scripts assume imports like `from Solver...`. Run from repo root:

```bash
export PYTHONPATH=src
```

(Windows PowerShell: `setx PYTHONPATH "$PWD\src"` or set per-session.)

---

## 5) Running the benchmark pipeline

### 5.1 Default run (solve + plot)

From repo root:

```bash
export PYTHONPATH=src
python src/QuantumPipeline.py
```

This will:
1. load the dataset (see **3.3**),
2. run all solvers listed in `QuantumPipeline.py`,
3. append results to `results/<group>/QuantumPipelineResults.csv`,
4. generate plots into the same results folder.

### 5.2 Plot-only mode

The pipeline supports a “plot only” path controlled via the config loader (`Util.ConfigLoader.load_config`), using keys like:

- `justPlot: true` → only load CSV + generate plots
- `mergeExperimentResults: true` → merge multiple runs and re-plot

(Exact key names depend on your config file.)

### 5.3 Dataset location

Inside `QuantumPipeline.py` the dataset path is currently set as something like:

```python
dataset_path = <repo_root>/Dataset/Cluster_subsample_Instances/3_5_Nodes
```

If you want to run a different dataset, adjust that variable (or refactor to make it a config parameter).

---

## 6) QAOA artifacts: Ising + meta generation

The constrained QAOA solvers expect **pre-generated artifacts**:

- `*.ising.json`  (Ising coefficients for QAOA execution)
- `*.problem_meta.json` (instance metadata for decoding/feasibility checks)

The artifact name **must match** the instance stem:
- if the instance is `Dataset/.../ulysses22.tmp`, then artifacts should be
  - `ulysses22.ising.json`
  - `ulysses22.problem_meta.json`

### 6.1 Generate `problem_meta.json` from `.tmp`

Example CLI:

```bash
export PYTHONPATH=src
python -m Solver.QAOA.problem_meta_parser   --input Dataset/Cluster_subsample_Instances/3_5_Nodes   --glob "*.tmp"   --out-dir src/Solver/QAOA/Data_subsample_3_5/problem_meta   --overwrite
```

This extracts:
- `n_nodes` (DIMENSION)
- `n_steps` (GTSP_SETS)
- `clusters` (0-based indices from `GTSP_SET_SECTION`)

### 6.2 Convert QUBO → Ising

If you already have QUBO artifacts (dense matrix or terms), convert via:

```bash
export PYTHONPATH=src
python -m Solver.QAOA.qubo_parser   --qubo-file path/to/<instance>.json   --out src/Solver/QAOA/Data_subsample_3_5/ising_scaled/<instance>.ising.json   --scale-max 1.0
```

**Scaling (`--scale-max`) is strongly recommended** for hardware runs:
- it limits `max(|h|, |J|)`, preventing extremely large rotation angles that can worsen noise sensitivity.

### 6.3 Converting legacy `.gtsp_qubo` (optional helper)

If QUBOs are stored as Python-literal matrices in `*.gtsp_qubo`, use:

```bash
python src/Solver/QAOA/convert_gtsp_qubo_to_json.py
```

Adjust input/output directories inside the script before running.

---

## 7) Running QAOA p=1 directly (local or IBM)

The QAOA module provides a standalone optimizer (`grid` or `SPSA`) for **p=1**:

- Local mode: uses Aer (shot-based energy estimate)
- IBM mode: uses EstimatorV2 for energy evaluation + SamplerV2 for final counts

### 7.1 Local grid search (example)

```bash
export PYTHONPATH=src
python -m Solver.QAOA.optimize_p1   --mode local   --optimizer grid   --ising-file src/Solver/QAOA/Data_subsample_3_5/ising_scaled/<instance>.ising.json   --shots 4000   --grid 11   --outdir results/qaoa_local/<instance>
```

### 7.2 IBM SPSA + final sampling (example)

```bash
export PYTHONPATH=src
python -m Solver.QAOA.optimize_p1   --mode ibm   --optimizer spsa   --ising-file src/Solver/QAOA/Data_subsample_3_5/ising_scaled/<instance>.ising.json   --problem-meta src/Solver/QAOA/Data_subsample_3_5/problem_meta/<instance>.problem_meta.json   --shots 500   --iters 60   --backend-name <YOUR_BACKEND>   --ibm-opt-level 1   --resilience-level 1   --outdir results/qaoa_ibm/<instance>
```

### 7.3 Mixer selection (X vs XY “one-hot”)

`optimize_p1` supports:

- `--mixer x` (standard X mixer; initial state is uniform superposition)
- `--mixer xy_step` (constraint-preserving XY mixer for **step×node one-hot partitions**)

For `xy_step`, pass:

```bash
  --mixer xy_step --n-nodes <N> --n-steps <K>
```

and ensure `N*K == ising.n`.

**Note:** The XY mixer preserves *one-hot per step* in the ideal circuit, but:
- noise can still create infeasible samples,
- other constraints (e.g., subtours) are not automatically enforced,
- decoding/feasibility checks are still required.

---

## 8) Outputs

### 8.1 Benchmark pipeline output

The pipeline writes a cumulative CSV to:

```
results/<group>/QuantumPipelineResults.csv
```

Typical columns:
- `instance`, `dimension`, `clusters`
- `solver`, `cost`, `lower_bound`, `normalized_cost`
- `valid`, `classical_time`, `quantum_time`, `tour`
- `error` (if an exception occurred)

Plots are generated into the same folder.


## 9) Solver suite (fair comparison)

The benchmark pipeline is designed to compare **multiple solvers** on the same instances.  
Depending on your repo version/configuration, this can include:

- Classical heuristics (e.g., local search, simulated annealing, GLNS)
- Dynamic programming baselines for clustered structure
- QUBO-based solvers (classical decoding + scoring)
- Gate-based QAOA solvers (different mixers / encodings)
- (Optional) quantum annealing baselines if included in the full project

No single solver is treated as “the default winner”; performance is instance-size dependent and feasibility is tracked explicitly where relevant.

---

## 10) IBM Quantum notes (practical)

To run IBM mode successfully:

- Ensure IBM credentials are configured such that `QiskitRuntimeService()` works without arguments.
- Prefer **Estimator-based energy evaluation** during optimization (as implemented), and run **Sampler only once** at the best parameters.
- Start with small instances: QAOA qubit count grows quickly (often `n = N*K`).

Hardware pitfalls to watch:
- **Transpilation/routing blow-up:** XY mixers require many 2-qubit gates → SWAP insertion can dominate.
- **Bit ordering:** Qiskit count keys are typically big-endian; decoding must match the chosen convention.
- **Coefficient scaling:** large coefficients produce large rotation angles → can hurt due to noise; use scaling.
- **Backend qubit limits:** choose a backend with enough qubits for your encoding *and* manageable queue time.

---

## 11) Known pitfalls / TODOs (important for reproducibility)

These are common failure modes when moving between local runs and IBM hardware:

1. **Hard-coded dataset and artifact paths**
   - `QuantumPipeline.py` hardcodes dataset and checks QAOA artifacts in directories that may not match the chosen dataset.
   - If QAOA solvers are enabled, align:
     - dataset path (`Dataset/...`)
     - Ising directory (`.../ising_scaled`)
     - meta directory (`.../problem_meta`)

2. **Dimension mismatches**
   - For step×node encodings, you must have:
     - `ising.n == n_nodes * n_steps`
   - Treat mismatches as fatal for fair comparisons (avoid silently decoding wrong bitstrings).

3. **Mixer constraints vs. feasibility definition**
   - XY mixer preserves only the one-hot constraints it is designed for.
   - GTSP feasibility may include additional constraints; you still need feasibility checks and (if desired) repair/postprocessing.

4. **Duplicate helper names in QAOA utilities**
   - If helper functions are defined twice in a module, the latter overwrites the former.
   - This can be harmless but is error-prone during refactoring; consider deduplicating.

5. **Version skew on IBM**
   - IBM runtime and Qiskit versions must be compatible; if you see deserialization/runtime errors, pin versions and retest locally first.

---

## 12) Citation

If you use this code in academic work, please cite our paper:

**Quantum Optimization for the Generalized Traveling Salesman Problem**  
Melinda Braun, Michael Ertl, Tommy Kiss, Sara Juarez Oropeza, LMU Munich.