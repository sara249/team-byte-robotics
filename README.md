# Survey on Heuristics for the Generalized Traveling Salesman Problem (GTSP)

Welcome to our project repository for a survey on heuristics for the **Generalized Traveling Salesman Problem (GTSP)**.

This project implements and compares several heuristic and exact approaches (e.g. random search–based heuristics, GLNS, a Gurobi-based MIP model, and local search methods) and provides a reproducible pipeline for running experiments on different GTSP instance sets.

---

## 1. Generalized Traveling Salesman Problem (GTSP)

The **Generalized Traveling Salesman Problem (GTSP)** is a generalization of the classical Traveling Salesman Problem (TSP).

* The vertex set (V) is partitioned into **clusters**
  [
  \mathcal{C} = {C_1, C_2, \dots, C_m}, \quad C_i \subseteq V, \quad C_i \cap C_j = \emptyset \text{ for } i \neq j.
  ]
* The goal is to find a **minimum-cost tour** that:

  * starts at some node,
  * visits **exactly one node from each cluster**,
  * and returns to the starting node (depending on the variant).

GTSP arises naturally in many applications where we have **groups of locations** and need to choose exactly one representative from each group (e.g. neighborhoods, regions, task variants, alternative service points).

---

## 2. Byte Robotics Use Case

This project is motivated by a real-world use case at **Byte Robotics**.

In our setting:

* Each **cluster** corresponds conceptually to a set of feasible positions, stations, or task locations that are interchangeable from a high-level perspective.
* A GTSP tour represents a **route for a robot (or fleet of robots)** that:

  * selects one location per cluster, and
  * minimizes overall travel time or distance.

Evaluating different GTSP heuristics helps us understand:

* how quickly we can obtain **good (near-optimal) routes**, and
* which algorithms scale best for **large industrial instances**.

---

## 3. Features

This repository currently includes:

* A **configurable experiment pipeline** (`src/RunPipeline.py`).
* 2 datasets including **GTSPLIB** and randomly generated **RandomSampled** instances.
* Several **GTSP solving approaches**, including:

  * Random sampling / random search–based heuristics,
  * A **Gurobi-based** MIP formulation (exact / anytime),
  * A **Stochastic Local Search** algorithm,
  * An approach with **Simulated Annealing**,
  * Integration of **GLNS** (Generalized Large Neighborhood Search) via Julia.
* Optional **experiment tracking** with **Weights & Biases (W&B)**.
* Centralized configuration via `config.yaml` and an algorithm selection map in `src/AlgorithmMap.py`.

---

## 4. Getting Started

### 4.1 Clone the repository

Clone the repository and move into the project folder:

```bash
git clone <REPO-URL>
cd <REPO-NAME>
```

Replace `<REPO-URL>` and `<REPO-NAME>` with your actual repository URL and folder name.

---

### 4.2 Create and activate the environment

Create the environment:

```bash
python -m venv .venv
```

Activate the environment:

```bash
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows
```

(If you use `conda`, you can of course create and activate a conda env instead.)

---

### 4.3 Install requirements

Install all required Python packages with:

```bash
pip install -r requirements.txt
```

---

### 4.4 Configure algorithms and parameters

* Initialize and adjust all parameters in:

  `config.yaml`

* Pass your API_KEY from WandB in:

  `.env`

* Activate or deactivate algorithms in:

  `src/AlgorithmMap.py`

Make sure the algorithms you want to run are enabled there.

---

### 4.5 Run the pipeline

To run the experimental pipeline, use:

```bash
python src/RunPipeline.py
```

This will use the configuration from `config.yaml` and the algorithms selected in `src/AlgorithmMap.py`.

---

## 5. Setup Weights and Biases (W&B)

If you would like to log experiments with **Weights & Biases**:

1. Install W&B:

   ```bash
   pip install wandb
   ```

2. Log in:

   ```bash
   wandb login
   ```

3. Configure W&B in `config.yaml`, for example:

   ```yaml
   wandb:
     enabled: true
     project: "gtsp-survey"
     entity: "your-wandb-username-or-team"
     run_name: "baseline-experiments"
   ```

If you do not want to use W&B, set `enabled: false` or disable logging in the config.

---

## 6. Setup Julia for GLNS

To run **GLNS** (Generalized Large Neighborhood Search) via Julia:

1. Install Julia from:
   [https://julialang.org/downloads/](https://julialang.org/downloads/)

2. Make sure the `julia` command is available in your terminal (`PATH` set correctly).

3. Instantiate the Julia environment for GLNS (adapt the path if needed):

   ```bash
   julia --project=julia_env -e "using Pkg; Pkg.instantiate()"
   ```

4. Configure GLNS in `config.yaml`, for example:

   ```yaml
   glns:
     enabled: true
     julia_cmd: "julia"
     # additional GLNS options if needed
   ```

When GLNS is enabled, the Python pipeline will call Julia to run GLNS on the selected instances.

---

## 7. Setup Gurobi

To run the **Gurobi-based** algorithms:

1. Get a license (**WLS** / academic license) from the Gurobi website.
   Make sure you are connected to your university network or VPN when requesting the license.

2. Download and install Gurobi Optimizer:
   [https://www.gurobi.com/downloads/gurobi-software/](https://www.gurobi.com/downloads/gurobi-software/)

3. Use the license key in the terminal (example):

   ```bash
   grbgetkey XXXXXXXXXX-XXXXXXXX-XXXXXXXX-XXXXXXXX
   ```

4. Gurobi will create a license file (e.g. `gurobi.lic`).
   Save the license file in a directory and copy its full path.

5. Set the environment variable `GRB_LICENSE_FILE` (example for `zsh`):

   ```bash
   echo 'export GRB_LICENSE_FILE=/full/path/to/gurobi.lic' >> ~/.zshrc
   source ~/.zshrc
   ```

6. Test if the path is correct with:

   ```bash
   echo $GRB_LICENSE_FILE
   ```

7. Make sure `gurobipy` is installed in your environment:

   ```bash
   pip install gurobipy
   ```

After this, the Gurobi-based algorithms should work when activated in `config.yaml` and `src/AlgorithmMap.py`.

---

## 8. Contributions

---
