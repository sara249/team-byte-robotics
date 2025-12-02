# Survey on Heuristics for the Generalized Traveling Salesman Problem (GTSP)

Welcome to our project repository for a survey on heuristics for the **Generalized Traveling Salesman Problem (GTSP)**.

This project implements and compares several heuristic and exact approaches (e.g. random search–based heuristics, GLNS, a Gurobi-based MIP model, and local search methods) and provides a reproducible pipeline for running experiments on different GTSP instance sets.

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

## 3. Features

This repository currently includes:

* A **configurable experiment pipeline** (`src/RunPipeline.py`).
* 2 Datasets including **GTSPLIB** and randomly generated **RandomSampled** instances.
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
git clone git@gitlab.lrz.de:mobile-ifi/qcp/25ws/team-byte-robotics.git # with ssh 

# git clone https://gitlab.lrz.de/mobile-ifi/qcp/25ws/team-byte-robotics.git # with https

cd Team Byte-Robotics
```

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

3. Pass your API_KEY from WandB in:

  `.env`

---

## 6. Setup Julia for GLNS

Check the official PyJulia documentation for details:  
https://pyjulia.readthedocs.io/en/latest/installation.html

---

### 6.1 Install Julia

1. Install Julia from the official website:  
   https://julialang.org/

2. **Important:** Use the **Julia Long-Term Support (LTS)** version  
   → **v1.10.10**  
   Later versions will currently **not** work with our setup.

3. Your Python installation must be able to call the command-line program `julia`.  
   - If the installer does not add the Julia binary directory to your `PATH`, you must add it manually.  
   - **Important:** An alias is **not** sufficient – `julia` must be directly callable.

---

### 6.2 Install PyJulia

**In the command line (Python environment activated):**

```bash
pip install julia
````

**Then inside Python:**

```python
import julia
julia.install()
```

This will set up the connection between Python and Julia.

---

### 6.3 Install Julia packages required by PyJulia

Open the **Julia REPL** and run:

```julia
using Pkg
Pkg.add("PyCall")
```

This installs the `PyCall` package that PyJulia relies on.

---

### 6.4 Optional: Manual Python configuration for PyCall

If PyJulia / PyCall still does not work correctly, you can manually point Julia to the Python installation you want to use.

1. **Get the currently used Python installation (Windows / PowerShell):**

   ```powershell
   Get-Command python | Select-Object Source
   ```

2. **Open the Julia REPL** and set the Python path manually:

   ```julia
   ENV["PYTHON"] = raw"C:\Users\python.exe"
   ```

   (Adjust the path to your actual `python.exe`.)

3. **Install `PyCall` again:**

   ```julia
   using Pkg
   Pkg.add("PyCall")
   ```

4. **Force a rebuild of `PyCall`:**

   ```julia
   Pkg.build("PyCall")
   ```

5. **Optional: Check if `PyCall` uses the correct Python:**

   ```julia
   using PyCall
   println(PyCall.pyprogramname)
   println(PyCall.pyversion)
   ```

If these point to the expected Python installation, the setup is correct.

---

### 6.5 Using the `GLNS_dev` package

To use the local **GLNS_dev** package, open the **Julia REPL** and enter the package mode (`]`):

```julia
julia> ]
pkg> dev /path/to/GLNS_dev
```

Example:

```julia
pkg> dev C:/Users/QPC_Robotics/team-byte-robotics/src/Optimization/GLNS_dev
```

This tells Julia to use the development version of `GLNS_dev` from the given path.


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

After this, the Gurobi-based algorithm should work when activated in `config.yaml` and `src/AlgorithmMap.py`.

---

## 8. Contributions

## Contributions

This project is the result of a collaborative effort. The main technical contributions are:

- **Melinda Braun**  
  Implemented and maintained the components related to:
  - the **Generalized Large Neighborhood Search (GLNS)** integration,
  - the corresponding GTSP-specific adaptations and configuration.

- **Michael Ertl**  
  Implemented and maintained:
  - the **stochastic local search** heuristic,
  - the overall **pipeline setup**,
  - **instance parsing** and **random instance generation** utilities.

- **Tommy Kiss**  
  Implemented and maintained the components related to:
  - the **Gurobi-based GTSP model**,
  - the **Random Sampling** and **Random Search** heuristics.

- **Sara Juarez Oropeza**  
  Implemented and maintained:
  - the **Simulated Annealing** approach,
  - **fine-tuning** routines,
  - the **analysis pipeline** using the **Weights & Biases** framework.

---
