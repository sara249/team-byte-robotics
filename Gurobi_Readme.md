Welcome to out Project of a Survey on Heuristics for the Generalized Traveling Salesman Problem



# Project Generalized Traveling Salesman Problem
Short Summary of GTSP 


# Byte Robotics Use-Case
Why important for our usecase


# Getting Started

Create Environment with 
`command`
Activate Environment with
`command`
Install Requirements with
`command`
If you would like to run GLNS and Gurobi make sure to follow the steps below accordingly

Make sure to intialize Parameters in config.yaml and activate the Algorithms in src/AlgorithmMap.py

To Run the Pipline use the following command
`python src/RunPipeline.py`


# Setup Weights and Biases



# Setup Julia for GLNS



# Setup Gurobi 
Step 1: get license "WLS" with uni network/eduvpn from Gurobi Website
Step 2: download gurobi optimizer: [https://www.gurobi.com/downloads/gurobi-software/]
Step 3: use key 'grbgetkey .....' as command in bash
Step 4: save license file in directory (copy path!)
Step 5: run in bash:  % echo 'export GRB_LICENSE_FILE= *INSERT FILEPATH HERE* ' >> ~/.zshrc
source ~/.zshrc
Step 6: Test if path is correct with: `echo $GRB_LICENSE_FILE`
Step 7: make sure gurobipy is installed in env


# Contributions




# Survey on Heuristics for the Generalized Traveling Salesman Problem (GTSP)

Welcome to our project repository for a survey on heuristics for the **Generalized Traveling Salesman Problem (GTSP)**.

This project implements and compares several heuristic and exact approaches (e.g. random search–based heuristics, GLNS, and a Gurobi-based MIP model) and provides a reproducible pipeline for running experiments on different GTSP instance sets.

---

## 1. Generalized Traveling Salesman Problem (GTSP)

The **Generalized Traveling Salesman Problem (GTSP)** is a generalization of the classical Traveling Salesman Problem (TSP).

- The vertex set \(V\) is partitioned into **clusters**  
  \[
  \mathcal{C} = \{C_1, C_2, \dots, C_m\}, \quad C_i \subseteq V, \quad C_i \cap C_j = \emptyset \text{ for } i \neq j.
  \]
- The goal is to find a **minimum-cost tour** that:
  - starts at some node,
  - visits **exactly one node from each cluster**,
  - and returns to the starting node (depending on the variant).

GTSP arises naturally in many applications where we have **groups of locations** and need to choose exactly one representative from each group (e.g. neighborhoods, regions, task variants, alternative service points).

---

## 2. Byte Robotics Use Case

This project is motivated by a real-world use case at **Byte Robotics**.

In our setting:

- Each **cluster** corresponds conceptually to a set of feasible positions, stations, or task locations that are interchangeable from a high-level perspective.
- A GTSP tour represents a **route for a robot (or fleet of robots)** that:
  - selects one location per cluster,
  - and minimizes overall travel time or distance.

Evaluating different GTSP heuristics helps us understand:

- how quickly we can obtain **good (near-optimal) routes**, and  
- which algorithms scale best for **large industrial instances**.

---

## 3. Features

This repository currently includes:

- A **configurable experiment pipeline** (`src/RunPipeline.py`).
- 2 Datasets including **GTSPLIB** and randomly generated ***RandomSampled**.
- Several **GTSP solving approaches**, including:
  - Random sampling / random search–based heuristics,
  - A **Gurobi-based** MIP formulation (exact / anytime),
  - A **Stochastic Local Search** Algorithm,
  - An approach with **Simulated Annealing**,
  - Integration of **GLNS** (Generalized Large Neighborhood Search) via Julia.
- Optional **experiment tracking** with **Weights & Biases (W&B)**.
- Centralized configuration via `config.yaml` and an algorithm selection map in `src/AlgorithmMap.py`.

---

## 4. Getting Started

### 4.1 Clone the repository

```bash
git clone <REPO-URL>
cd <REPO-NAME>


python -m venv .venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows (PowerShell/CMD)


pip install -r requirements.txt
