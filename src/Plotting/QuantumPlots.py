import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_normalized_costs(filename, location: Path):

    path = location / filename
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")

    df = pd.read_csv(path)

    # --------------------------------------------------
    # Define global instance order
    # --------------------------------------------------
    instance_order = (
        df[["instance", "lower_bound"]]
        .drop_duplicates()
        .sort_values("lower_bound")
        .reset_index(drop=True)
    )

    instance_to_x = {
        inst: idx
        for idx, inst in enumerate(instance_order["instance"])
    }

    # --------------------------------------------------
    # Prepare per-solver y arrays with NaNs
    # --------------------------------------------------
    solvers = sorted(df["solver"].unique())
    n_instances = len(instance_order)

    solver_curves = {
        solver: [float("nan")] * n_instances
        for solver in solvers
    }

    for _, row in df.iterrows():
        if not row.get("valid", False):
            continue
        if pd.isna(row.get("normalized_cost")):
            continue

        x = instance_to_x[row["instance"]]
        solver_curves[row["solver"]][x] = row["normalized_cost"]

    # --------------------------------------------------
    # Plot
    # --------------------------------------------------
    plt.figure(figsize=(8, 4))

    for solver, y in solver_curves.items():
        # --- line style logic ---
        if "Classical" in solver:
            linestyle = "--"
            marker = "s"   # square
        else:
            linestyle = "-"
            marker = "o"   # circle

        plt.plot(
            range(n_instances),
            y,
            marker=marker,
            linestyle=linestyle,
            label=solver,
        )

    plt.xlabel("Instance index (sorted by lower bound)")
    plt.ylabel("Cost / Lower Bound")
    plt.title("GTSP Solver Comparison (normalized)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    os.makedirs(location, exist_ok=True)
    plt.savefig(location / "normalized_costs.svg")
    plt.show()
