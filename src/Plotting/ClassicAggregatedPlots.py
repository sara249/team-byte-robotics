"""
ClassicAggregatedPlots.py

Creates aggregated RAAR (Relative Approximate Accuracy Ratio) boxplots comparing
solvers across different experiment configurations:
- preprocessed: True or False
- node ranges: 3-5 nodes or 3-20 nodes

Uses RandomSearch as random baseline and Gurobi as optimal baseline.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

# Mapping from solver names to display labels
SOLVER_ORDER = {
    "ClassicalRandomSearch": "Random",
    "ClassicalGurobiSolver": "Gurobi",
    "CQAOASolver": "CQAOA",
    "CQAOASolver_NN2C": "CQAOA_NN2C",
    "DirectGTSPQuboSolver": "QGTSP",
    "DirectGTSPQuboSolver_NN2C": "QGTSP_NN2C",
    "ClassicalGLNS": "GNS",
}

# Colors for each solver
COLOR_MAP = {
    "ClassicalRandomSearch": "#888888",
    "ClassicalGurobiSolver": "#2ECC71",
    "CQAOASolver": "#3498DB",
    "CQAOASolver_NN2C": "#85C1E9",
    "DirectGTSPQuboSolver": "#E74C3C",
    "DirectGTSPQuboSolver_NN2C": "#F1948A",
    "ClassicalGLNS": "#1ABC9C",
}

# Solvers to include in plots (excluding baselines)
SOLVERS_TO_PLOT = [
    "CQAOASolver",
    "CQAOASolver_NN2C",
    "DirectGTSPQuboSolver",
    "DirectGTSPQuboSolver_NN2C",
    "ClassicalGLNS",
]

# Display labels for solvers in plots
SOLVER_LABELS = {
    "CQAOASolver": "CQAOA",
    "CQAOASolver_NN2C": "CQAOA (NN2C)",
    "DirectGTSPQuboSolver": "QGTSP",
    "DirectGTSPQuboSolver_NN2C": "QGTSP (NN2C)",
    "ClassicalGLNS": "GNS",
}

# Color palette for boxplot
LABEL_PALETTE = {
    "CQAOA": "#3498DB",
    "CQAOA (NN2C)": "#85C1E9",
    "QGTSP": "#E74C3C",
    "QGTSP (NN2C)": "#F1948A",
    "GNS": "#1ABC9C",
}


def _raar(cost: float, rc: float, gc: float) -> float:
    """
    Compute normalized approximation ratio (RAAR).

    RAAR = (random_cost - solver_cost) / (random_cost - gurobi_cost)
    - 0 = random baseline quality
    - 1 = reference optimum quality

    Args:
        cost: Solver cost
        rc: Random baseline cost
        gc: Gurobi (optimal) baseline cost

    Returns:
        RAAR value between 0 and 1, or nan if invalid
    """
    if rc == gc:
        return np.nan
    return (rc - cost) / (rc - gc)


def _assign_config_label(eg: str, prep: bool, dim: int) -> str:
    """
    Assign a config label based on experiment_group, preprocessed flag, and dimension.

    Args:
        eg: experiment_group name
        prep: preprocessed flag (True/False)
        dim: dimension (number of nodes)

    Returns:
        Config label string
    """
    # Determine if it's preprocessed or not
    if prep:
        prep_label = "Preprocessed"
    else:
        prep_label = "Not Preprocessed"

    # Determine node range
    if dim <= 5:
        node_label = "3-5 Nodes"
    else:
        node_label = "3-20 Nodes"

    return f"{node_label} ({prep_label})"


def _compute_raar_for_config(
    df: pd.DataFrame,
    eg_filtered: pd.DataFrame,
    config_label: str,
) -> pd.DataFrame:
    """
    Compute RAAR for a specific configuration.

    This function computes RAAR by looking for baselines (Random and Gurobi)
    within the filtered experiment_group data. If baselines are not available
    for that config, it returns empty DataFrame.

    Args:
        df: Full dataframe
        eg_filtered: Data filtered by experiment_group
        config_label: Label for this configuration

    Returns:
        DataFrame with RAAR values for each solver
    """
    # Get solvers we want to plot (not baselines)
    solver_data = eg_filtered[eg_filtered["solver"].isin(SOLVERS_TO_PLOT)].copy()

    if solver_data.empty:
        return pd.DataFrame()

    # Get baseline solvers from the filtered data
    random_data = eg_filtered[eg_filtered["solver"] == "ClassicalRandomSearch"].copy()
    gurobi_data = eg_filtered[eg_filtered["solver"] == "ClassicalGurobiSolver"].copy()

    if random_data.empty or gurobi_data.empty:
        print(f"[_compute_raar_for_config] Missing baselines for {config_label}")
        return pd.DataFrame()

    # Create inst_stem for all dataframes
    solver_data = solver_data.copy()
    solver_data["inst_stem"] = solver_data["instance"].apply(lambda x: Path(x).stem)

    random_data = random_data.copy()
    random_data["inst_stem"] = random_data["instance"].apply(lambda x: Path(x).stem)

    gurobi_data = gurobi_data.copy()
    gurobi_data["inst_stem"] = gurobi_data["instance"].apply(lambda x: Path(x).stem)

    # Group by instance and compute mean costs
    random_costs = random_data.groupby("inst_stem")["cost"].mean().reset_index()
    random_costs = random_costs.rename(columns={"cost": "random_cost"})

    gurobi_costs = gurobi_data.groupby("inst_stem")["cost"].mean().reset_index()
    gurobi_costs = gurobi_costs.rename(columns={"cost": "gurobi_cost"})

    # Compute average cost per solver per instance
    avg_solver = (
        solver_data.groupby(["solver", "inst_stem"])["cost"]
        .mean()
        .reset_index()
    )

    results = []
    for solver in SOLVERS_TO_PLOT:
        sdf = avg_solver[avg_solver["solver"] == solver][["inst_stem", "cost"]].copy()
        sdf = sdf.merge(random_costs, on="inst_stem").merge(gurobi_costs, on="inst_stem")

        for _, row in sdf.iterrows():
            rc, gc = row["random_cost"], row["gurobi_cost"]
            if pd.isna(rc) or pd.isna(gc) or rc == gc:
                continue
            raar = _raar(row["cost"], rc, gc)
            results.append({
                "instance": row["inst_stem"],
                "solver": solver,
                "raar": raar,
                "config_label": config_label,
            })

    return pd.DataFrame(results)


def _plot_raar_boxplot(
    raar_df: pd.DataFrame,
    output_dir: Path,
    config_label: str,
) -> None:
    """
    Create a boxplot of RAAR for each solver for a given configuration.

    Args:
        raar_df: DataFrame with RAAR values
        output_dir: Directory to save plot
        config_label: Title for the plot
    """
    if raar_df.empty:
        print(f"[_plot_raar_boxplot] No data for {config_label}")
        return

    # Map solver names to labels
    raar_df = raar_df.copy()
    raar_df["solver_label"] = raar_df["solver"].map(SOLVER_LABELS)

    # Get solver order and filter to those present in data
    solver_order = [s for s in SOLVER_LABELS.values() if s in raar_df["solver_label"].values]

    if not solver_order:
        print(f"[_plot_raar_boxplot] No valid solvers in data for {config_label}")
        return

    # Create figure
    plt.figure(figsize=(8, 5))
    sns.boxplot(
        data=raar_df,
        x="solver_label",
        y="raar",
        order=solver_order,
        hue="solver_label",
        palette=LABEL_PALETTE,
        legend=False,
    )

    # Reference lines
    plt.axhline(1.0, color="green", linestyle="--", alpha=0.7, label="Optimal")
    plt.axhline(0.0, color="red", linestyle="--", alpha=0.7, label="Random")

    # Labels and title
    plt.ylabel("RAAR")
    plt.xlabel("")
    plt.xticks(rotation=30, ha="right")
    plt.title(config_label)
    plt.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(output_dir / "raar_boxplot.png", dpi=400)
    plt.close()
    print(f"Saved: {output_dir / 'raar_boxplot.png'}")


def plot_aggregated_raar(input_csv: str, output_dir: Path) -> None:
    """
    Create aggregated RAAR boxplots for all configurations.

    Creates separate boxplots for each combination of:
    - Preprocessed: True or False
    - Node ranges: 3-5 nodes or 3-20 nodes

    Args:
        input_csv: Path to input CSV file
        output_dir: Path to output directory for plots
    """
    os.makedirs(output_dir, exist_ok=True)

    # Load data
    df = pd.read_csv(input_csv)

    # Print data summary
    print(f"Loaded {len(df)} rows from {input_csv}")
    print(f"Unique experiment_groups: {df['experiment_group'].unique()}")
    print(f"preprocessed values: {df['preprocessed'].unique()}")

    # Define configurations to process
    # Each entry: (experiment_group, preprocessed_flag, dimension, config_label)
    configs = [
        (
            ["Subsample_3_5_Nodes"],
            False,
            5,
            "3-5 Nodes (Not Preprocessed)",
        ),
        (
            ["Preprocess_3_5_Nodes"],
            True,
            5,
            "3-5 Nodes (Preprocessed)",
        ),
        (
            ["Subsample_3_20_Nodes"],
            False,
            20,
            "3-20 Nodes (Not Preprocessed)",
        ),
        (
            ["Preprocess_3_20_Nodes"],
            True,
            20,
            "3-20 Nodes (Preprocessed)",
        ),
    ]

    # Process each configuration
    for experiment_groups, preprocessed, dimension, config_label in configs:
        # Create subdirectory for this config
        config_output = output_dir / config_label.replace(" ", "_").replace("(", "").replace(")", "")
        os.makedirs(config_output, exist_ok=True)

        # Filter by experiment_group
        eg_filtered_df = df[df["experiment_group"].isin(experiment_groups)].copy()

        if eg_filtered_df.empty:
            print(f"[plot_aggregated_raar] No data for config: {config_label}")
            continue

        print(f"[plot_aggregated_raar] Processing {config_label}: {len(eg_filtered_df)} rows")

        # Compute RAAR for this config
        raar_df = _compute_raar_for_config(df, eg_filtered_df, config_label)

        if raar_df.empty:
            print(f"[plot_aggregated_raar] No RAAR computed for {config_label}")
            continue

        # Create boxplot
        _plot_raar_boxplot(raar_df, config_output, config_label)


if __name__ == "__main__":
    # Default paths
    csv_path = (
        Path(__file__).parent.parent.parent
        / "results"
        / "merged_experiments_2004_test"
        / "all_experiments_merged_experiments_2004_test.csv"
    )
    output_dir = Path(__file__).parent.parent.parent / "PLOTS_CLASSIC_AGGREGATED"

    if csv_path.exists():
        plot_aggregated_raar(str(csv_path), output_dir)
        print(f"Plots saved to {output_dir}")
    else:
        print(f"CSV not found: {csv_path}")