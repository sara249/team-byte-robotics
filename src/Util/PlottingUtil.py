import os
import pandas as pd
import tempfile
from pathlib import Path

def saveResults(df, location=None, filename="results.csv"):
    location = Path(location) if location else Path(tempfile.gettempdir())
    location.mkdir(parents=True, exist_ok=True)
    path = location / filename
    df.to_csv(path, index=False)
    return path


def gather_results_by_tokens(
    base_folder="results",
    method_tokens=None,
    param_token=None,
    filename_prefix="merged",
    merged_plots_dir = "MERGED_PLOTS"
):
    """
    method_tokens: list[str]
        e.g. ['preprocess'] or ['cluster', 'subsampling']
    param_token: str
        e.g. '3_5'
    """
    if not method_tokens or not param_token:
        raise ValueError("method_tokens and param_token must be provided")

    dfs = []

    for folder in os.listdir(base_folder):
        folder_path = Path(base_folder) / folder
        if not folder_path.is_dir():
            continue

        folder_lower = folder.lower()

        # must be experiment / experiments
        if "experiment" not in folder_lower:
            continue

        # must contain all method tokens
        if not all(tok.lower() in folder_lower for tok in method_tokens):
            continue

        # must contain parameter token
        if param_token.lower() not in folder_lower:
            continue

        # collect CSVs
        for file in folder_path.iterdir():
            if file.suffix.lower() == ".csv":
                try:
                    df = pd.read_csv(file)
                    df["ExperimentFolder"] = folder
                    df["Method"] = "_".join(method_tokens)
                    df["Param"] = param_token
                    dfs.append(df)
                except Exception as e:
                    print(f"⚠️ Failed to read {file}: {e}")

    if not dfs:
        print(f"⚠️ No results found for {method_tokens} {param_token}")
        return None

    merged_df = pd.concat(dfs, ignore_index=True)

    safe_name = "_".join(method_tokens) + "_" + param_token
    output_name = Path(f"{filename_prefix}_{safe_name}.csv")    

    saveResults(merged_df, location=merged_plots_dir, filename=output_name)
    return Path(f"{output_name}")
