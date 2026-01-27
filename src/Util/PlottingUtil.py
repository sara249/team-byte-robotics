import os
import re
import tempfile
import pandas as pd

from InputParsing.PipelineIO import saveResults



def saveResults(df, location=None, filename="results.csv"):
    if location is None:
        location = tempfile.gettempdir()
    os.makedirs(location, exist_ok=True)
    path = os.path.join(location, filename)
    df.to_csv(path, index=False)
    return path


def gather_results_by_keyword(
    base_folder="results",
    keyword=None,
    filename_prefix="merged"
):
    """
    Collect all CSVs from experiment folders whose name contains `keyword`.

    Example keyword:
        'PreprocessInstances_3_20'
        'ClusterSubsampling_3_5'
    """
    if keyword is None:
        raise ValueError("keyword must be provided")

    dfs = []

    for folder in os.listdir(base_folder):
        folder_path = os.path.join(base_folder, folder)
        if not os.path.isdir(folder_path):
            continue

        if not folder.lower().startswith("experiment"):
            continue

        if keyword.lower() not in folder.lower():
            continue

        # Expect exactly one CSV per experiment folder
        for file in os.listdir(folder_path):
            if file.lower().endswith(".csv"):
                csv_path = os.path.join(folder_path, file)
                try:
                    df = pd.read_csv(csv_path)
                    df["ExperimentFolder"] = folder
                    df["Keyword"] = keyword
                    dfs.append(df)
                except Exception as e:
                    print(f"⚠️ Failed to read {csv_path}: {e}")

    if not dfs:
        print(f"⚠️ No CSVs found for keyword: {keyword}")
        return None

    merged_df = pd.concat(dfs, ignore_index=True)

    safe_name = keyword.replace(" ", "_")
    output_name = f"{filename_prefix}_{safe_name}.csv"

    return saveResults(merged_df, filename=output_name)