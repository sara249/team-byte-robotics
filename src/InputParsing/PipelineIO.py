import os
from pathlib import Path
import pandas as pd

def saveResults(result_row, location=None, filename="results.csv"):
    if location is None:
        location = Path(__file__).parent.parent.parent / "results"
    else:
        location = Path(location)

    out_path = location / filename
    os.makedirs(out_path.parent, exist_ok=True)

    df = pd.DataFrame([result_row])

    if out_path.exists():
        # Read existing CSV header
        existing_cols = pd.read_csv(out_path, nrows=0).columns.tolist()

        # Auto-align to existing structure
        df = df.reindex(columns=existing_cols)

        df.to_csv(out_path, mode="a", header=False, index=False)
    else:
        # First write defines structure
        df.to_csv(out_path, mode="w", header=True, index=False)




def readResults(filename, location=None):
    if location is None:
        location = Path(__file__).parent.parent.parent / "results"

    path = location / filename
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")

    df = pd.read_csv(path)
    if "dimension" in df.columns:
        df["dimension"] = df["dimension"].astype("Int64")

    if "clusters" in df.columns:
        df["clusters"] = df["clusters"].astype("Int64")

    for col in ("cost", "lower_bound", "normalized_cost"):
        if col in df.columns:
            df[col] = df[col].astype(float)

    if "valid" in df.columns:
        df["valid"] = df["valid"].astype("boolean")

    return df.to_dict(orient="records")
