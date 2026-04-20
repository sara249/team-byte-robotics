import fcntl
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

    lock_path = out_path.with_suffix(".lock")
    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if out_path.exists():
            existing_cols = pd.read_csv(out_path, nrows=0).columns.tolist()
            df = df.reindex(columns=existing_cols)
            df.to_csv(out_path, mode="a", header=False, index=False)
        else:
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
