import os
from pathlib import Path
import pandas as pd

def saveResults(results, location=None, filename="results.csv"):
    if location is None:
        location = Path(__file__).parent.parent.parent / "results"
    else:
        location = Path(location)

    # Full file path
    out_path = location / filename

    # Make sure all parent directories exist
    os.makedirs(out_path.parent, exist_ok=True)

    # Convert results to DataFrame
    df = pd.DataFrame([results])

    # Save CSV
    df.to_csv(out_path, index=False, header=not out_path.exists(), mode="a")

    #print(f"Results saved to: {out_path}")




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
