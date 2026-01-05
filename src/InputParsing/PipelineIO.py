import os
from pathlib import Path
import pandas as pd

def saveResults(results, filename="results.csv"):
    out_dir = Path(__file__).parent.parent.parent / "results"
    os.makedirs(out_dir, exist_ok=True)
    out_path = out_dir / filename

    # Create DataFrame directly from list of dicts
    df = pd.DataFrame(results)

    # Ensure error column always exists
    if "error" not in df.columns:
        df["error"] = None

    df.to_csv(out_path, index=False)

    print(f"Results saved to: {out_path}")




def readResults(filename):
    path = Path(__file__).parent.parent.parent / "results" / filename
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
