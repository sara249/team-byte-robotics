import ast, json
from pathlib import Path


# set path to convert gtsp_qubo files to json files
in_dir = Path("Dataset/Cluster_subsample_Instances/3_20_Nodes")     
out_dir = Path("src/Solver/QAOA/Data_subsample_3_20/qubos_json")          
out_dir.mkdir(parents=True, exist_ok=True)

for f in sorted(in_dir.glob("*.gtsp_qubo")):
    txt = f.read_text(encoding="utf-8", errors="ignore").strip()
    Q = ast.literal_eval(txt)
    out = out_dir / (f.stem + ".json")
    out.write_text(json.dumps({"Q": Q}), encoding="utf-8")
    print("Wrote", out)
