import ast, json
from pathlib import Path

in_dir = Path("Dataset/RandomSampledSmall")      # anpassen
out_dir = Path("QAOA/Data/qubos_json")           # anpassen
out_dir.mkdir(parents=True, exist_ok=True)

for f in sorted(in_dir.glob("*.gtsp_qubo")):
    txt = f.read_text(encoding="utf-8", errors="ignore").strip()
    Q = ast.literal_eval(txt)
    out = out_dir / (f.stem + ".json")
    out.write_text(json.dumps({"Q": Q}), encoding="utf-8")
    print("Wrote", out)
