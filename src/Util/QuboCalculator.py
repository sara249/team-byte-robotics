from pathlib import Path

import numpy as np

from InputParsing.InstanceParser import readInstance
from QuantumOptimization.GTSPQuboMatrix import build_gtsp_qubo


from pathlib import Path
import numpy as np


def save_qubo(qubo, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    qubo_arr = np.asarray(qubo)

    s = np.array2string(
        qubo_arr,
        separator=", ",
        max_line_width=1_000_000,
        threshold=qubo_arr.size,
    )

    path.write_text(s)


if __name__=="__main__":
    dataset_path = Path(__file__).parent.parent.parent / "Dataset" / "Cluster_subsample_Instances" / "3_20_Nodes"
    gtsp_problems = [
        readInstance(path)
        for path in dataset_path.rglob("*.tmp")
        if readInstance(path) is not None
    ]

    for problem in gtsp_problems:
        save_qubo(build_gtsp_qubo(problem), Path(__file__).parent.parent.parent / "Dataset" / "Cluster_subsample_Instances" / "3_20_Nodes" / str(problem.name + ".gtsp_qubo"))