from pathlib import Path

from src.Util.Dataclasses import GTSPInstance


def readInstance(path: Path):
    with open(path, "r") as f:
        lines = [l.strip() for l in f if l.strip()]

    name = lines[0].split()[1]
    problem_type = lines[1].split()[1]
    comment = lines[2].split(" ",1)[1]
    dimension = int(lines[3].split()[1])
    gtsp_sets = int(lines[4].split()[1])
    edge_weight_type = lines[5].split()[1]
    edge_weight_format = lines[6].split()[1]

    # From line index 8 forward the edge section begins
    edge_weights = [list(map(int, l.split())) for l in lines[8:dimension]]
    gtsp_set_section = []
    for l in lines[8 + dimension + 1: len(lines) - 1]:
        parts = l.split()
        if "-1" in parts:
            end = parts.index("-1")
            gtsp_set_section.append(list(map(int, parts[1:end])))

    return GTSPInstance(
        name=name,
        problem_type=problem_type,
        comment=comment,
        dimension=dimension,
        gtsp_sets=gtsp_sets,
        edge_weight_type=edge_weight_type,
        edge_weight_format=edge_weight_format,
        edge_weights=edge_weights,
        gtsp_set_section=gtsp_set_section
    )



