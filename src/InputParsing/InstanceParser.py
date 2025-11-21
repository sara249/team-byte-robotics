from pathlib import Path

from Util.Dataclasses import GTSPInstance


def readInstance(path: Path):
    with open(path, "r") as f:
        lines = [l.strip() for l in f if l.strip()]

    print(path)
    name = lines[0].split()[1]
    problem_type = lines[1].split()[1]
    comment = lines[2].split(" ",1)[1]
    dimension = int(lines[3].split()[1])
    gtsp_sets = int(lines[4].split()[1])
    edge_weight_type = lines[5].split()[1]
    edge_weight_format = lines[6].split()[1]

    # From line index 8 forward the edge section begins

    weightMatrix = []
    edge_idx = lines.index('EDGE_WEIGHT_SECTION')
    gtsp_idx = lines.index('GTSP_SET_SECTION:')
    middle_lines = lines[edge_idx + 1:gtsp_idx]

    flat_weights = []
    for l in middle_lines:
        flat_weights.extend(map(int, l.split()))

    for i in range(dimension):
        tmpList = []
        for j in range(dimension):
            tmpList.append(flat_weights[i*dimension + j])

        weightMatrix.append(tmpList)


    gtsp_set_section = []
    for l in lines[8 + dimension + 1: len(lines) - 1]:
        parts = l.split()
        if "-1" in parts:
            end = parts.index("-1")
            nodes = list(map(int, parts[1:end]))
            gtsp_set_section.append([node - 1 for node in nodes])

    return GTSPInstance(
        name=name,
        problem_type=problem_type,
        comment=comment,
        dimension=dimension,
        gtsp_sets=gtsp_sets,
        edge_weight_type=edge_weight_type,
        edge_weight_format=edge_weight_format,
        edge_weights=weightMatrix,
        gtsp_set_section=gtsp_set_section,
        filepath= path
    )

def writeInstance(instance: GTSPInstance, path: Path):
    with path.open("w") as f:
        f.write(f"NAME: {instance.name}\n")
        f.write(f"TYPE: {instance.problem_type}\n")
        f.write(f"COMMENT: {instance.comment}\n")
        f.write(f"DIMENSION: {instance.dimension}\n")
        f.write(f"GTSP_SETS: {instance.gtsp_sets}\n")
        f.write(f"EDGE_WEIGHT_TYPE: {instance.edge_weight_type}\n")
        f.write(f"EDGE_WEIGHT_FORMAT: {instance.edge_weight_format}\n")
        f.write("EDGE_WEIGHT_SECTION\n")
        for row in instance.edge_weights:
            f.write(" ".join(str(x) for x in row) + "\n")
        f.write("GTSP_SET_SECTION:\n")
        for idx, cluster in enumerate(instance.gtsp_set_section, start=1):
            nodes = " ".join(str(x+1) for x in cluster)
            f.write(f"{idx} {(nodes)} -1\n")
        f.write("EOF\n")


