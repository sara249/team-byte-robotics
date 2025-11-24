from pathlib import Path
from typing import List
import re
from Util.Dataclasses import GTSPInstance

def parseHeader(lines: List) -> dict:
    header = {}
    for line in lines:
        if ":" not in line:
            continue
        key, _, rest = line.partition(":")
        key = key.strip().upper()
        val = rest.strip()
        header[key] = val

        # stop once we hit the first section marker
        if line.lstrip().startswith(
            ("NODE_COORD_SECTION", "EDGE_WEIGHT_SECTION", "GTSP_SET_SECTION")
        ):
            break
    return header



def parseMatrix(lines, dimension):
    weightMatrix = []
    edge_idx = lines.index('EDGE_WEIGHT_SECTION')
    nextIdx = lines.index('GTSP_SET_SECTION:')
    for idx, line in enumerate(lines[edge_idx+1:]):
        if not re.match(r"^\s*\d", line):
            nextIdx = edge_idx + idx +1
            break

    middle_lines = lines[edge_idx + 1:nextIdx]

    flat_weights = []
    for l in middle_lines:
        flat_weights.extend(map(int, l.split()))

    for i in range(dimension):
        tmpList = []
        for j in range(dimension):
            tmpList.append(flat_weights[i * dimension + j])

        weightMatrix.append(tmpList)
    return weightMatrix


def parseClusters(lines):
    gtsp_set_section = []
    gtsp_idx = lines.index('GTSP_SET_SECTION:')
    for l in lines[gtsp_idx: len(lines) - 1]:
        parts = l.split()
        if "-1" in parts:
            end = parts.index("-1")
            nodes = list(map(int, parts[1:end]))
            gtsp_set_section.append([node - 1 for node in nodes])
    return gtsp_set_section


def readInstanceAlternative(path: Path) -> GTSPInstance | None:
    #print(path)
    with path.open("r") as f:
        lines = [l.strip() for l in f if l.strip()]

    header = parseHeader(lines)

    if not ("EXPLICIT" in header.get("EDGE_WEIGHT_TYPE", "").upper() and "FULL_MATRIX" in header.get("EDGE_WEIGHT_FORMAT", "")):

        #unsupported
        return None

    matrix = parseMatrix(lines, int(header["DIMENSION"]))
    clusters = parseClusters(lines)

    return GTSPInstance(
        name      = header.get("NAME", ""),
        problem_type = header.get("TYPE", ""),
        comment   = header.get("COMMENT", ""),
        dimension = int(header["DIMENSION"]),
        gtsp_sets = int(header["GTSP_SETS"]),
        edge_weight_type   = header.get("EDGE_WEIGHT_TYPE", "EUC_2D"),
        edge_weight_format = header.get("EDGE_WEIGHT_FORMAT", "FULL_MATRIX"),
        edge_weights       = matrix,
        gtsp_set_section   = clusters,
        filepath           = path
    )

def readInstance(path: Path):
    with open(path, "r") as f:
        lines = [l.strip() for l in f if l.strip()]

    #print(path)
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
            tmpList.append(flat_weights[i * dimension + j])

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
            nodes = " ".join(str(x) for x in cluster)
            f.write(f"{idx} {(nodes)} -1\n")
        f.write("EOF\n")

#path = Path("/home/michael/PycharmProjects/QCP_Byte_Robotics/Dataset/GTSP_symmetric/6fri26.gtsp/TSP_to_GTSP.tmp")
#iA =  readInstance(path)
#iB = readInstanceAlternative(path)
#print(iA)
#print(iB)
if __name__ == "__main__":
    gtsp_problems = [readInstanceAlternative(path) for path in Path("/home/michael/PycharmProjects/QCP_Byte_Robotics/Dataset/").rglob("*.tmp") if
                     readInstanceAlternative(path) is not None]
