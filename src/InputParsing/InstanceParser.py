import math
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


def parseMatrixLowerDiagRow(lines: List[str], dimension: int) -> List[List[int]]:
    edge_idx = lines.index('EDGE_WEIGHT_SECTION')
    nextIdx = len(lines)
    for idx, line in enumerate(lines[edge_idx + 1:], start=edge_idx + 1):
        if not re.match(r"^\s*[-\d]", line):  # no longer a line of numbers
            nextIdx = idx
            break
    middle_lines = lines[edge_idx + 1:nextIdx]
    flat_weights: List[int] = []
    for l in middle_lines:
        flat_weights.extend(map(int, l.split()))

    matrix: List[List[int]] = [[0] * dimension for _ in range(dimension)]
    k = 0
    for i in range(dimension):
        for j in range(i + 1):
            val = flat_weights[k]
            k += 1
            matrix[i][j] = val
            matrix[j][i] = val

    return matrix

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

def coordsToList(lines:List, dimension: int):
    idx = lines.index("NODE_COORD_SECTION")
    coords: List[tuple[float, float]] = []
    for line in lines[idx + 1: idx + 1 + dimension]:
        parts = line.split()
        # id lat lon
        if len(parts) < 3:
            continue
        lat = float(parts[1])
        lon = float(parts[2])
        coords.append((lat, lon))
    return coords

def coordsToMatrix(coords: List[tuple[float, float]]):
    def _deg2rad(x: float) -> float:
        deg = int(x)
        minutes = x - deg
        return math.pi * (deg + 5.0 * minutes / 3.0) / 180.0

    # convert to radians
    rad_coords = [(_deg2rad(lat), _deg2rad(lon)) for lat, lon in coords]
    n = len(rad_coords)
    RRR = 6378.388

    matrix: List[List[int]] = [[0] * n for _ in range(n)]
    for i in range(n):
        lat_i, lon_i = rad_coords[i]
        for j in range(i + 1, n):
            lat_j, lon_j = rad_coords[j]
            q1 = math.cos(lon_i - lon_j)
            q2 = math.cos(lat_i - lat_j)
            q3 = math.cos(lat_i + lat_j)
            dij = int(RRR * math.acos(0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)) + 1.0)
            matrix[i][j] = dij
            matrix[j][i] = dij
    return matrix

def coordsToMatrix_ATT(coords: List[tuple[float, float]]):
    n = len(coords)
    matrix = [[0]*n for _ in range(n)]
    for i in range(n):
        x1, y1 = coords[i]
        for j in range(i+1, n):
            x2, y2 = coords[j]
            rij = math.sqrt(((x1 - x2)**2 + (y1 - y2)**2) / 10.0)
            tij = int(round(rij))
            matrix[i][j] = tij
            matrix[j][i] = tij

    return matrix


def parseMatrixUpperRow(lines: List[str], dimension: int) -> List[List[int]]:
    edge_idx = lines.index('EDGE_WEIGHT_SECTION')
    nextIdx = len(lines)
    for idx, line in enumerate(lines[edge_idx + 1:], start=edge_idx + 1):
        if not re.match(r"^\s*[-\d]", line):
            nextIdx = idx
            break

    middle_lines = lines[edge_idx + 1:nextIdx]

    flat_weights: List[int] = []
    for l in middle_lines:
        flat_weights.extend(map(int, l.split()))

    matrix: List[List[int]] = [[0] * dimension for _ in range(dimension)]
    k = 0
    for i in range(dimension - 1):
        for j in range(i + 1, dimension):
            val = flat_weights[k]
            k += 1
            matrix[i][j] = val
            matrix[j][i] = val

    return matrix


def coordsToMatrix_EUC2D(coords: List[tuple[float, float]]):
    n = len(coords)
    matrix: List[List[int]] = [[0] * n for _ in range(n)]

    for i in range(n):
        x1, y1 = coords[i]
        for j in range(i + 1, n):
            x2, y2 = coords[j]
            rij = math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
            dij = int(rij + 0.5)
            matrix[i][j] = dij
            matrix[j][i] = dij

    return matrix

def readInstanceAlternative(path: Path) -> GTSPInstance | None:
    #print(path)
    with path.open("r") as f:
        lines = [l.strip() for l in f if l.strip()]

    header = parseHeader(lines)
    edge_type = header.get("EDGE_WEIGHT_TYPE", "")
    edge_format = header.get("EDGE_WEIGHT_FORMAT", "")
    dim = int(header["DIMENSION"])

    if "EXPLICIT" in edge_type and "FULL_MATRIX" in edge_format:
        matrix = parseMatrix(lines, dim)

    elif "EXPLICIT" in edge_type and "LOWER_DIAG_ROW" in edge_format:
        matrix = parseMatrixLowerDiagRow(lines, dim)

    elif "EXPLICIT" in edge_type and "UPPER_ROW" in edge_format:
        matrix = parseMatrixUpperRow(lines, dim)

    elif "GEO" in edge_type:
        matrix = coordsToMatrix(coordsToList(lines, dim))

    elif "ATT" in edge_type:
        matrix = coordsToMatrix_ATT(coordsToList(lines, dim))

    elif "EUC_2D" in edge_type:
        matrix = coordsToMatrix_EUC2D(coordsToList(lines, dim))

    else:
        print("FAILED TO READ: ", path)
        return None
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
    paths = sorted(Path("/home/michael/PycharmProjects/QCP_Byte_Robotics/Dataset/").rglob("*.tmp"))
    gtsp_problems = []

    for p in paths:
        inst = readInstanceAlternative(p)