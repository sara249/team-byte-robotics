import sys
from pathlib import Path
from typing import List

from InputParsing.InstanceParser import writeInstance
from Util.Dataclasses import GTSPInstance
from Util.Randomizer import Randomizer


def generateRandomGTSP(name: str) -> GTSPInstance:
    dimension = Randomizer.randInt(2, 20)
    numOfSets = Randomizer.randInt(2, min(20, dimension))

    gtsp_set_section: List[List[int]] = [[] for _ in range(numOfSets)]

    nodes_to_distribute = list(range(1, dimension + 1))

    # Ensure each set has at least one node
    for i in range(numOfSets):
        chosen = Randomizer.choice(nodes_to_distribute)
        gtsp_set_section[i].append(chosen)
        nodes_to_distribute.remove(chosen)

    # Distribute remaining nodes randomly
    for node in nodes_to_distribute:
        target_set = Randomizer.randInt(0, numOfSets - 1)
        gtsp_set_section[target_set].append(node)

    # --------------------------------------------------
    # Weight matrix (no zero edges, no self-loops)
    # --------------------------------------------------
    weightMatrix = [
        [Randomizer.randInt(1, 1000) for _ in range(dimension)]
        for _ in range(dimension)
    ]

    for i in range(dimension):
        weightMatrix[i][i] = sys.maxsize

    # --------------------------------------------------
    # Construct instance
    # --------------------------------------------------
    return GTSPInstance(
        name=name,
        problem_type="GTSP",
        comment="Randomly generated instance",
        dimension=dimension,
        gtsp_sets=numOfSets,
        edge_weight_type="EXPLICIT",
        edge_weight_format="FULL_MATRIX",
        edge_weights=weightMatrix,
        gtsp_set_section=gtsp_set_section,
        filepath=Path(),
    )

if __name__ == '__main__':
    Randomizer.setSeed(0)
    for i in range(100):
        writeInstance(generateRandomGTSP(str(i)),  Path(__file__).parent.parent.parent / "Dataset" / "RandomSampledSmall" / (str(i) + ".tmp"))