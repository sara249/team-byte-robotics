import sys
from pathlib import Path
from typing import List

from InputParsing.InstanceParser import writeInstance
from Util.Dataclasses import GTSPInstance
from Util.Randomizer import Randomizer


def generateRandomGTSP(name: str) -> GTSPInstance:
    maxdimension = 20
    dimension = Randomizer.randInt(3, maxdimension)

    minRatio = 0.25  # for dimension = 5 => 0.7 else for dimension = 20 => 0.25
    minNumOfSets = max(2, int(dimension * minRatio))
    maxNumOfSets = Randomizer.randInt(minNumOfSets, dimension - 1)
    numOfSets = Randomizer.randInt(minNumOfSets, maxNumOfSets)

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

    weightMatrix = [
        [Randomizer.randInt(0, 1000) for _ in range(dimension)]
        for _ in range(dimension)
    ]

    for i in range(dimension):
        weightMatrix[i][i] = sys.maxsize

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
    for i in range(10):
        writeInstance(generateRandomGTSP(str(i)),  Path(__file__).parent.parent.parent / "Dataset" / "Annealing_instances" / (str(i) + ".tmp"))