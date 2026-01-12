import math
from pathlib import Path
import sys

from InputParsing.InstanceParser import writeInstance
from Util.Dataclasses import GTSPInstance
from Util.Randomizer import Randomizer


def generateRandomGTSP(name:str) -> GTSPInstance:
    dimension = Randomizer.randInt(10, 20)
    setSize = Randomizer.randInt(2, int(dimension/2))
    numOfSets = int(math.ceil(dimension / setSize))

    gtsp_set_section = [[] for i in range(numOfSets)]
    nodesToDistribute = list(i +1 for i in range(dimension))
    for i in range(numOfSets):
        chosen = Randomizer.choice(nodesToDistribute)
        gtsp_set_section[i].append(chosen)
        nodesToDistribute.remove(chosen)

    for node in nodesToDistribute:
        gtsp_set_section[Randomizer.choice(list(range(numOfSets)))].insert(0, node)

    weightMatrix = [[Randomizer.randInt(0, 1000) for _ in range(dimension)] for _ in range(dimension)]
    for i in range(dimension):
        weightMatrix[i][i] = sys.maxsize

    filepath = Path('')
    return GTSPInstance(
        name=name,
        problem_type="GTSP",
        comment="Randomly generated instance",
        dimension=dimension,
        gtsp_sets=numOfSets,
        edge_weight_type = "EXPLICIT",
        edge_weight_format = "FULL_MATRIX",
        edge_weights=weightMatrix,
        gtsp_set_section=gtsp_set_section,
        filepath=filepath
    )

if __name__ == '__main__':
    Randomizer.setSeed(0)
    for i in range(100):
        writeInstance(generateRandomGTSP(str(i)),  Path(__file__).parent.parent.parent / "Dataset" / "RandomSampledSmall" / (str(i) + ".tmp"))