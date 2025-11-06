from dataclasses import dataclass
from typing import List

# See https://www.cs.rhul.ac.uk/home/zvero/GTSPLIB/ for instance format
# Instances are named using the following convention: "Xname", where "X" is the number of clusters and "name" is the name of the original TSPLIB instance.
@dataclass
class GTSPInstance:
    name: str
    problem_type: str
    comment: str
    dimension: int
    gtsp_sets: int
    edge_weight_type: str
    edge_weight_format: str
    edge_weights: List[List[int]]
    gtsp_set_section: List[List[int]]