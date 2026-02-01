import sys
from pathlib import Path
from typing import List

from InputParsing.InstanceParser import writeInstance
from Util.Dataclasses import GTSPInstance
from Util.Randomizer import Randomizer


from pathlib import Path
from typing import List
import numpy as np

# Import your dataclass
from Util.Dataclasses import GTSPInstance  # adjust import if your project layout differs


def make_big_few_clusters_instance(
    total_nodes: int = 4096,
    n_clusters: int = 20,
    seed: int = 7,
    # Geometry knobs:
    cluster_radius: float = 10.0,     # how spread nodes are *within* a cluster (small => many near-equivalent choices)
    ring_radius: float = 10_000.0,    # distance of cluster centers from origin (large => inter-cluster edges dominate)
    # Distance knobs:
    dist_scale: float = 1.0,          # multiply Euclidean distances
    dist_bias: int = 1,               # add to every off-diagonal distance to avoid zeros
) -> GTSPInstance:
    """
    Returns one *large* GTSP instance (thousands of nodes) but only a few clusters (default 8).
    Memory-efficient: edge_weights is a NumPy int32 matrix (works with instance.edge_weights[u][v] indexing).

    Design rationale (to support your 'quantum cluster order + DynProg' point):
      - Many nodes per cluster => huge original graph (thousands of nodes)
      - Clusters well-separated => 'cluster order' is the dominant structure
      - Within-cluster variability is small => DynProg picks best representative node per cluster for a fixed cluster order
    """

    if n_clusters < 2:
        raise ValueError("n_clusters must be >= 2")
    if total_nodes < n_clusters:
        raise ValueError("total_nodes must be >= n_clusters")

    rng = np.random.default_rng(seed)

    # Split nodes across clusters as evenly as possible
    base = total_nodes // n_clusters
    rem = total_nodes % n_clusters
    sizes = [base + (1 if k < rem else 0) for k in range(n_clusters)]
    assert sum(sizes) == total_nodes

    # Place cluster centers on a big ring (well-separated)
    angles = np.linspace(0.0, 2.0 * np.pi, n_clusters, endpoint=False)
    centers = np.stack([ring_radius * np.cos(angles), ring_radius * np.sin(angles)], axis=1)  # (K,2)

    # Sample points around each center in a tight ball
    coords = np.empty((total_nodes, 2), dtype=np.float64)
    gtsp_set_section: List[List[int]] = []
    idx0 = 0
    for c in range(n_clusters):
        m = sizes[c]
        # Gaussian blob around center (tight => many near-equal options)
        blob = rng.normal(loc=0.0, scale=cluster_radius, size=(m, 2))
        coords[idx0:idx0 + m] = centers[c] + blob
        gtsp_set_section.append(list(range(idx0, idx0 + m)))
        idx0 += m

    # Compute full distance matrix in a vectorized way
    # D[i,j] = round(scale * ||xi-xj||) + bias, with diagonal = 0
    # This guarantees: off-diagonal >= dist_bias (so never 0), diagonal = 0.
    diffs_x = coords[:, 0][:, None] - coords[:, 0][None, :]
    diffs_y = coords[:, 1][:, None] - coords[:, 1][None, :]
    dist = np.sqrt(diffs_x * diffs_x + diffs_y * diffs_y)  # float64
    D = np.rint(dist_scale * dist).astype(np.int32)
    np.fill_diagonal(D, 0)
    if dist_bias != 0:
        # add bias only off-diagonal
        D = D + dist_bias
        np.fill_diagonal(D, 0)

    # Safety: ensure no off-diagonal zeros (your validateSolution treats 0 as 'edge does not exist')
    if (D[np.triu_indices(total_nodes, k=1)] == 0).any():
        raise RuntimeError("Generated a zero off-diagonal edge weight; increase dist_bias or dist_scale.")

    instance = GTSPInstance(
        name=f"GEN_K{n_clusters}_N{total_nodes}_seed{seed}",
        problem_type="GTSP",
        comment=(
            "Generated large-N few-cluster instance: tight intra-cluster blobs + far-separated cluster centers. "
            "Intended to highlight 'cluster order + DynProg refinement' behavior."
        ),
        dimension=total_nodes,
        gtsp_sets=n_clusters,
        edge_weight_type="EXPLICIT",
        edge_weight_format="FULL_MATRIX",
        edge_weights=D,  # NumPy matrix: memory-friendly and supports edge_weights[u][v]
        gtsp_set_section=gtsp_set_section,
        filepath=Path("<generated>"),
    )
    writeInstance(instance, (Path(__file__).parent.parent.parent / "Dataset" /"UltraLarge" / instance.name))
    return instance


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
        make_big_few_clusters_instance()