import itertools
from copy import deepcopy
import os
from os.path import exists
from pathlib import Path
from Dataclasses import GTSPInstance, printInstanceToConsole
from src.InputParsing.InstanceParser import readInstance
from NN2_extended import writeInstance_Cluster1based, diagonal_to_zero
import random
from typing import List



def cluster_subsample_instances( instance: GTSPInstance, max_nodes: int, min_clusters: int = 2, max_clusters: int | None = None, seed: int | None = None,) -> List[GTSPInstance]:

    if seed is not None:
        random.seed(seed)

    clusters = instance.gtsp_set_section
    num_clusters = len(clusters)
    if max_clusters is None:
        max_clusters = num_clusters

    subsampled_instances = []

    for k in range(min_clusters, min(max_clusters, num_clusters) + 1):
        combinations = list(itertools.combinations(range(num_clusters), k))
        random.shuffle(combinations)
        for cluster_indices in combinations:
            selected_clusters = [clusters[i] for i in cluster_indices]
            selected_nodes = sorted(set(node for c in selected_clusters for node in c) )

            if len(selected_nodes) > max_nodes:
                continue
            node_mapping = {old: new for new, old in enumerate(selected_nodes)}
            new_edge_weights = [[instance.edge_weights[i][j] for j in selected_nodes]for i in selected_nodes]
            new_clusters = [[node_mapping[node] for node in cluster]for cluster in selected_clusters]
            new_instance = GTSPInstance(
                filepath=None,
                name=f"{instance.name}_nodes_{str(len(selected_nodes))}",
                problem_type=instance.problem_type,
                comment=f"Cluster-subsampled from {instance.name} (k={k})",
                dimension=len(selected_nodes),
                gtsp_sets=k,
                edge_weight_type   = "EXPLICIT",
                edge_weight_format = "FULL_MATRIX",
                edge_weights=new_edge_weights,
                gtsp_set_section=new_clusters,
            )

            subsampled_instances.append(new_instance)
            break  

    return subsampled_instances


if __name__ == "__main__":
    max_nodes = 100
    max_clusters = max_nodes - 1
    dataset_path = Path(__file__).parent.parent.parent / "Dataset/PreprocessInstances/GTSPLIB_originals/GTSPLIB Instances_14_100_Nodes"
    print("Pfad: ", dataset_path)
    gtsp_problems = [readInstance(path) for path in dataset_path.rglob("*.tmp") if readInstance(path) is not None]
    print("Reading erfolgreich: ", len(gtsp_problems))

    for i in range(5): 
            inst_temp = gtsp_problems[i]
            inst = diagonal_to_zero(inst_temp)
            min_clusters = inst.gtsp_sets // 2
            clustered = cluster_subsample_instances(inst, max_nodes, min_clusters, max_clusters, 0)
            for smallerGTSP in clustered:
                printInstanceToConsole(smallerGTSP)
                os.makedirs(Path(__file__).parent.parent.parent / "Dataset" / "Cluster_subsample_Instances"/ "3_100_Nodes", exist_ok=True)
                writeInstance_Cluster1based(smallerGTSP,  Path(__file__).parent.parent.parent / "Dataset" / "Cluster_subsample_Instances"/ "3_100_Nodes"/ (smallerGTSP.name + ".tmp"))
