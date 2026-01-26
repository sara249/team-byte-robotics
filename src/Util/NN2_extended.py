from pathlib import Path
from Util.Dataclasses import GTSPInstance, printInstanceToConsole
from typing import List, Any
from src.InputParsing.InstanceParser import readInstance

from itertools import permutations
import itertools
import ast


def nn2c_extended_reduction_InOut(gtsp_sets, weight_matrix):
    if not check_zero_based(gtsp_sets):
        return {
            "reduced_sets": 0,
            "kept_nodes": 0,
            "reduction_rate": 0
        }
    num_clusters = len(gtsp_sets)
    num_nodes = len(weight_matrix)

    kept_nodes = set()

    for i, cluster in enumerate(gtsp_sets):

        # ---------- Best Input ----------
        best_in_score = float('inf')
        best_in_candidates = [] #

        for v in cluster:
            score = 0
            for j, other_cluster in enumerate(gtsp_sets):
                if i == j:
                    continue
                score += min(weight_matrix[u][v] for u in other_cluster)

            if score < best_in_score:
                best_in_score = score
                best_in_candidates = [v] 
            elif score == best_in_score: 
                best_in_candidates.append(v) 
        if len(best_in_candidates) == 1:
            best_in_node = best_in_candidates[0]
        else:
            best_in_node = select_InOut_representative(best_in_candidates, cluster, gtsp_sets, weight_matrix, mode="in") #

        # ---------- Best Output ----------
        best_out_score = float('inf')
        best_out_candidates = [] 

        for v in cluster:
            score = 0
            for j, other_cluster in enumerate(gtsp_sets):
                if i == j:
                    continue
                score += min(weight_matrix[v][u] for u in other_cluster)

            if score < best_out_score:
                best_out_score = score
                best_out_candidates = [v]
            elif score == best_out_score:
                best_out_candidates.append(v)
        if len(best_out_candidates) == 1:
            best_out_node = best_out_candidates[0]
        else:
            best_out_node = select_InOut_representative(best_out_candidates, cluster, gtsp_sets, weight_matrix, mode="out")

        kept_nodes.add(best_in_node)
        kept_nodes.add(best_out_node)

    reduced_sets = [
        [v for v in cluster if v in kept_nodes]
        for cluster in gtsp_sets
    ]
    #print("reduced_sets :", reduced_sets)
    #print("kept_nodes :", len(kept_nodes))
    return reduced_sets


    
def select_InOut_representative(candidates, cluster, gtsp_sets, weight_matrix, mode="in" ):
    best_node = None
    best_score = float("inf")

    for v in candidates:
        total = 0
        count = 0

        for other_cluster in gtsp_sets:
            if v in other_cluster:
                continue
            if mode == "in":
                for u in other_cluster:
                    total += weight_matrix[v][u]
                    count += 1
            else:
                for u in other_cluster:
                    total += weight_matrix[u][v]
                    count += 1

        score = total

        if score < best_score:
            best_score = score
            best_node = v
        elif score == best_score:
            if cluster.index(v) < cluster.index(best_node):
                best_node = v
    return best_node


def check_zero_based(gtsp_sets: List[List[int]]) -> bool:
    for sublist in gtsp_sets:
        if 0 in sublist:
            return True
    print("Error: gtsp_sets is not 0-based! Node 0 is missing.")
    return False


def build_reduced_gtsp(original_gtsp: GTSPInstance, reduced_sets, edge_weights, instance_name="Reduced_"):

    mapping = {}
    new_gtsp_sets = []

    for c_idx, cluster in enumerate(reduced_sets):
        new_cluster = []
        mapping[c_idx] = {}
        for r_idx, node in enumerate(cluster):
            new_cluster.append(node)          
            mapping[c_idx][r_idx] = node      
        new_gtsp_sets.append(new_cluster)

    all_nodes = sorted({v for cluster in reduced_sets for v in cluster})
    node_index_map = {old_idx: new_idx for new_idx, old_idx in enumerate(all_nodes)}

    reduced_edge_weights = []
    for old_i in all_nodes:
        row = []
        for old_j in all_nodes:
            row.append(edge_weights[old_i][old_j])
        reduced_edge_weights.append(row)

    new_gtsp_instance = GTSPInstance (
        name      = (original_gtsp.name),  #(str(len(all_nodes)) + "_" + instance_name + original_gtsp.name),
        problem_type = "GTSP",
        comment   = ("Mapping: "+ str(mapping)),
        dimension = len(all_nodes),
        gtsp_sets = len(reduced_sets),
        edge_weight_type   = "EXPLICIT",
        edge_weight_format = "FULL_MATRIX",
        edge_weights       = reduced_edge_weights,
        gtsp_set_section   = [[node_index_map[v] for v in cluster] for cluster in reduced_sets],
        filepath           = Path()
    )

    return new_gtsp_instance

def map_reduced_tour_to_original(reduced_tour, reduced_sets, mapping_comment):
    # reduced_tour = the tour from the solver e.g [0, 3 , 5]
    # reduced_sets = from the used reduced GTSPInstance: reduced_gtsp_instance.gtsp_set_section
    # mapping_comment = from the used reduced GTSPInstance: reduced_gtsp_instance.comment
    mapping_str = mapping_comment.split("Mapping:")[1].strip()
    mapping = ast.literal_eval(mapping_str)  # String -> Dictionary

    original_tour = []
    reverse_map = {}
    for c_idx, cluster_map in mapping.items():
        for r_idx, orig_node in cluster_map.items():
            reverse_map[orig_node] = (c_idx, r_idx)

    for reduced_node in reduced_tour:
        if reduced_node >= len(reverse_map):
            raise ValueError(f"Reduzierter Knoten {reduced_node} existiert nicht im Mapping!")
        cluster_idx = None
        reduced_idx = None
        for c_idx, cluster in enumerate(reduced_sets):
            if reduced_node in cluster:
                cluster_idx = c_idx
                reduced_idx = cluster.index(reduced_node)
                break
        orig_node = mapping[cluster_idx][reduced_idx]
        original_tour.append(orig_node)

    return original_tour

def diagonal_to_zero(gtsp_instance : GTSPInstance):
    for i, row in enumerate(gtsp_instance.edge_weights):
        if gtsp_instance.edge_weights[i][i] == 0: 
            break
        else:
            if i < len(row):       
                row[i] = 0 
    return gtsp_instance       

def writeInstance_Cluster1based(instance: GTSPInstance, path: Path):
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
            nodes = " ".join(str(x + 1) for x in cluster)
            f.write(f"{idx} {(nodes)} -1\n")
        f.write("EOF\n")

def nn2c_get_reducedInstance(gtspInstance : GTSPInstance):
    inst = diagonal_to_zero(gtspInstance)
    reduced_sets = nn2c_extended_reduction_InOut(inst.gtsp_set_section, inst.edge_weights)
    reduced_gtsp_instance = build_reduced_gtsp(inst, reduced_sets, inst.edge_weights)
    return reduced_gtsp_instance


if __name__ == "__main__":

    dataset_path = Path(__file__).parent.parent.parent / "Dataset/PreprocessInstances/GTSPLIB_originals/3_105_Nodes" 
    #print("Pfad: ", dataset_path)
    gtsp_problems = [readInstance(path) for path in dataset_path.rglob("*.tmp") if readInstance(path) is not None]
    #print("Reading erfolgreich: ", len(gtsp_problems))


    for i in range(len(gtsp_problems)): 
            inst_temp = gtsp_problems[i]
            inst = diagonal_to_zero(inst_temp)
            reduced_sets = nn2c_extended_reduction_InOut(inst.gtsp_set_section, inst.edge_weights)
            reduced_gtsp_instance = build_reduced_gtsp(inst, reduced_sets, inst.edge_weights)
            #printInstanceToConsole(reduced_gtsp_instance)

            writeInstance_Cluster1based(reduced_gtsp_instance,  Path(__file__).parent.parent.parent / "Dataset" / "PreprocessInstances"/ "temp"/ ("Reduced_" + reduced_gtsp_instance.name + ".tmp"))

            # Version for getting the number of nodes as part of the filename like 4_Reduced_4br17.temp
            #writeInstance_Cluster1based(reduced_gtsp_instance,  Path(__file__).parent.parent.parent / "Dataset" / "PreprocessInstances"/ "temp"/ (str(reduced_gtsp_instance.dimension) + "_Reduced_" + reduced_gtsp_instance.name + ".tmp"))
            
            # to get the used GTSPLIB instances in a seperated folder
            #writeInstance_Cluster1based(inst,  Path(__file__).parent.parent.parent / "Dataset" / "PreprocessInstances"/ "GTSPLIB_originals"/ (inst.name + ".tmp"))

