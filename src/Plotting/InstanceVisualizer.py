from src.Util.Dataclasses import GTSPInstance


def printInstanceToConsole(instance: GTSPInstance):
        print(f"NAME: {instance.name}")
        print(f"TYPE: {instance.problem_type}")
        print(f"COMMENT: {instance.comment}")
        print(f"DIMENSION: {instance.dimension}")
        print(f"GTSP_SETS: {instance.gtsp_sets}")
        print(f"EDGE_WEIGHT_TYPE: {instance.edge_weight_type}")
        print(f"EDGE_WEIGHT_FORMAT: {instance.edge_weight_format}")
        print("EDGE_WEIGHT_SECTION")
        for row in instance.edge_weights:
            print(" ".join(str(x) for x in row))
        print("GTSP_SET_SECTION")
        for idx, cluster in enumerate(instance.gtsp_set_section):
            nodes = " ".join(str(x) for x in cluster)
            print(f"{idx+1} {nodes} -1")
        print("EOF")