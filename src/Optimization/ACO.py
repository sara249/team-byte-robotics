from Util.Dataclasses import GTSPInstance, calculateSolutionCost




"""
eta = the visibility of city j from city i
alpha = the parameter to regulate the influence of roh_ij
beta = the parameter to reg- ulate the influence of eta_ij
roh = intensity of pheromones between nodes 
allowed_k = the set of cities that have not been visited yet
"""

def solve_aco(instance: GTSPInstance):
    time = 0
    for edge in GTSPInstance.edge_weights:
        roh[i][j] = 0     #scheinbar soll hier c initalisiert werden...was ist c
    step_counter = 0

    while step_counter > m:
        step_counter += 1

    #return missing


def compute_probability(roh, alpha):
    return x


def visibilty(instance: GTSPInstance, i, j) -> float:
    if instance.edge_weights[i][j] <= 0:
        return 0
    d = 1 / instance.edge_weights[i][j]
    return d

def update_pheromones(step_counter, roh):
    updated_roh = 
    return updated_roh
    