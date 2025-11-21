# agtsp_luna_pipeline_sa_model.py
from InputParsing.InstanceParser import readInstance
from luna_quantum import Model, Sense, Variable, Vtype
from luna_quantum.algorithms import SimulatedAnnealing
from luna_quantum import LunaSolve
from Util.Dataclasses import GTSPInstance, calculateSolutionCost
from Optimization.LocalSearch import generateNeighbor
from Util.Randomizer import Randomizer
from Constants import ITERATION_LIMIT
from Optimization.LocalSearch import stochasticLocalSearch


# Authenticate
LunaSolve.authenticate("1b852faae40a4856b3f5f2321d738987")


def buildGtspModel(instance: GTSPInstance):
    """
    Build an unconstrained GTSP model.
    No constraints — feasibility is ensured by neighbor generation.
    """
    n = instance.dimension
    W = instance.edge_weights

    model = Model(name=f"GTSP_{instance.name}")
    model.set_sense(Sense.Min)

    # Binary variables x[i,p] (city i at position p)
    variables = {}
    with model.environment:
        for i in range(n):
            for p in range(n):
                variables[(i, p)] = Variable(
                    name=f"x_{i}_{p}",
                    vtype=Vtype.Binary
                )

    # Quadratic objective: tour cost
    model.objective = sum(
        variables[(i, p)] * variables[(j, (p + 1) % n)] * W[i][j]
        for i in range(n)
        for j in range(n)
        for p in range(n)
    )

    return model, variables


def simulatedAnnealing(instance: GTSPInstance):
    """
    Run LunaSolve SimulatedAnnealing with unconstrained model
    and neighbor-based feasible solutions.
    """
    model, variables = buildGtspModel(instance)

    sa = SimulatedAnnealing(
        num_sweeps=1000,
        beta_schedule_type='geometric',
        initial_states_generator='random',
        proposal_acceptance_criteria='Metropolis'
    )

    job = sa.run(model, name=f"{instance.name}-sa-job")
    result = job.result()

    return result

def parse_sa_result(result, instance):
    """
    Converts a LunaSolve SimulatedAnnealing result into a GTSP tour and computes cost.

    Parameters:
        result : LunaSolve result object
        instance : GTSPInstance

    Returns:
        cost : int/float, total cost of the tour
        tour : list of int, city indices in tour order
    """
    # Initialize tour
    tour = [None] * instance.dimension
    sample = result.samples[0]  # Take the first/best sample

    # Map binary assignments to city positions
    for idx, val in enumerate(sample):
        if val == 1:
            var_name = result.variable_names[idx]  # e.g., "x_3_5"
            _, city_str, pos_str = var_name.split('_')
            city = int(city_str)
            pos = int(pos_str)
            tour[pos] = city

    # Check for unassigned positions (may happen with unconstrained/random SA)
    for p, city in enumerate(tour):
        if city is None:
            # Optionally fill with a random city (or leave as None)
            tour[p] = -1  # indicates missing city

    # Compute total cost
    cost = calculateSolutionCost(tour, instance)
    return cost, tour

if __name__ == "__main__":
    instance = readInstance("Dataset/DemoInstanceFile.tmp")
    #Local Search for comparison
    cost_ls, solution_ls = stochasticLocalSearch(instance)
    result = simulatedAnnealing(instance)
    cost, tour = parse_sa_result(result, instance)
    print("LS Solution:", solution_ls, "Cost:", cost_ls)
    print("SA Solution:", tour, "Cost:", cost)
