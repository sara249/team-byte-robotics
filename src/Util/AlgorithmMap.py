from Optimization.LocalSearch import stochasticLocalSearch
from Optimization.SimulatedAnnealing import simulatedAnnealing
from Optimization.RandomSearch import randomSearch, OneShotRandom
from Optimization.Gurobi import solve_gtsp_gurobi
#from Optimization.GLNS import gLargeNeighborhoodSearch  # optional


def gurobi_entry(instance, config, wandb_run):
    time_limit = None
    mip_gap = None

    if isinstance(config, dict):
        time_limit = config.get("time_limit")
        mip_gap = config.get("mip_gap")

    return solve_gtsp_gurobi(instance, time_limit=time_limit, mip_gap=0.2, wandb_run=wandb_run)


ALGO_MAP = {
    "Stochastic Local Search": stochasticLocalSearch,
    "Simulated Annealing": simulatedAnnealing,
    "Random Search": randomSearch,
    "Random Sampling": OneShotRandom,
    #"GLNS": gLargeNeighborhoodSearch
    "Gurobi": gurobi_entry,
}
