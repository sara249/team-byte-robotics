import time

from .SolverInterface import SolverInterface
from Optimization.Gurobi import solve_gtsp_gurobi

class ClassicalGurobiSolver(SolverInterface):

    def solve(self, instance, penalty, config):
        start = time.time()
        # set mip_gap, if it takes too long!
        #cost, tour = solve_gtsp_gurobi(instance, time_limit=None, mip_gap=config.get("gurobi", {}).get("mip_gap"), wandb_run=None)
        cost, tour = solve_gtsp_gurobi(instance, time_limit=1500, mip_gap=None, wandb_run=None)
        classical_time = time.time() - start
        quantum_time = 0
        return tour, cost, classical_time, quantum_time