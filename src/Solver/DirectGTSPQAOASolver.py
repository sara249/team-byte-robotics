import time
from typing import Tuple, Dict, Any, Optional

from QuantumOptimization.DirectGTSPQAOA import directGTSPQAOAAgrorithm
from .SolverInterface import SolverInterface

from QuantumOptimization.Noon_Bean import transform_instance


class DirectGTSPQAOASolver(SolverInterface):

    def solve(self, instance, penalty, config):
        
        start = time.time()

        gtsp_tour , gtsp_cost = directGTSPQAOAAgrorithm(instance, penalty)

        classical_time = time.time() - start
        quantum_time = 0
        
        return gtsp_tour, gtsp_cost, classical_time, quantum_time