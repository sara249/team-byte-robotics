import os
from pathlib import Path
import time
from typing import Tuple, Dict, Any, Optional

from dotenv import load_dotenv

from QuantumOptimization.DirectGTSPQAOA import run_gtsp_qaoa
from QuantumOptimization.IBMQuantumBackend import load_ibmq_account
from .SolverInterface import SolverInterface

from QuantumOptimization.Noon_Bean import transform_instance


class DirectGTSPQAOASolver(SolverInterface):

    def solve(self, instance, penalty, config):

        group = config["group"]

        results_folder = f"results/{group}"

        useRealIBM = config["useRealIBMQ"]

        reps = 5

        gtsp_tour, gtsp_cost, quantum_time = run_gtsp_qaoa(
            results_folder,
            instance,
            penalty,
            useRealIBM,
            reps,
            shots=500
        )

        classical_time = 0
        
        return gtsp_tour, gtsp_cost, classical_time, quantum_time