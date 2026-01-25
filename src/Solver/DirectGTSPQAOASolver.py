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

        
        #start = time.time()

        group = config["group"]

        #results_folder = Path(__file__).parent.parent / "results" / group
        results_folder = f"results/{group}"
        #results_folder.mkdir(parents=True, exist_ok=True)

        useRealIBM = config["useRealIBMQ"]

        if useRealIBM:
            reps = 1
        else: 
            reps = 1

        gtsp_tour, gtsp_cost, quantum_time = run_gtsp_qaoa(
            results_folder,
            instance,
            penalty,
            useRealIBM,
            reps,
            shots=500
        )

        #classical_time = time.time() - start
        #quantum_time = 0
        classical_time = 0
        
        return gtsp_tour, gtsp_cost, classical_time, quantum_time