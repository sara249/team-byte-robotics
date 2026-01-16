from abc import ABC, abstractmethod
from contextlib import redirect_stderr, redirect_stdout
import os
import time
from typing import Tuple, Dict, Any, Optional

import dimod
from dns.dnssecalgs import algorithms
from dwave.samplers import TabuSampler
from luna_quantum import LunaSolve, translator
from luna_quantum.solve.parameters.algorithms import SimulatedAnnealing
from luna_quantum.solve.parameters.backends import DWave
from Util.Dataclasses import GTSPInstance
from luna_quantum.algorithms import TabuSearch
import numpy as np
from luna_quantum.translator import *
from luna_quantum import Vtype

from Util.Randomizer import Randomizer


class DevNull:
    def write(self, *_): pass
    def flush(self): pass

class SolverInterface(ABC):
    INF = 10 ** 9
    reads = 10
    @abstractmethod
    def solve(
        self,
        instance: GTSPInstance,
        penalty: float,
        config,
        wandb_run
    ) -> Tuple[list, float, Optional[float], Dict[str, Any]]:
        """
        Returns:
          tour   : GTSP tour (list of node indices)
          cost   : GTSP cost
        """
        pass

    @staticmethod
    def sampleWithLunaQuantum(
        QUBO
    ):
        model = QuboTranslator.to_aq(QUBO, name="QUBO", vtype=Vtype.Binary)
        LunaSolve.authenticate(os.environ["LUNA_API_KEY"])

        algorithm = TabuSearch(
            backend=None,
            num_reads=None,
            tenure=None,
            timeout=100,
            seed=Randomizer.getSeed(),
            num_restarts=1000,
            energy_threshold=None,
            coefficient_z_first=None,
            coefficient_z_restart=None,
            lower_bound_z=None,
            initial_states=None,
            initial_states_generator='random'
        )
        time_start = time.time()
        with redirect_stdout(DevNull()):
            solve_job = algorithm.run(model, name="qubo_solve")
            solution = solve_job.result()
        #print(solution)
        time_diff = time.time() - time_start
        return solution, time_diff


