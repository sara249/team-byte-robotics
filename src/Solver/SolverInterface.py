from abc import ABC, abstractmethod
from contextlib import redirect_stderr, redirect_stdout
import os
import time
from typing import Tuple, Dict, Any, Optional

import dimod
from dns.dnssecalgs import algorithms
from dwave.samplers import TabuSampler
from luna_quantum import LunaSolve, Sense, translator
from luna_quantum.client.schemas.enums.status import StatusEnum
from luna_quantum.client.schemas.qpu_token.qpu_token import GroupQpuToken
from luna_quantum.solve.parameters.algorithms import SimulatedAnnealing
from luna_quantum.solve.parameters.backends import DWave, DWaveQpu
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
        model.set_sense(Sense.Min)

        LunaSolve.authenticate(os.environ["LUNA_API_KEY"])
        group_qpu_token = GroupQpuToken(name="D-Wave-QuCUN-11-2025-until-10-2026-50-hours-per-month-Robotics")
        backend = DWaveQpu(token=group_qpu_token)
        from luna_quantum.algorithms import QuantumAnnealing

        algorithm = QuantumAnnealing(
            #backend=backend,
            anneal_offsets=None,
            anneal_schedule=None,
            annealing_time=None,
            auto_scale=None,
            fast_anneal=False,
            flux_biases=None,
            flux_drift_compensation=True,
            h_gain_schedule=None,
            initial_state=None,
            max_answers=None,
            num_reads=1000,
            programming_thermalization=None,
            readout_thermalization=None,
            reduce_intersample_correlation=False,
            reinitialize_state=None
        )

        algorithm =  TabuSearch(num_reads=10, num_restarts=0, timeout=10)

        #with redirect_stdout(DevNull()), redirect_stderr(DevNull()):
        solve_job = algorithm.run(model, name="Quantum_qubo_solve")
        solution = solve_job.result()
        print("STATUS:", getattr(solve_job, "status", None))
        print("ERROR:", getattr(solve_job, "error", None))
        print("TIMELINE:", getattr(solve_job, "timeline", None))
        if not (solve_job.status == StatusEnum.DONE):
            raise ValueError(solve_job.error_message)


        if not luna_has_samples(solution):
            print("No valid samples returned (job failed / timed out / invalid model).")

        if solution is None:
            raise ValueError(solve_job.error_message)

        return solution, solution.runtime.total_seconds


def luna_has_samples(solution) -> bool:
    if solution is None:
        return False
    samples = getattr(solution, "samples", None)
    if samples is None:
        return False
    try:
        return len(samples) > 0
    except TypeError:
        # samples exists but isn't a sized container
        return True
