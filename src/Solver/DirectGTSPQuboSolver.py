"""DirectGTSPQuboSolver.py — GTSP solver using D-Wave quantum annealing via Luna Quantum.

Encodes the GTSP as a QUBO and submits it to D-Wave QPU through the Luna Quantum
cloud API.  The best feasible sample is returned as the solution.
"""

import os
import sys
import time

from luna_quantum import LunaSolve, Sense
from luna_quantum.client.schemas.enums.status import StatusEnum
from luna_quantum.client.schemas.qpu_token.qpu_token import GroupQpuToken
from luna_quantum.algorithms import QuantumAnnealing
from luna_quantum.solve.parameters.backends import *
from luna_quantum.translator import QuboTranslator
from luna_quantum import Vtype

from QuantumOptimization.GTSPQuboMatrix import build_gtsp_qubo
from Util.Dataclasses import calculateSolutionCost, validateSolution
from .SolverInterface import SolverInterface


class DirectGTSPQuboSolver(SolverInterface):

    def solve(self, instance, penalty, config):
        time_start = time.time()
        Q = build_gtsp_qubo(instance)
        time_interval = time.time() - time_start

        solveJobResult, quantumTime = _sample_with_luna_quantum(Q)

        time_start_2 = time.time()
        bestCost = sys.maxsize
        bestSolution = None
        for sample in solveJobResult.samples:
            try:
                tour = self._decode_tour(sample, instance)
                cost = calculateSolutionCost(tour, instance)
                validateSolution(tour, instance)
                if cost < bestCost:
                    bestCost = cost
                    bestSolution = tour
            except Exception:
                continue

        if bestSolution is None:
            raise ValueError("No valid solution found by D-Wave solver.")
        time_interval_2 = time.time() - time_start_2

        classicalTime = time_interval + time_interval_2
        return bestSolution, bestCost, classicalTime, quantumTime

    @staticmethod
    def _decode_tour(solution, instance):
        """Decode a D-Wave bitstring sample into a GTSP tour.

        The QUBO uses a Step x Node encoding: bits[step*N + node] = 1
        means 'node' is chosen at 'step'.
        """
        N = instance.dimension
        K = instance.gtsp_sets
        bits = [int(b) for b in solution]
        tour = []
        for step in range(K):
            row = bits[step * N: (step + 1) * N]
            chosen = row.index(1)
            tour.append(chosen)
        return tour


# =============================================================================
# Luna Quantum / D-Wave sampling  (moved from SolverInterface)
# =============================================================================

def _sample_with_luna_quantum(QUBO):
    """Submit a QUBO to D-Wave QPU via Luna Quantum and return (solution, runtime_seconds)."""
    model = QuboTranslator.to_aq(QUBO, name="QUBO", vtype=Vtype.Binary)
    model.set_sense(Sense.Min)

    LunaSolve.authenticate(os.environ["AQARIOS_API_KEY"])
    group_qpu_token = GroupQpuToken(
        name="D-Wave-QuCUN-11-2025-until-10-2026-50-hours-per-month-Robotics"
    )

    backend = DWaveQpu(token=group_qpu_token)

    algorithm = QuantumAnnealing(
        backend=backend,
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
        num_reads=500,
        programming_thermalization=None,
        readout_thermalization=None,
        reduce_intersample_correlation=False,
        reinitialize_state=None
    )
    solve_job = algorithm.run(model, name="my-solve-job")
    solution = solve_job.result()

    print("STATUS:", getattr(solve_job, "status", None))
    print("ERROR:", getattr(solve_job, "error", None))

    if solve_job.status != StatusEnum.DONE:
        raise ValueError(solve_job.error_message)
    if not _luna_has_samples(solution):
        raise ValueError("No valid samples returned by D-Wave.")

    return solution, solution.runtime.total_seconds


def _luna_has_samples(solution) -> bool:
    if solution is None:
        return False
    samples = getattr(solution, "samples", None)
    if samples is None:
        return False
    try:
        return len(samples) > 0
    except TypeError:
        return True
