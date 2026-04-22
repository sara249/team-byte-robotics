"""DirectGTSPQuboSolver.py — GTSP solver using D-Wave quantum annealing via Luna Quantum.

Encodes the GTSP as a QUBO and submits it to D-Wave QPU through the Luna Quantum
cloud API.  The best feasible sample is returned as the solution.
"""

import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

from dwave.samplers import SimulatedAnnealingSampler
from dwave.system import DWaveSampler, EmbeddingComposite
from luna_quantum import LunaSolve, Sense, algorithms
from luna_quantum.client.schemas.enums.status import StatusEnum
from luna_quantum.client.schemas.qpu_token.qpu_token import GroupQpuToken
from luna_quantum.algorithms import QuantumAnnealing
from luna_quantum.solve.parameters.algorithms import TabuSearch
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

        if not isinstance(config, dict) or "num_reads" not in config.get("qubo", {}):
            raise ValueError("config['qubo']['num_reads'] is not set.")
        num_reads = int(config["qubo"]["num_reads"])
        samples, quantumTime, sampleset, anneal_time_per_read, num_reads = _sampleWithDwave(Q, num_reads)
        #samples, quantumTime, sampleset = _sample_with_luna_quantum(Q, num_reads)

        time_start_2 = time.time()
        bestCost = sys.maxsize
        bestSolution = None

        for bits, energy in samples:
            try:
                tour = self._decode_tour(bits, instance)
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

        raw_dir = config.get("raw_dist_dir") if isinstance(config, dict) else None
        raw_prefix = config.get("raw_dist_prefix", "run") if isinstance(config, dict) else "run"
        if raw_dir and sampleset is not None:
            import json as _json
            full_distribution = []
            for row in sampleset.record:
                bits = list(map(int, row[0]))
                ising_energy = float(row[1])
                num_occ = int(row[2])
                bitstring = "".join(map(str, bits))
                tour_cost_val = None
                feasible = False
                try:
                    tour = self._decode_tour(bits, instance)
                    validateSolution(tour, instance)
                    tour_cost_val = float(calculateSolutionCost(tour, instance))
                    feasible = True
                except Exception:
                    pass
                full_distribution.append({
                    "bitstring":    bitstring,
                    "ising_energy": ising_energy,
                    "tour_cost":    tour_cost_val,
                    "count":        num_occ,
                    "feasible":     feasible,
                })

            raw_dir_path = Path(raw_dir)
            full_dist_dir = raw_dir_path / "full_distributions"
            results_dir   = raw_dir_path / "results"
            full_dist_dir.mkdir(exist_ok=True)
            results_dir.mkdir(exist_ok=True)

            dist_path = full_dist_dir / f"{raw_prefix}.full_distribution.json"
            dist_path.write_text(_json.dumps(full_distribution, indent=2))

            inst_id = Path(str(getattr(instance, "name", "unknown"))).stem
            result_payload = {
                "meta": {
                    "algorithm":               "DirectGTSPQuboSolver",
                    "instance_id":             inst_id,
                    "n_nodes":                 instance.dimension,
                    "n_clusters":              instance.gtsp_sets,
                    "num_reads":               num_reads,
                    "sampler":                 "EmbeddingComposite(DWaveSampler)",
                    "quantum_time_ms":         quantumTime,
                    "anneal_time_per_read_us": anneal_time_per_read,
                    "classical_time_s":        classicalTime,
                },
                "best": {
                    "tour":      bestSolution,
                    "tour_cost": float(bestCost),
                },
                "full_distribution": full_distribution,
            }
            (results_dir / f"{raw_prefix}.result.json").write_text(_json.dumps(result_payload, indent=2))

        return bestSolution, bestCost, classicalTime, quantumTime

    @staticmethod
    def _decode_tour(sample, instance):
        """
        Decode a QUBO sample into a GTSP tour.
        Supports dict-based and list-based samples.
        """
        N = instance.dimension
        K = instance.gtsp_sets

        # --- Normalize sample into ordered bit list ---
        if isinstance(sample, dict):
            # ensure correct ordering by index
            bits = [int(sample[i]) for i in range(N * K)]
        else:
            # assume iterable (list, tuple, etc.)
            bits = list(map(int, sample))

        # --- Decode ---
        tour = []
        for step in range(K):
            row = bits[step * N: (step + 1) * N]

            # enforce "exactly one" more safely
            ones = [i for i, v in enumerate(row) if v == 1]

            if len(ones) != 1:
                raise ValueError(f"Invalid encoding at step {step}: {row}")

            tour.append(ones[0])

        return tour


# =============================================================================
# Luna Quantum / D-Wave sampling  (moved from SolverInterface)
# =============================================================================

def _sample_with_luna_quantum(QUBO, num_reads: int):
    """Submit a QUBO to D-Wave QPU via Luna Quantum and return (solution, runtime_seconds)."""
    model = QuboTranslator.to_lm(QUBO, name="QUBO", vtype=Vtype.BINARY)
    model.set_sense(Sense.MIN)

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
        num_reads=num_reads,
        programming_thermalization=None,
        readout_thermalization=None,
        reduce_intersample_correlation=False,
        reinitialize_state=None
    )
    #algorithm = TabuSearch(num_reads=4, timeout=100, num_restarts=3)
    solve_job = algorithm.run(model, name="my-solve-job")
    solution = solve_job.result()

    if solve_job.status != StatusEnum.DONE:
        raise ValueError(solve_job.error_message)

    if not _luna_has_samples(solution):
        raise ValueError("No valid samples returned by D-Wave.")

    # --- Normalize samples ---
    samples = []

    energies = None
    if hasattr(solution, "obj_values"):
        energies = solution.obj_values
    elif hasattr(solution, "raw_energies"):
        energies = solution.raw_energies

    for i, s in enumerate(solution.samples):

        # --- extract sample ---
        if hasattr(s, "values"):
            sample = s.values
        elif hasattr(s, "sample"):
            sample = s.sample
        else:
            sample = s

        # --- extract aligned energy ---
        energy = None
        if energies is not None and i < len(energies):
            energy = float(energies[i])

        samples.append({
            "sample": sample,
            "energy": energy
        })

    return samples, solution.runtime.total_seconds, None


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


def _sampleWithDwave(QUBO, num_reads: int):
    Q_dict = {}
    n = QUBO.shape[0]

    for i in range(n):
        for j in range(n):
            if QUBO[i, j] != 0:
                Q_dict[(i, j)] = QUBO[i, j]

    sampler = EmbeddingComposite(DWaveSampler())
    #sampler = SimulatedAnnealingSampler()
    sampleset = sampler.sample_qubo(Q_dict, num_reads=num_reads)

    # --- CORRECT normalization ---
    samples = [
        (list(map(int, row[0])), float(row[1]))
        for row in sampleset.record
    ]
    timing = sampleset.info.get('timing', {})
    quantum_runtime = timing.get('qpu_access_time', 0)          # µs, total for all reads
    anneal_time_per_read = timing.get('qpu_anneal_time_per_sample', 0)  # µs, per single anneal

    return samples, quantum_runtime / num_reads, sampleset, anneal_time_per_read, num_reads