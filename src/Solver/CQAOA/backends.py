"""backends.py — Circuit execution backends for C-QAOA.

Two backends are supported:

    Local (Aer simulator)
    ---------------------
    Uses qiskit-aer's AerSimulator.  Suitable for development, small instances,
    and result verification.  No IBM account required.

    IBM Runtime
    -----------
    Uses qiskit-ibm-runtime's SamplerV2 and EstimatorV2.  Suitable for
    running on real quantum hardware or IBM's cloud simulators.
    The circuit is compiled once (compile_once_ibm / compile_once_ibm_estimator)
    and then re-used across all parameter points -- this avoids repeated
    transpilation overhead inside the optimizer loop.

Typical usage in run_cqaoa.py:
    # Objective (energy evaluation, no measurement needed):
    run_energies_ibm_compiled(compiled_est, points)   # IBM
    run_counts_local(qc, gamma_p, beta_p, g, b)       # local

    # Final sampling (with measurement):
    run_counts_ibm_compiled(compiled_sampler, g, b)   # IBM
    run_counts_local(qc_sample, gamma_s, beta_s, g, b) # local
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from qiskit import QuantumCircuit, transpile


# =============================================================================
# Section 1 -- Local simulation (Aer)
# =============================================================================

def run_counts_local(
    circuit: QuantumCircuit,
    gamma_val: float,
    beta_val: float,
    shots: int = 2000,
) -> Dict[str, int]:
    """Bind parameters and simulate the circuit locally with AerSimulator.

    Binds all gamma[i] parameters to gamma_val and all beta[i] to beta_val,
    supporting both p=1 (single Parameter) and p>1 (ParameterVector).

    Returns:
        Measurement counts {bitstring: count}.
    """
    from qiskit_aer import AerSimulator

    bind_map = {}
    for param in circuit.parameters:
        if param.name == "gamma" or param.name.startswith("gamma["):
            bind_map[param] = float(gamma_val)
        elif param.name == "beta" or param.name.startswith("beta["):
            bind_map[param] = float(beta_val)

    bound = circuit.assign_parameters(bind_map, inplace=False)

    n = bound.num_qubits
    method = "matrix_product_state" if n > 30 else "automatic"
    backend = AerSimulator(method=method)

    tqc = transpile(bound, optimization_level=1)
    result = backend.run(tqc, shots=int(shots)).result()
    return result.get_counts()


def _bitstring_to_z_local(bitstring: str, n: int) -> List[int]:
    """Convert a Qiskit bitstring to z-values {+1,-1} (qubit 0 = rightmost)."""
    s = bitstring.replace(" ", "")[::-1]  # reverse: qubit 0 is rightmost in Qiskit
    if len(s) != n:
        raise ValueError(f"Bitstring length {len(s)} != n={n}")
    return [1 if b == "0" else -1 for b in s]


def ising_energy_of_bitstring_local(ising: Any, bitstring: str) -> float:
    """Compute Ising energy from a measured bitstring (local/Aer convention)."""
    z = _bitstring_to_z_local(bitstring, ising.n)
    e = ising.offset
    for i, h_i in ising.h.items():
        e += h_i * z[i]
    for (i, j), J_ij in ising.J.items():
        e += J_ij * z[i] * z[j]
    return float(e)


def summarize_counts_local(ising: Any, counts: Dict[str, int]) -> Dict[str, Any]:
    """Compute energy statistics from local simulation counts."""
    shots = int(sum(counts.values()))
    energies = {b: ising_energy_of_bitstring_local(ising, b) for b in counts}
    expected_energy = sum(energies[b] * c for b, c in counts.items()) / max(shots, 1)
    best_bitstring = min(energies, key=lambda b: energies[b])
    return {
        "shots": shots,
        "expected_energy": float(expected_energy),
        "best_bitstring": best_bitstring,
        "best_energy": float(energies[best_bitstring]),
    }


# =============================================================================
# Section 2 -- IBM Runtime
# =============================================================================

@dataclass
class CompiledIbmSampler:
    """Pre-compiled artifact for repeated Sampler (counts) evaluations on IBM."""
    backend_name: str
    isa_circuit: QuantumCircuit
    sampler: Any
    shots: int


@dataclass
class CompiledIbmEstimator:
    """Pre-compiled artifact for repeated Estimator (energy) evaluations on IBM."""
    backend_name: str
    isa_circuit: QuantumCircuit
    isa_observable: Any
    estimator: Any
    shots: int
    resilience_level: int
    offset: float
    param_order: List[str]


def _param_values_from_names(
    param_order: Sequence[str], gamma_val: float, beta_val: float
) -> List[float]:
    """Build a parameter-value list matching the transpiled circuit's parameter order."""
    vals: List[float] = []
    for name in param_order:
        if name == "gamma" or name.startswith("gamma["):
            vals.append(float(gamma_val))
        elif name == "beta" or name.startswith("beta["):
            vals.append(float(beta_val))
        else:
            raise ValueError(f"Unexpected parameter name in transpiled circuit: {name!r}")
    if not vals:
        raise ValueError("No parameters found in transpiled circuit.")
    return vals


def compile_once_ibm(
    circuit: QuantumCircuit,
    *,
    backend_name: Optional[str] = None,
    shots: int = 2000,
    optimization_level: int = 1,
) -> CompiledIbmSampler:
    """Transpile the circuit once for an IBM backend (Sampler / counts path).

    Compiling once and reusing the ISA circuit is critical for efficiency:
    it avoids repeated transpilation during the parameter sweep.
    """
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    service = QiskitRuntimeService()
    backend = (
        service.backend(backend_name) if backend_name
        else service.least_busy(operational=True, simulator=False)
    )

    pm = generate_preset_pass_manager(backend=backend, optimization_level=int(optimization_level))
    isa_circuit = pm.run(circuit)

    sampler = Sampler(mode=backend)
    sampler.options.default_shots = int(shots)

    return CompiledIbmSampler(
        backend_name=backend.name,
        isa_circuit=isa_circuit,
        sampler=sampler,
        shots=int(shots),
    )


def compile_once_ibm_estimator(
    circuit_no_measure: QuantumCircuit,
    observable: Any,
    *,
    offset: float = 0.0,
    backend_name: Optional[str] = None,
    shots: int = 2000,
    optimization_level: int = 1,
    resilience_level: int = 1,
) -> CompiledIbmEstimator:
    """Transpile the circuit once for IBM Estimator (energy / expectation-value path).

    The observable (SparsePauliOp) must be transformed with the circuit's
    transpiled layout via apply_layout() -- this is done here automatically.
    """
    from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2 as Estimator
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    service = QiskitRuntimeService()
    backend = (
        service.backend(backend_name) if backend_name
        else service.least_busy(
            operational=True, simulator=False,
            min_num_qubits=int(circuit_no_measure.num_qubits),
        )
    )

    pm = generate_preset_pass_manager(backend=backend, optimization_level=int(optimization_level))
    isa_circuit = pm.run(circuit_no_measure)

    if not hasattr(observable, "apply_layout"):
        raise TypeError("Observable must support apply_layout(). Use SparsePauliOp.")
    isa_observable = observable.apply_layout(isa_circuit.layout)

    estimator = Estimator(mode=backend)
    estimator.options.default_shots = int(shots)
    estimator.options.resilience_level = int(resilience_level)

    param_order = [p.name for p in isa_circuit.parameters]

    return CompiledIbmEstimator(
        backend_name=backend.name,
        isa_circuit=isa_circuit,
        isa_observable=isa_observable,
        estimator=estimator,
        shots=int(shots),
        resilience_level=int(resilience_level),
        offset=float(offset),
        param_order=param_order,
    )


def run_counts_ibm_compiled(
    compiled: CompiledIbmSampler,
    *,
    gamma_val: float,
    beta_val: float,
) -> Dict[str, int]:
    """Run the pre-compiled ISA circuit with concrete (gamma, beta) and return counts."""
    bind_map: Dict[Any, float] = {}
    for p in compiled.isa_circuit.parameters:
        if p.name == "gamma" or p.name.startswith("gamma["):
            bind_map[p] = float(gamma_val)
        elif p.name == "beta" or p.name.startswith("beta["):
            bind_map[p] = float(beta_val)

    if not bind_map:
        raise ValueError("No gamma/beta parameters found in transpiled circuit.")

    bound = compiled.isa_circuit.assign_parameters(bind_map, inplace=False)
    job = compiled.sampler.run([bound])
    return job.result()[0].data.meas.get_counts()


def run_energy_ibm_compiled(
    compiled: CompiledIbmEstimator,
    *,
    gamma_val: float,
    beta_val: float,
) -> float:
    """Evaluate <H_C> at a single (gamma, beta) point via IBM Estimator."""
    param_values = _param_values_from_names(compiled.param_order, gamma_val, beta_val)
    job = compiled.estimator.run([(compiled.isa_circuit, compiled.isa_observable, [param_values])])
    res = job.result()
    evs = getattr(res[0].data, "evs", None) or res[0].data["evs"]
    return float(evs[0]) + float(compiled.offset)


def run_energies_ibm_compiled(
    compiled: CompiledIbmEstimator,
    points: Sequence[Tuple[float, float]],
) -> List[float]:
    """Evaluate <H_C> for many (gamma, beta) points in a single Estimator call.

    Batching all grid points into one job is critical for IBM mode: it minimises
    queue overhead and uses IBM's parallelism to evaluate all points at once.
    """
    if not points:
        return []

    param_values = [_param_values_from_names(compiled.param_order, g, b) for (g, b) in points]
    job = compiled.estimator.run([(compiled.isa_circuit, compiled.isa_observable, param_values)])
    res = job.result()
    evs = getattr(res[0].data, "evs", None) or res[0].data["evs"]
    return [float(x) + float(compiled.offset) for x in list(evs)]
