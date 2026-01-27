from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from qiskit import QuantumCircuit


@dataclass
class CompiledIbmQaoaP1:
    """Compiled Sampler artifact for repeated parameter sweeps (counts-based)."""

    backend_name: str
    isa_circuit: QuantumCircuit
    sampler: Any
    shots: int


@dataclass
class CompiledIbmEstimatorP1:
    """Compiled Estimator artifact for repeated expectation evaluations (energy-based)."""

    backend_name: str
    isa_circuit: QuantumCircuit
    isa_observable: Any
    estimator: Any
    shots: int
    resilience_level: int
    offset: float
    param_order: List[str]


def _param_values_from_names(param_order: Sequence[str], gamma_val: float, beta_val: float) -> List[float]:
    """Build a parameter-value vector in the transpiled circuit's parameter order."""
    vals: List[float] = []
    for name in param_order:
        if name == "gamma" or name.startswith("gamma["):
            vals.append(float(gamma_val))
        elif name == "beta" or name.startswith("beta["):
            vals.append(float(beta_val))
        else:
            raise ValueError(
                f"Unexpected parameter name in transpiled circuit: {name!r}. " 
                "Expected only 'gamma'/'beta' (or gamma[i]/beta[i])."
            )
    if not vals:
        raise ValueError("No parameters found in transpiled circuit.")
    return vals


def compile_once_ibm(
    circuit: QuantumCircuit,
    *,
    backend_name: Optional[str] = None,
    shots: int = 2000,
    optimization_level: int = 1,
) -> CompiledIbmQaoaP1:
    """Compile once for a chosen IBM backend using SamplerV2 (counts)."""

    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    service = QiskitRuntimeService()

    if backend_name:
        backend = service.backend(backend_name)
    else:
        backend = service.least_busy(operational=True, simulator=False)

    pm = generate_preset_pass_manager(backend=backend, optimization_level=int(optimization_level))
    isa_circuit = pm.run(circuit)

    sampler = Sampler(mode=backend)
    sampler.options.default_shots = int(shots)

    return CompiledIbmQaoaP1(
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
) -> CompiledIbmEstimatorP1:
    """Compile once for a chosen IBM backend using EstimatorV2 (expectation values).

    Critical: the observable must be transformed with the transpiled circuit's layout.
    """

    from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2 as Estimator
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    service = QiskitRuntimeService()

    if backend_name:
        backend = service.backend(backend_name)
    else:
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=int(circuit_no_measure.num_qubits))

    pm = generate_preset_pass_manager(backend=backend, optimization_level=int(optimization_level))
    isa_circuit = pm.run(circuit_no_measure)

    # Apply layout to observable (SparsePauliOp supports apply_layout)
    if not hasattr(observable, "apply_layout"):
        raise TypeError(
            "Observable does not support apply_layout(). Provide a SparsePauliOp or compatible object."
        )
    isa_observable = observable.apply_layout(isa_circuit.layout)

    estimator = Estimator(mode=backend)
    estimator.options.default_shots = int(shots)
    estimator.options.resilience_level = int(resilience_level)

    param_order = [p.name for p in isa_circuit.parameters]

    return CompiledIbmEstimatorP1(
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
    compiled: CompiledIbmQaoaP1,
    *,
    gamma_val: float,
    beta_val: float,
) -> Dict[str, int]:
    """Run the already-transpiled ISA circuit with bound (gamma, beta) and return counts."""
    bind_map: Dict[Any, float] = {}
    for p in compiled.isa_circuit.parameters:
        if p.name == "gamma" or p.name.startswith("gamma["):
            bind_map[p] = float(gamma_val)
        elif p.name == "beta" or p.name.startswith("beta["):
            bind_map[p] = float(beta_val)

    if not bind_map:
        raise ValueError(
            "No parameters named 'gamma'/'beta' found in transpiled circuit. "
            "Ensure you built the circuit with Parameter('gamma') and Parameter('beta')."
        )

    bound = compiled.isa_circuit.assign_parameters(bind_map, inplace=False)
    job = compiled.sampler.run([bound])
    pub_result = job.result()[0]
    return pub_result.data.meas.get_counts()


def run_energy_ibm_compiled(
    compiled: CompiledIbmEstimatorP1,
    *,
    gamma_val: float,
    beta_val: float,
) -> float:
    """Evaluate the expected energy for a single (gamma, beta)."""
    param_values = _param_values_from_names(compiled.param_order, gamma_val, beta_val)

    job = compiled.estimator.run([(compiled.isa_circuit, compiled.isa_observable, [param_values])])
    res = job.result()
    pub = res[0]
    evs = getattr(pub.data, "evs", None)
    if evs is None:
        # fallback for older result formats
        evs = pub.data["evs"]
    ev = float(evs[0])
    return ev + float(compiled.offset)


def run_energies_ibm_compiled(
    compiled: CompiledIbmEstimatorP1,
    points: Sequence[Tuple[float, float]],
) -> List[float]:
    """Evaluate expected energies for many (gamma, beta) points in one Estimator call."""
    if not points:
        return []

    param_values = [_param_values_from_names(compiled.param_order, g, b) for (g, b) in points]
    job = compiled.estimator.run([(compiled.isa_circuit, compiled.isa_observable, param_values)])
    res = job.result()
    pub = res[0]
    evs = getattr(pub.data, "evs", None)
    if evs is None:
        evs = pub.data["evs"]
    out = [float(x) + float(compiled.offset) for x in list(evs)]
    return out


# Optional: keep a one-shot convenience wrapper (transpiles every time)
def run_counts_ibm(
    circuit: QuantumCircuit,
    *,
    gamma_val: float,
    beta_val: float,
    backend_name: Optional[str] = None,
    shots: int = 2000,
    optimization_level: int = 1,
) -> Dict[str, int]:
    """Convenience wrapper: compiles + runs once. Not recommended inside an optimizer loop."""
    compiled = compile_once_ibm(
        circuit,
        backend_name=backend_name,
        shots=shots,
        optimization_level=optimization_level,
    )
    return run_counts_ibm_compiled(compiled, gamma_val=gamma_val, beta_val=beta_val)

