# QAOA/run_ibm.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Any

from qiskit import QuantumCircuit


@dataclass
class CompiledIbmQaoaP1:
    """
    Holds backend + transpiled ISA circuit + configured Sampler.
    This is your "compiled once" artifact for repeated parameter sweeps.
    """
    backend_name: str
    isa_circuit: QuantumCircuit
    sampler: Any
    shots: int


def compile_once_ibm(
    circuit: QuantumCircuit,
    *,
    backend_name: Optional[str] = None,
    shots: int = 2000,
    optimization_level: int = 1,
) -> CompiledIbmQaoaP1:
    """
    Compile once for a chosen IBM backend:
      - pick backend (or use provided backend_name)
      - transpile circuit to backend ISA
      - create SamplerV2 configured with shots
    """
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


def run_counts_ibm_compiled(
    compiled: CompiledIbmQaoaP1,
    *,
    gamma_val: float,
    beta_val: float,
) -> Dict[str, int]:
    """
    Run the already-transpiled ISA circuit with bound (gamma, beta).
    No transpilation happens here.
    """
    # Bind by parameter names to avoid object identity issues after transpilation
    bind_map = {}
    for p in compiled.isa_circuit.parameters:
        if p.name == "gamma":
            bind_map[p] = float(gamma_val)
        elif p.name == "beta":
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
    """
    Convenience wrapper: compiles + runs once.
    Not recommended inside an optimizer loop.
    """
    compiled = compile_once_ibm(
        circuit,
        backend_name=backend_name,
        shots=shots,
        optimization_level=optimization_level,
    )
    return run_counts_ibm_compiled(compiled, gamma_val=gamma_val, beta_val=beta_val)
