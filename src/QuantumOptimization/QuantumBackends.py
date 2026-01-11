
def get_aer_sampler():
    try:
        from qiskit_aer.primitives import Sampler as AerSampler
        return AerSampler()
    except ImportError:
        raise RuntimeError("qiskit-aer not installed")


def get_ibm_sampler(backend_name="ibm_brisbane"):
    from qiskit_ibm_runtime import QiskitRuntimeService, Sampler

    # Assumes you already ran:
    # qiskit-ibm-runtime save-account
    service = QiskitRuntimeService()

    backend = service.backend(backend_name)
    return Sampler(backend=backend)
