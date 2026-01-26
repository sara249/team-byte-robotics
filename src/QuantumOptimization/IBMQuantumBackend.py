
import os
from dotenv import load_dotenv
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_aer import AerSimulator

def load_ibmq_account(api_token: str):
    QiskitRuntimeService.save_account(
    token=api_token,
    instance="crn:v1:bluemix:public:quantum-computing:us-east:a/53a4aed9e7324c02b5b572db70dc356a:1e28f9e7-83f3-4b23-927c-05cfe0922fcd::" # Optional
    )

def get_backend(use_real: bool, backend_name: str = None):
    if use_real:
        load_dotenv()
        api_token = os.getenv("API_KEY")
        #load_ibmq_account(api_token) #Login only has to happen once
        
        service = QiskitRuntimeService()
        backend = service.least_busy(
        operational=True, simulator=False, min_num_qubits=127
)
        return backend
    else:
        backend = AerSimulator()
        return backend