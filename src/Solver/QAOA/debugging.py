from qiskit_ibm_runtime import QiskitRuntimeService

service = QiskitRuntimeService(
    channel="ibm_quantum_platform",
    instance="crn:v1:bluemix:public:quantum-computing:us-east:a/53a4aed9e7324c02b5b572db70dc356a:1e28f9e7-83f3-4b23-927c-05cfe0922fcd::",
)

job = service.job("d5l82tl9j2ac739jgafg")

print("Job status:", job.status())
# Diese Infos sind je nach Client-Version unterschiedlich verfügbar:
for attr in ["backend", "program_id", "creation_date", "tags"]:
    if hasattr(job, attr):
        try:
            print(f"{attr}:", getattr(job, attr)() if callable(getattr(job, attr)) else getattr(job, attr))
        except Exception:
            pass

try:
    job_result = job.result()
except Exception as e:
    print("job.result() failed with:", repr(e))
    if hasattr(job, "error_message"):
        try:
            print("Job error_message:", job.error_message())
        except Exception:
            pass
    raise

for idx, pub_result in enumerate(job_result):
    data = pub_result.data

    # Estimator V2: expectation values + stds
    if hasattr(data, "evs"):
        print(f"Estimator evs for pub {idx}:", data.evs)
        if hasattr(data, "stds"):
            print(f"Estimator stds for pub {idx}:", data.stds)

    # Sampler V2: counts
    if hasattr(data, "meas"):
        print(f"Sampler counts for pub {idx}:", data.meas.get_counts())
