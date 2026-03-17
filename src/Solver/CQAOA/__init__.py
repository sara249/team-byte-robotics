"""
Constrained QAOA (C-QAOA) for the Generalized Traveling Salesman Problem.

Public interface
----------------
    from Solver.CQAOA.cqaoa_circuit import IsingModel, build_qaoa_p1_circuit
    from Solver.CQAOA.solution import postprocess_counts_step_cluster
    from Solver.CQAOA.qubo_parser import load_qubo_artifact, qubo_terms_to_ising

Entry point (CLI)
-----------------
    python -m Solver.CQAOA.run_cqaoa --help
"""
