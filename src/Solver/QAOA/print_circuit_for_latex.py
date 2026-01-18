from qaoa_circuit import IsingModel, build_qaoa_circuit, onehot_constraints_for_steps

ising = IsingModel(
    n=6,
    h={0: 1.0, 1: -0.7, 2: 0.3},
    J={(0,1): 0.5, (1,2): -0.4},
    offset=0.0
)

qc_x, gammas, betas = build_qaoa_circuit(ising, p=1, mixer="x", measure=False)
latex_src = qc_x.draw(output="latex_source")  # Qiskit liefert qcircuit LaTeX
with open("fig_qaoa_x.tex", "w") as f:
    f.write(latex_src)
