import gurobipy as gp
from gurobipy import GRB
import os
from  Util.Dataclasses import GTSPInstance


from Plotting.LogWandb import log_best_solution



instance = GTSPInstance(
    filepath="data/testinstances/TestInstance.gtsp",
    name="TestInstance",
    problem_type="GTSP",
    comment="Kleine Testinstanz",
    dimension=6,
    gtsp_sets=3,
    edge_weight_type="EXPLICIT",
    edge_weight_format="FULL_MATRIX",
    edge_weights=[
        [0, 10, 15, 20, 25, 30],
        [10, 0, 35, 25, 17, 28],
        [15, 35, 0, 30, 20, 22],
        [20, 25, 30, 0, 14, 19],
        [25, 17, 20, 14, 0, 16],
        [30, 28, 22, 19, 16, 0]
    ],
    gtsp_set_section=[
        [1, 2],
        [0, 4],
        [5, 3]
    ]
)


"""def create_env():
    # 1) Falls WLS-Variablen gesetzt sind → WLS verwenden
    if os.getenv("GRB_WLSACCESSID") and os.getenv("GRB_WLSSECRET") and os.getenv("GRB_WLSAPIURL"):
        return gp.Env()  

    # 2) Falls Cloud-Keys gesetzt sind → Cloud verwenden
    if os.getenv("GUROBI_ACCESS_ID") and os.getenv("GUROBI_SECRET_KEY"):
        env = gp.Env(empty=True)
        env.setParam("CloudAccessID", os.getenv("GUROBI_ACCESS_ID"))
        env.setParam("CloudSecretKey", os.getenv("GUROBI_SECRET_KEY"))
        pool = os.getenv("GUROBI_CLOUD_POOL")
        if pool:
            env.setParam("CloudPool", pool)
        env.start()
        return env

    # 3) Sonst: lokale Lizenz (gurobi.lic / GRB_LICENSE_FILE)
    return gp.Env()
"""


def find_subtour(edges, nodes):
    """
    edges: Liste (i, j) mit x_ij = 1
    nodes: Liste aktiver Knoten (Indices)
    """
    unvisited = set(nodes)
    best_tour = list(nodes)
    while unvisited:
        this_tour = []
        current = unvisited.pop()
        this_tour.append(current)
        while True:
            next_nodes = [j for (i, j) in edges if i == current and j in unvisited]
            if not next_nodes:
                break
            current = next_nodes[0]
            unvisited.remove(current)
            this_tour.append(current)
        if len(this_tour) < len(best_tour):
            best_tour = this_tour
    return best_tour

def subtour_elim_cb(model, where):
    if where == GRB.Callback.MIPSOL:
        x_vals = model.cbGetSolution(model._x)
        y_vals = model.cbGetSolution(model._y)

        active_nodes = [i for i in model._y.keys() if y_vals[i] > 0.5]
        if len(active_nodes) <= 1:
            return

        selected_edges = [
            (i, j) for (i, j) in model._x.keys()
            if x_vals[i, j] > 0.5 and i in active_nodes and j in active_nodes and i != j
        ]

        tour = find_subtour(selected_edges, active_nodes)

        if len(tour) < len(active_nodes):
            model.cbLazy(
                gp.quicksum(model._x[i, j] for i in tour for j in tour if i != j)
                <= len(tour) - 1
            )

def build_gtsp_model_from_instance(instance, env=None):
    cost = instance.edge_weights
    n = instance.dimension

    clusters = [[i for i in C] for C in instance.gtsp_set_section]

    if env is None:
        m = gp.Model("GTSP")
    else:
        m = gp.Model("GTSP", env=env)

    x = m.addVars(n, n, vtype=GRB.BINARY, name="x")
    y = m.addVars(n, vtype=GRB.BINARY, name="y")

    for i in range(n):
        x[i, i].ub = 0

    m.setObjective(
        gp.quicksum(cost[i][j] * x[i, j] for i in range(n) for j in range(n)),
        GRB.MINIMIZE
    )

    for c_idx, C in enumerate(clusters):
        m.addConstr(
            gp.quicksum(y[i] for i in C) == 1,
            name=f"cluster_{c_idx}"
        )

    for i in range(n):
        m.addConstr(
            gp.quicksum(x[i, j] for j in range(n) if j != i) == y[i],
            name=f"outdeg_{i}"
        )
        m.addConstr(
            gp.quicksum(x[j, i] for j in range(n) if j != i) == y[i],
            name=f"indeg_{i}"
        )

    for i in range(n):
        for j in range(n):
            if i != j:
                m.addConstr(x[i, j] <= y[i])
                m.addConstr(x[i, j] <= y[j])

    m._x = x
    m._y = y
    m._n = n
    m.Params.LazyConstraints = 1

    return m, x, y


def solve_gtsp_gurobi(instance, time_limit=None, mip_gap=None, run=None, t0=None):
    # Environment abhängig von Lizenz / API Keys erzeugen
    # env = create_env()

    m, x, y = build_gtsp_model_from_instance(instance)

    if time_limit is not None:
        m.Params.TimeLimit = time_limit
    if mip_gap is not None:
        m.Params.MIPGap = mip_gap

    m.optimize(subtour_elim_cb)

    # Falls keine Lösung gefunden wurde
    if m.SolCount == 0:
        # optional: auch das kannst du loggen, falls du willst
        if run is not None:
            log_best_solution(run, "Gurobi", instance.dimension, float("inf"))
        return None, None

    best_cost = m.ObjVal

    x_sol = m.getAttr(GRB.Attr.X, x)
    y_sol = m.getAttr(GRB.Attr.X, y)

    active_nodes = [i for i in range(instance.dimension) if y_sol[i] > 0.5]

    succ = {}
    for i in active_nodes:
        for j in active_nodes:
            if i != j and x_sol[i, j] > 0.5:
                succ[i] = j

    start = active_nodes[0]
    tour = [start]
    while True:
        nxt = succ[tour[-1]]
        if nxt == start:
            break
        tour.append(nxt)

    path_1based = [i + 1 for i in tour] + [tour[0] + 1]

    # ===== W&B-Logging einbauen (Option 2) =====
    if run is not None:
        # Versuche, wie bei Random Search zu normalisieren
        try:
            lower_bound = calculateLowerBoundSolutionCost(instance)
        except NameError:
            lower_bound = None

        if lower_bound and lower_bound != 0:
            normalized_cost = best_cost / lower_bound
            dim_for_log = lower_bound  # analog zu deinem RandomSearch-Aufruf
        else:
            normalized_cost = best_cost
            dim_for_log = instance.dimension

        log_best_solution(
            run=run,
            algo_name="Gurobi",
            instance_dimension=dim_for_log,
            normalized_best_cost=normalized_cost,
        )
    # ==============================

    return int(best_cost), path_1based



if __name__ == "__main__":
    cost, path = solve_gtsp_gurobi(instance, time_limit=60, mip_gap=0.01)
    print(f"Optimal Cost: {cost}")
    print(f"Tour Path: {path}")