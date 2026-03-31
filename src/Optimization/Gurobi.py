import gurobipy as gp
from gurobipy import GRB
import os
from  Util.Dataclasses import GTSPInstance
from Util.Normalizer import calculateLowerBoundSolutionCost
from Plotting.LogWandb import log_best_solution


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
    """
    Gurobi lazy-constraint callback to eliminate subtours in TSP/VRP-type models.
    On each incumbent solution (MIPSOL), it detects subtours among active nodes
    using `find_subtour` and adds a lazy constraint to cut off any proper subtour.
    """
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
    """
    Build a Gurobi model for a Generalized TSP (GTSP) instance with cluster constraints.
    Creates binary edge variables x and node-selection variables y, enforces exactly
    one selected node per cluster, degree constraints, and returns (model, x, y).
    """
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
        x[i, i].setAttr("ub", 0)

    for i in range(n):
        for j in range(n):
            if i != j and cost[i][j] == 0:
                x[i, j].setAttr("ub", 0)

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


def solve_gtsp_gurobi(instance, time_limit=None, mip_gap=None, wandb_run=None):
    """
    Solve a GTSP instance with Gurobi using subtour-elimination callbacks.
    Builds the GTSP model, applies optional time/MIP gap limits, extracts the
    resulting tour and cost, logs the solution quality, and returns (cost, tour).
    """
    m, x, y = build_gtsp_model_from_instance(instance)

    if time_limit is not None:
        m.Params.TimeLimit = time_limit
    if mip_gap is not None:
        m.Params.MIPGap = mip_gap

    m.optimize(subtour_elim_cb)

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

    path_1based = [i + 1 for i in tour]

    lower_bound = calculateLowerBoundSolutionCost(instance)
    #log_best_solution(wandb_run, "Gurobi", instance.dimension, int(best_cost)/lower_bound)

    return int(best_cost), path_1based