import gurobipy as gp
from gurobipy import GRB

# Modell anlegen
m = gp.Model("mein_modell")

# Variablen
x = m.addVar(name="x", lb=0)
y = m.addVar(name="y", lb=0)

# Zielfunktion: max 3x + 4y
m.setObjective(3 * x + 4 * y, GRB.MAXIMIZE)

# Nebenbedingungen
m.addConstr(2 * x +   y <= 10, name="c1")
m.addConstr(  x + 2 * y <= 15, name="c2")

# Lösen
m.optimize()

# Lösung auslesen
if m.status == GRB.OPTIMAL:
    print("Optimum:", m.objVal)
    print("x =", x.X)
    print("y =", y.X)
