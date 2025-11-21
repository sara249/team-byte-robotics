import os, sys
print("=== DEBUG ===")
print("sys.executable:", sys.executable)
print("cwd:", os.getcwd())
print("sys.path[0:5]:", sys.path[0:5])
print("JULIA_BINDIR:", os.environ.get("JULIA_BINDIR"))
print("PYTHON:", os.environ.get("PYTHON"))
print("=============")


from pathlib import Path

from julia import Julia


jl = Julia(compiled_modules=False)

from julia import Main
print("Main imported:", Main)

from julia import GLNS
print("GLNS imported:", GLNS)


Main.eval("""                 
function greet(name)
    return "Hello, " * name
end
""")
print(Main.greet("Welt"))
def gLargeNeighborhoodSearch (instance) -> tuple[int, list]:
    instance_path = str(Path(instance).resolve())
    print(instance_path)
    GLNS.solver(instance_path, trials=20, output = "tour.txt")
    cost = None
    tour = None
    with open("tour.txt", "r") as f:
        for line in f:
            if line.startswith("Tour Cost"):
                cost = int(line.split(":")[1].strip())
            elif line.startswith("Tour"):
                tour_str = line.split(":", 1)[1].strip()
                tour = [int(x) for x in tour_str.strip("[]").split(",")]
    return cost, tour  

# result = gLargeNeighborhoodSearch("team-byte-robotics/src/Optimization/TSP_to_GTSP.tmp")  ### Problem Instance: 20kro124p
# cost, tour = result  
# print(f"Tour Cost: {cost}")
# print("Tour:", ", ".join(str(x) for x in tour))