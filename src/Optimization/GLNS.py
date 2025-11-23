
from pathlib import Path

from julia import Julia

from InputParsing.InstanceParser import readInstance
from Util.Dataclasses import calculateSolutionCost, validateSolution

jl = Julia(compiled_modules=False)

from julia import Main
print("Main imported:", Main)

from julia import GLNS


###### Checking if at last the Julia Connection works
Main.eval("""                 
function greet(name)
    return "Hello, " * name
end
""")
print(Main.greet("Welt"))
def gLargeNeighborhoodSearch (instance) -> tuple[int, list]:
    instance_path = str(Path(instance).resolve())
    print(instance_path)
    GLNS.solver(instance_path, trials=1, output = "tour.txt")
    cost = None
    tour = None
    with open("tour.txt", "r") as f:
        for line in f:
            if line.startswith("Tour Cost"):
                cost = int(line.split(":")[1].strip())
            elif line.startswith("Tour"):
                tour_str = line.split(":", 1)[1].strip()
                tour = [int(x) for x in tour_str.strip("[]").split(",")]
    tour = [node - 1 for node in tour]
    #cost = calculateSolutionCost(tour, readInstance(instance))
    return cost, tour
    #log_data_step(run, "Stochastic Local Search", instance, i, best_cost/lowerBound, instance.dimension, t0)

# result = gLargeNeighborhoodSearch("team-byte-robotics/src/Optimization/TSP_to_GTSP.tmp")  ### Problem Instance: 20kro124p
# cost, tour = result  
# print(f"Tour Cost: {cost}")
# print("Tour:", ", ".join(str(x) for x in tour))
#cost, tour = gLargeNeighborhoodSearch("/home/michael/PycharmProjects/QCP_Byte_Robotics/Dataset/DemoInstanceFile.tmp")
#print(cost)
#print(calculateSolutionCost(tour, readInstance(Path("/home/michael/PycharmProjects/QCP_Byte_Robotics/Dataset/DemoInstanceFile.tmp"))))