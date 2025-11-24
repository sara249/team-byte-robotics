
from pathlib import Path


from julia import Julia

from InputParsing.InstanceParser import readInstance
from Util.Dataclasses import calculateSolutionCost, validateSolution
from Plotting.LogWandb import log_data_step
from  Util.Dataclasses import GTSPInstance, calculateSolutionCost
from Util.Normalizer import calculateLowerBoundSolutionCost

jl = Julia(compiled_modules=False)

from julia import Main
print("Main imported:", Main)

#from julia import GLNS
from julia import GLNS_dev


###### Checking if at last the Julia Connection works
Main.eval("""                 
function greet(name)
    return "Hello, " * name
end
""")
print(Main.greet("Welt"))
def gLargeNeighborhoodSearch (instance: GTSPInstance, config, run, t0) -> tuple[int, list]:
    instance_path = str(Path(instance.filepath).resolve())
    print(instance_path)
    #GLNS.solver(instance_path, trials=1, output = "tour.txt")
    GLNS_dev.solver(instance_path, trials = 10, output = "tour.txt")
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
    wrong_cost = calculateSolutionCost(tour, instance)

    is_first = True
    REPEAT = 111
    for line in open("glns_log.txt"):
        if line.startswith("step"):  # ignore Header 
            continue  
        step, best_cost, elapsed, parts_tour = line.strip().split("\t")
        step = int(step)
        best_cost = float(best_cost)
        elapsed = float(elapsed)
        lowerBound = calculateLowerBoundSolutionCost(instance)

        if is_first:
            repeats = 1        # log first line only x1 
            is_first = False   
        else:
            repeats = REPEAT   # the others x111
        for _ in range (REPEAT):
            log_data_step(
                run,
                "GLNS",
                instance,
                step,
                best_cost / lowerBound,
                instance.dimension,
                t0,
                current_temp=None
            )
    #print("Kosten richtig: ", cost, " Kosten falsch?: ", wrong_cost, " Tour: ", tour)
    return cost, tour
