
from pathlib import Path


from julia import Julia

from InputParsing.InstanceParser import readInstance
from Util.Dataclasses import calculateSolutionCost, validateSolution
from Plotting.LogWandb import log_data_step,log_best_solution
from  Util.Dataclasses import GTSPInstance, calculateSolutionCost
from Util.Normalizer import calculateLowerBoundSolutionCost
from Util.Randomizer import Randomizer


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
#print(Main.greet("Welt"))
def gLargeNeighborhoodSearch (instance: GTSPInstance, config, run, t0) -> tuple[int, list]:
    instance_path = str(Path(instance.filepath).resolve())
    current_seed = Randomizer.getSeed()
    #GLNS.solver(instance_path, trials=1000, output = "tour.txt")
    cost, tour = GLNS_dev.solver(instance_path, trials = 10, seed=current_seed)
    lowerBound = calculateLowerBoundSolutionCost(instance)
    print("Die Lowerbound: ", lowerBound)

    is_first = True
    REPEAT = 111
    lowerBound = calculateLowerBoundSolutionCost(instance)
    for line in open("glns_log.txt"):
        if line.startswith("step"):  # ignore Header 
            continue  
        step, best_cost, elapsed, parts_tour = line.strip().split("\t")
        step = int(step)
        best_cost = float(best_cost)
        elapsed = float(elapsed)
        if is_first:
            repeats = 1        # log first line only x1 
            is_first = False   
        else:
            repeats = REPEAT   # the others x111
        for _ in range (repeats):
            log_data_step(
                run,
                "GLNS",
                instance,
                step,
                best_cost / lowerBound,
                current_temp=None
            )
    log_best_solution(run, "GLNS", instance.dimension, cost/lowerBound)
    return cost, tour
