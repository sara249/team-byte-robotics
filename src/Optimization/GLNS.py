
from pathlib import Path

from julia import Julia

from Plotting.LogWandb import log_data_step,log_best_solution
from  Util.Dataclasses import GTSPInstance
from Util.Normalizer import calculateLowerBoundSolutionCost
from Util.Randomizer import Randomizer


jl = Julia(compiled_modules=False)

from julia import Main
print("Main imported:", Main)

from julia import GLNS_dev

def gLargeNeighborhoodSearch (instance: GTSPInstance, config, wandb_run) -> tuple[int, list]:
    """
    Calls GLNS_dev with the path to the current instance, reads the generated log files, 
    and returns the logs in the correct format for further processing.
    """
    instance_path = str(Path(instance.filepath).resolve())
    current_seed = Randomizer.getSeed()
    cost, tour = GLNS_dev.solver(instance_path, trials = 1000, seed=current_seed)
    lowerBound = calculateLowerBoundSolutionCost(instance)
    logs = []
    last_log = None
    with open("glns_log.txt") as f:
        for line in f:            
            if line.startswith("step"):
                continue
            step, best_cost = line.strip().split("\t")
            step = int(step)
            best_cost = float(best_cost)

            log_tuple = (step, best_cost)
            logs.append(log_tuple)
            last_log = log_tuple

    if last_log is None:    #### if there are no logs at all
        print("There are no logs for GLNS")

    while len(logs) < 1000:
        prev_step, best_cost = last_log
        new_step = prev_step + 1  
        new_log = (new_step, best_cost)

        logs.append(new_log)
        last_log = new_log

    for step, best_cost in logs:
        log_data_step(
            wandb_run,
            "GLNS",
            instance,
            step,
            best_cost / lowerBound,
            current_temp=None
        )
    log_best_solution(wandb_run, "GLNS", instance.dimension, cost/lowerBound)
    return cost, tour

def gLargeNeighborhoodSearch_simple(instance: GTSPInstance) -> tuple[int, list]:
    """
    Minimal GLNS wrapper.
    Calls GLNS_dev.solver and returns (cost, tour).
    No logging, no config, no side effects.
    """
    instance_path = str(Path(instance.filepath).resolve())
    current_seed = Randomizer.getSeed()

    instance_path = str(Path(instance.filepath).resolve())
    current_seed = Randomizer.getSeed()
    cost, tour = GLNS_dev.solver(instance_path, trials = 10000, seed=current_seed)
    logs = []
    with open("glns_log.txt") as f:
        for line in f:
            if line.startswith("step"):
                continue
            step, best_cost = line.strip().split("\t")
            step = int(step)
            best_cost = float(best_cost)

            log_tuple = (step, best_cost)
            logs.append(log_tuple)
            last_log = log_tuple

    tour = [int(node -1) for node in tour]

    return cost, tour