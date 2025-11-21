#TODO 
#Login to Wand in Browser
#pip install wandb
#API key
import random
import time
import wandb
from typing import List, Tuple

from Util.ConfigLoader import load_config

wandb.login(key="578222497c04c855331ed3055e8e093e8e7cef89", relogin=True)
group = "test_table_2"

def initialize_run_wandb(config, algo_name):

    run =wandb.init(
        project="qcp-byte-robotics",
        entity="s-juarez",
        config=config,
        name=f"{algo_name}",
        group=f"{group}",
        job_type="eval"
    )
    return run

'''def log_data_alg(run, algo_name, problem, size, normalized_cost):
    run.log({
        "algorithm": algo_name,            # string — usable for grouping
        "instance": problem.name,          # identify GTSP instance
        "dimension": size,                 # GTSP dimension
        "normalized_cost": normalized_cost, # main metric
    })'''

def log_data_step(run, algo_name, problem, step, current_cost, size, t0):
    run.log({
        "algorithm": algo_name,
        "instance": problem.name,
        "step": step,
        "dimension": size,
        "normalized_current_best_cost": current_cost,
        "time_elapsed": time.time() - t0
    })



#TODO funciton below is nbot loggind wandb properly, delete
def log_table(config, *algorithmData: Tuple[str, List[Tuple]]):
    run = wandb.init(
            project="qcp-byte-robotics",
            entity="s-juarez",
            config=config,
            name=f"runs_data_log",
            group=f"{group}",
            job_type="eval"
        )

    table = wandb.Table(columns=[
        "run_id", "algorithm", "problem_dimension", "normalized_cost"
    ])

    for algorithm_label, data_points in algorithmData:
        for cost, dimension in data_points:
            table.add_data(run.name, algorithm_label, dimension, cost)

    wandb.log({"algorithm_results_table": table})

    run.finish()


    