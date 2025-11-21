#TODO 
#Login to Wand in Browser
#pip install wandb
#API key
import random
import time
import wandb
from typing import List, Tuple
import os
from dotenv import load_dotenv

load_dotenv()  # Load variables from .env
api_key = os.getenv("API_KEY")

wandb.login(key=api_key, relogin=True)

def initialize_run_wandb(config, algo_name, group):

    run =wandb.init(
        project="qcp-byte-robotics-team-project",
        entity="qcp-byte-robotics-team",
        config=config,
        name=f"{algo_name}",
        group=f"{group}",
        job_type="eval"
    )
    return run


def log_data_step(run, algo_name, problem, step, current_cost, size, t0, current_temp = None):
    run.log({
        "algorithm": algo_name,
        "instance": problem.name,
        "step": step,
        "dimension": size,
        "normalized_current_best_cost": current_cost,
        "time_elapsed": time.time() - t0,
        "current_temp_sa" : current_temp
    })


def log_table(group, config, *algorithmData: Tuple[str, List[Tuple]]):
    run = wandb.init(
            project="qcp-byte-robotics-team-project",
            entity="qcp-byte-robotics-team",
            config=config,
            name=f"runs_data_table",
            group=f"{group}",
            job_type="eval"
        )

    table = wandb.Table(columns=[
        "algorithm", "problem_dimension", "normalized_best_cost"
    ])

    for algorithm, data_points in algorithmData:
        for cost, dimension in data_points:
            table.add_data(algorithm, dimension, cost)

    wandb.log({"algorithm_results_table": table})

    run.finish()


    