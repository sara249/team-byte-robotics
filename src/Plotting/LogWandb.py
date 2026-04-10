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
#api_key = os.getenv("API_KEY")
#wandb.login(key=api_key, relogin=True)

def initialize_run_wandb(config, algo_name, group):

    wandb_run =wandb.init(
        project="qcp-byte-robotics-team-project",
        entity="qcp-byte-robotics-team",
        config=config,
        name=f"{algo_name}",
        group=f"{group}",
        job_type="eval"
    )
    return wandb_run


def log_data_step(wandb_run, algo_name, instance, step, current_cost, current_temp = None):
    wandb_run.log({
        "algorithm": algo_name,
        "instance": instance.name,
        "step": step,
        "normalized_current_best_cost": current_cost,
        "current_temp_sa" : current_temp
    })


def log_table(group, config, *algorithmData: Tuple[str, List[Tuple]]):
    wandb_run = wandb.init(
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

    wandb_run.finish()


def log_best_solution(wandb_run, algo_name, instance_dimension, normalized_best_cost):
    wandb_run.log({
        "algorithm": algo_name,
        "instance_dimension": instance_dimension,
        "normalized_best_cost": normalized_best_cost
    })