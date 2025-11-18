import os
from pathlib import Path

ITERATION_LIMIT = 1000
DATASET_PATH = Path(__file__).parent.parent / "Dataset"
RANDOM_SAMPLED_INSTANCES = DATASET_PATH / "RandomSampled"
INITIAL_TEMPERATURE = 100