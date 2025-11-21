import os
from pathlib import Path

ITERATION_LIMIT = 1000
DATASET_PATH = Path(__file__).parent.parent / "Dataset"
RANDOM_SAMPLED_INSTANCES = DATASET_PATH / "RandomSampled"
ASYMMETRIC_PATH = DATASET_PATH / "GTSP_asymmetric"
INITIAL_TEMPERATURE = 100