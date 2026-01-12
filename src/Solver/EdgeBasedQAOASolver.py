from typing import Tuple, Dict, Any, Optional

from QuantumOptimization.QAOAForEdgeBased import run_qaoa
from Util.Dataclasses import GTSPInstance
from .SolverInterface import SolverInterface

from QuantumOptimization.Noon_Bean import transform_instance


class EdgeBasedQAOASolver(SolverInterface):

    def solve(self, instance, penalty, config, wandb_run):

        pass