from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any, Optional
from Util.Dataclasses import GTSPInstance

class SolverInterface(ABC):
    INF = 10 ** 9
    reads = 10
    @abstractmethod
    def solve(
        self,
        instance: GTSPInstance,
        penalty: float,
        config,
        wandb_run
    ) -> Tuple[list, float, Optional[float], Dict[str, Any]]:
        """
        Returns:
          tour   : GTSP tour (list of node indices)
          cost   : GTSP cost
        """
        pass

    @staticmethod
    def decode_tour(sample, weightMatrix):
        """
        sample: dict like {'x_0_0':1, 'x_0_1':0, ...}
        Return: tour, costs
        """
        #print ("WEIGHT", weightMatrix)
        #print("SAMPLE", sample)
        N = len(weightMatrix)
        pos_to_city = [None] * N

        for name, val in sample.items():
            if not name.startswith("x_") or val == 0:
                continue
            _, i, j = name.split("_")
            i, j = int(i), int(j)
            pos_to_city[j] = i

        tour = pos_to_city
        cost = 0.0
        for k in range(N - 1):
            cost += weightMatrix[tour[k]][tour[k + 1]]
        cost += weightMatrix[tour[-1]][tour[0]]

        return tour, cost
