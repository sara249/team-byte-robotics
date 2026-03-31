"""SolverInterface.py — Abstract base class for all GTSP solvers.

Every solver in the pipeline inherits from SolverInterface and implements solve().
The Luna Quantum / D-Wave sampling logic lives in DirectGTSPQuboSolver where it belongs.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from Util.Dataclasses import GTSPInstance


class SolverInterface(ABC):

    INF = 10 ** 9

    @abstractmethod
    def solve(
        self,
        instance: GTSPInstance,
        penalty: float,
        config,
    ) -> Tuple[List[int], float, Optional[float], Optional[float]]:
        """Run the solver on a GTSP instance.

        Returns:
            tour            -- list of chosen node indices (length K)
            cost            -- GTSP tour cost
            classical_time  -- seconds spent on classical computation
            quantum_time    -- seconds spent on quantum hardware (0 if classical)
        """
        pass
