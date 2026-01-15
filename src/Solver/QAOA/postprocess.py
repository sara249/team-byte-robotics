from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .decoding import bitstring_to_xvec, decode_step_node
from .feasibility import feasible_rate_from_counts, feasibility_report_step_cluster

from Util.Dataclasses import calculateSolutionCost
from InputParsing.InstanceParser import readInstance

from pathlib import Path



def ising_energy_from_bitstring(
    ising: Any,
    bitstring: str,
    *,
    bit_order: str = "qiskit",
) -> float:
    """Compute Ising energy E(z)=offset + sum h_i z_i + sum J_ij z_i z_j from a measured bitstring.

    Assumes:
      - ising.h is dict[int,float]
      - ising.J is dict[(i,j),float] with i<j
      - ising.offset is float
      - z_i = +1 if bit=0, z_i = -1 if bit=1  (standard QAOA measurement convention)
    """
    x = bitstring_to_xvec(bitstring, int(ising.n), bit_order=bit_order)
    # z = 1 - 2x
    z = [1 - 2 * xi for xi in x]
    e = float(getattr(ising, "offset", 0.0))
    for i, h in getattr(ising, "h", {}).items():
        e += float(h) * float(z[int(i)])
    for (i, j), Jij in getattr(ising, "J", {}).items():
        ii, jj = int(i), int(j)
        e += float(Jij) * float(z[ii]) * float(z[jj])
    return float(e)


@dataclass(frozen=True)
class PostprocessResult:
    feasible_rate: Optional[float]
    best_feasible_bitstring: Optional[str]
    best_feasible_energy: Optional[float]
    best_feasible_chosen_nodes: Optional[List[int]]
    best_feasible_tour_cost: Optional[float]


def best_feasible_by_energy(
    counts: Dict[str, int],
    *,
    ising: Any,
    n_nodes: int,
    n_steps: int,
    clusters: Optional[Sequence[Sequence[int]]] = None,
    bit_order: str = "qiskit",
) -> Tuple[Optional[str], Optional[float], Optional[List[int]]]:
    """Pick the feasible sample with minimum Ising energy."""
    best_key: Optional[str] = None
    best_e: Optional[float] = None
    best_nodes: Optional[List[int]] = None

    for key in counts.keys():
        rep = feasibility_report_step_cluster(
            key, n_nodes=n_nodes, n_steps=n_steps, clusters=clusters, bit_order=bit_order
        )
        ok = rep.is_step_onehot and (rep.is_cluster_once in (None, True))
        if not ok:
            continue
        e = ising_energy_from_bitstring(ising, key, bit_order=bit_order)
        if best_e is None or e < best_e:
            best_e = float(e)
            best_key = key
            best_nodes = decode_step_node(key, n_nodes=n_nodes, n_steps=n_steps, bit_order=bit_order).chosen_node_per_step

    return best_key, best_e, best_nodes


def postprocess_counts_step_cluster(
    counts: Dict[str, int],
    *,
    ising: Any,
    n_nodes: int,
    n_steps: int,
    clusters: Optional[Sequence[Sequence[int]]] = None,
    bit_order: str = "qiskit",
    source_file: Optional[str] = None,   # <-- neu (Pfad zur .tmp)
) -> PostprocessResult:
    """Compute feasible rate and best feasible sample (by Ising energy)."""
    if n_nodes <= 0 or n_steps <= 0:
        return PostprocessResult(None, None, None, None, None)

    fr = feasible_rate_from_counts(
        counts, n_nodes=n_nodes, n_steps=n_steps, clusters=clusters, bit_order=bit_order
    )
    best_key, best_e, best_nodes = best_feasible_by_energy(
        counts, ising=ising, n_nodes=n_nodes, n_steps=n_steps, clusters=clusters, bit_order=bit_order
    )

    tour_cost: Optional[float] = None
    if source_file and best_nodes is not None:
        inst = readInstance(Path(source_file))
        tour_cost = float(calculateSolutionCost(best_nodes, inst))

    return PostprocessResult(
        feasible_rate=float(fr),
        best_feasible_bitstring=best_key,
        best_feasible_energy=best_e,
        best_feasible_chosen_nodes=best_nodes,
        best_feasible_tour_cost=tour_cost,
    )
