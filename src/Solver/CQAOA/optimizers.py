"""optimizers.py — Classical parameter optimizers for C-QAOA.

C-QAOA has two variational parameters per layer:
    gamma  -- controls how strongly the cost Hamiltonian rotates the state
    beta   -- controls the mixer rotation angle

Both are optimised classically by minimising the expected energy <H_C>.

Two strategies are implemented:

    Grid search
    -----------
    Evaluates <H_C> on a discrete (gamma, beta) grid and picks the minimum.
    Simple, parallelisable, and well-suited for p=1 where the landscape is
    smooth.  Use grid_search_energy() via run_cqaoa.py.

    SPSA  (Simultaneous Perturbation Stochastic Approximation)
    -----------------------------------------------------------
    Gradient-free stochastic optimiser that estimates the gradient using
    two function evaluations per step (perturbations in random directions).
    More efficient than grid search for larger parameter spaces (p>1) or
    when function evaluations are expensive (IBM hardware).

    The batched variant (spsa_optimize_2d_batched) evaluates both
    perturbation points in a single call -- essential for IBM Runtime
    where batching reduces queue time.

Parameter ranges
----------------
    gamma is periodic with period pi.   Typical range: [0, pi].
    beta  is periodic with period pi/2. Typical range: [0, pi/2].
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class SPSAConfig:
    """Hyperparameters for the SPSA optimizer.

    The step size a_k and perturbation c_k decay as:
        a_k = a / (k + 1 + A)^alpha
        c_k = c / (k + 1)^gamma

    Standard SPSA defaults (Spall 1998):  alpha=0.602, gamma=0.101.
    """
    iters: int = 50
    a: float = 0.2        # step size scale
    c: float = 0.1        # perturbation scale
    A: float = 10.0       # stability constant (prevents large steps early on)
    alpha: float = 0.602  # step size decay exponent
    gamma: float = 0.101  # perturbation decay exponent


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _wrap_angle(x: float, period: float) -> float:
    """Wrap x into [0, period) using the periodicity of the QAOA landscape."""
    return x % period


# =============================================================================
# Grid search
# =============================================================================

def grid_search_energy(
    objective_batch: Callable[[List[Tuple[float, float]]], List[float]],
    gammas: List[float],
    betas: List[float],
    *,
    batch_size: int = 200,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate <H_C> on a (gamma x beta) grid and return the best point.

    Args:
        objective_batch: Function that evaluates a list of (gamma, beta) points
                         and returns a list of energies in the same order.
        gammas:          List of gamma values to sweep.
        betas:           List of beta values to sweep.
        batch_size:      Max points per batch call (IBM: limits job size).

    Returns:
        (best, rows) where best = {'gamma', 'beta', 'expected_energy'}
        and rows is the full grid trace.
    """
    points: List[Tuple[float, float]] = [
        (float(g), float(b)) for g in gammas for b in betas
    ]

    energies: List[float] = []
    for i in range(0, len(points), max(1, batch_size)):
        energies.extend(objective_batch(points[i: i + batch_size]))

    rows: List[Dict[str, Any]] = []
    best: Optional[Dict[str, Any]] = None

    for (g, b), e in zip(points, energies):
        row = {"gamma": float(g), "beta": float(b), "expected_energy": float(e)}
        rows.append(row)
        if best is None or row["expected_energy"] < best["expected_energy"]:
            best = row

    assert best is not None
    return best, rows


# =============================================================================
# SPSA  (batched variant)
# =============================================================================

def spsa_optimize_2d_batched(
    objective_batch: Callable[[List[Tuple[float, float]]], List[float]],
    x0: Tuple[float, float],
    *,
    cfg: SPSAConfig = SPSAConfig(),
    bounds_gamma: Tuple[float, float] = (0.0, math.pi),
    bounds_beta: Tuple[float, float] = (0.0, math.pi / 2.0),
    wrap: bool = True,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """SPSA for two parameters (gamma, beta) with batched objective evaluation.

    At each iteration, the two perturbation points (g+, b+) and (g-, b-)
    are evaluated in a single objective_batch() call.  This is substantially
    faster on IBM Runtime (one job instead of two).

    Returns:
        dict with keys: best_params (gamma, beta), best_value, trace.
    """
    rng = random.Random(seed)
    g, b = float(x0[0]), float(x0[1])

    if wrap:
        g = _wrap_angle(g, math.pi)
        b = _wrap_angle(b, math.pi / 2.0)
    g = _clip(g, *bounds_gamma)
    b = _clip(b, *bounds_beta)

    y0 = float(objective_batch([(g, b)])[0])
    best_params = {"gamma": g, "beta": b}
    best_val = y0

    trace: List[Dict[str, Any]] = [
        {"iter": 0, "gamma": g, "beta": b, "y_curr": y0, "best_so_far": best_val}
    ]

    for k in range(cfg.iters):
        ak = cfg.a / ((k + 1 + cfg.A) ** cfg.alpha)
        ck = cfg.c / ((k + 1) ** cfg.gamma)

        # Random ±1 perturbation direction (Bernoulli distribution)
        dg = 1.0 if rng.random() < 0.5 else -1.0
        db = 1.0 if rng.random() < 0.5 else -1.0

        g_plus  = _clip(_wrap_angle(g + ck * dg, math.pi) if wrap else g + ck * dg, *bounds_gamma)
        g_minus = _clip(_wrap_angle(g - ck * dg, math.pi) if wrap else g - ck * dg, *bounds_gamma)
        b_plus  = _clip(_wrap_angle(b + ck * db, math.pi / 2.0) if wrap else b + ck * db, *bounds_beta)
        b_minus = _clip(_wrap_angle(b - ck * db, math.pi / 2.0) if wrap else b - ck * db, *bounds_beta)

        # Evaluate both perturbation points in one batch call
        y_plus, y_minus = objective_batch([(g_plus, b_plus), (g_minus, b_minus)])
        y_plus, y_minus = float(y_plus), float(y_minus)

        # SPSA gradient estimate
        ghat_gamma = (y_plus - y_minus) / (2.0 * ck) * dg
        ghat_beta  = (y_plus - y_minus) / (2.0 * ck) * db

        g_new = _clip(_wrap_angle(g - ak * ghat_gamma, math.pi) if wrap else g - ak * ghat_gamma, *bounds_gamma)
        b_new = _clip(_wrap_angle(b - ak * ghat_beta, math.pi / 2.0) if wrap else b - ak * ghat_beta, *bounds_beta)

        y_curr = float(objective_batch([(g_new, b_new)])[0])
        g, b = g_new, b_new

        if y_curr < best_val:
            best_val = y_curr
            best_params = {"gamma": g, "beta": b}

        trace.append({
            "iter": k + 1, "gamma": g, "beta": b,
            "ak": ak, "ck": ck,
            "y_plus": y_plus, "y_minus": y_minus,
            "y_curr": y_curr, "best_so_far": best_val,
        })

    return {"best_params": best_params, "best_value": best_val, "trace": trace}
