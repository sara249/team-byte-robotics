# QAOA/optimizers.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Any, Optional
import math
import random


@dataclass
class SPSAConfig:
    iters: int = 50
    a: float = 0.2         # step size scale
    c: float = 0.1         # perturbation scale
    A: float = 10.0        # stability constant
    alpha: float = 0.602   # step decay
    gamma: float = 0.101   # perturbation decay
    seed: int = 123
    eval_repeats: int = 1  # average multiple evaluations per point (noise reduction)


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _wrap_angle(x: float, period: float) -> float:
    # keep in [0, period)
    y = x % period
    return y


def spsa_optimize_2d(
    objective: Callable[[float, float], float],
    init_gamma: float,
    init_beta: float,
    *,
    bounds_gamma: Tuple[float, float] = (0.0, math.pi),
    bounds_beta: Tuple[float, float] = (0.0, math.pi / 2.0),
    wrap: bool = True,
    cfg: SPSAConfig = SPSAConfig(),
) -> Dict[str, Any]:
    """
    SPSA optimizer for 2 parameters (gamma, beta).

    objective(gamma, beta) -> scalar to minimize (e.g., expected_energy)

    Returns dict with:
      - best_params, best_value
      - trace: list of dicts per iteration
    """
    rng = random.Random(cfg.seed)

    g = float(init_gamma)
    b = float(init_beta)

    best_val: Optional[float] = None
    best_params = {"gamma": g, "beta": b}

    trace: List[Dict[str, Any]] = []

    def eval_avg(gamma: float, beta: float) -> float:
        vals = []
        for _ in range(max(1, int(cfg.eval_repeats))):
            vals.append(float(objective(gamma, beta)))
        return sum(vals) / len(vals)

    for k in range(cfg.iters):
        ak = cfg.a / ((k + 1 + cfg.A) ** cfg.alpha)
        ck = cfg.c / ((k + 1) ** cfg.gamma)

        # Bernoulli ±1 perturbations
        dg = 1.0 if rng.random() < 0.5 else -1.0
        db = 1.0 if rng.random() < 0.5 else -1.0

        g_plus = g + ck * dg
        b_plus = b + ck * db
        g_minus = g - ck * dg
        b_minus = b - ck * db

        if wrap:
            g_plus = _wrap_angle(g_plus, math.pi)
            g_minus = _wrap_angle(g_minus, math.pi)
            b_plus = _wrap_angle(b_plus, math.pi / 2.0)
            b_minus = _wrap_angle(b_minus, math.pi / 2.0)

        g_plus = _clip(g_plus, *bounds_gamma)
        g_minus = _clip(g_minus, *bounds_gamma)
        b_plus = _clip(b_plus, *bounds_beta)
        b_minus = _clip(b_minus, *bounds_beta)

        y_plus = eval_avg(g_plus, b_plus)
        y_minus = eval_avg(g_minus, b_minus)

        # gradient estimate (delta^{-1} == delta for ±1)
        ghat_gamma = (y_plus - y_minus) / (2.0 * ck) * dg
        ghat_beta = (y_plus - y_minus) / (2.0 * ck) * db

        # update
        g = g - ak * ghat_gamma
        b = b - ak * ghat_beta

        if wrap:
            g = _wrap_angle(g, math.pi)
            b = _wrap_angle(b, math.pi / 2.0)

        g = _clip(g, *bounds_gamma)
        b = _clip(b, *bounds_beta)

        y_curr = eval_avg(g, b)

        if best_val is None or y_curr < best_val:
            best_val = y_curr
            best_params = {"gamma": g, "beta": b}

        trace.append({
            "iter": k,
            "gamma": g,
            "beta": b,
            "ak": ak,
            "ck": ck,
            "y_plus": y_plus,
            "y_minus": y_minus,
            "y_curr": y_curr,
            "best_so_far": best_val,
        })

    return {
        "best_params": best_params,
        "best_value": best_val,
        "trace": trace,
    }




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
    """SPSA optimizer for 2D parameters (gamma, beta) with batched objective evaluation.

    Unlike spsa_optimize_2d(), this evaluates (g_plus,b_plus) and (g_minus,b_minus)
    together in one call via objective_batch(), which is substantially faster on
    IBM backends (EstimatorV2), and also reduces scheduling/queue overhead.

    objective_batch(points) must return a list of energies in the same order.

    Returns:
        dict with keys: best_params, best_value, trace
    """

    rng = random.Random(seed)
    g, b = float(x0[0]), float(x0[1])

    if wrap:
        g = _wrap_angle(g, math.pi)
        b = _wrap_angle(b, math.pi / 2.0)
    g = _clip(g, *bounds_gamma)
    b = _clip(b, *bounds_beta)

    # Evaluate initial
    y0 = float(objective_batch([(g, b)])[0])
    best_params = {"gamma": g, "beta": b}
    best_val = y0

    trace: List[Dict[str, Any]] = []
    trace.append({"iter": 0, "gamma": g, "beta": b, "y_curr": y0, "best_so_far": best_val})

    for k in range(cfg.iters):
        ak = cfg.a / ((k + 1 + cfg.A) ** cfg.alpha)
        ck = cfg.c / ((k + 1) ** cfg.gamma)

        dg = 1.0 if rng.random() < 0.5 else -1.0
        db = 1.0 if rng.random() < 0.5 else -1.0

        g_plus = g + ck * dg
        b_plus = b + ck * db
        g_minus = g - ck * dg
        b_minus = b - ck * db

        if wrap:
            g_plus = _wrap_angle(g_plus, math.pi)
            g_minus = _wrap_angle(g_minus, math.pi)
            b_plus = _wrap_angle(b_plus, math.pi / 2.0)
            b_minus = _wrap_angle(b_minus, math.pi / 2.0)

        g_plus = _clip(g_plus, *bounds_gamma)
        g_minus = _clip(g_minus, *bounds_gamma)
        b_plus = _clip(b_plus, *bounds_beta)
        b_minus = _clip(b_minus, *bounds_beta)

        y_plus, y_minus = objective_batch([(g_plus, b_plus), (g_minus, b_minus)])
        y_plus = float(y_plus)
        y_minus = float(y_minus)

        ghat_gamma = (y_plus - y_minus) / (2.0 * ck) * dg
        ghat_beta = (y_plus - y_minus) / (2.0 * ck) * db

        g_new = g - ak * ghat_gamma
        b_new = b - ak * ghat_beta

        if wrap:
            g_new = _wrap_angle(g_new, math.pi)
            b_new = _wrap_angle(b_new, math.pi / 2.0)

        g_new = _clip(g_new, *bounds_gamma)
        b_new = _clip(b_new, *bounds_beta)

        y_curr = float(objective_batch([(g_new, b_new)])[0])

        g, b = g_new, b_new

        if y_curr < best_val:
            best_val = y_curr
            best_params = {"gamma": g, "beta": b}

        trace.append(
            {
                "iter": k + 1,
                "gamma": g,
                "beta": b,
                "ak": ak,
                "ck": ck,
                "y_plus": y_plus,
                "y_minus": y_minus,
                "y_curr": y_curr,
                "best_so_far": best_val,
            }
        )

    return {"best_params": best_params, "best_value": best_val, "trace": trace}
