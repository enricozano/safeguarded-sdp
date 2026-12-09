"""
Binary searches over the objective threshold mu.

bisect              plain bisection of [lo, hi] until hi - lo <= width (any query, any oracle)
calibrated_search   the paper's optimization-from-feasibility reduction: maximisation on
                    [-1, 1], initial query at mu = -1 (optional), every query at the
                    calibrated eta; certified interval S_obj [mu_lo - (kappa+2) eta, mu_hi]
min_threshold_search the portfolio calibration: minimisation threshold, bracket refined to
                    eps/2 with every query at eta = eps / (2 R_tr Gamma_port); certified
                    interval [mu_lo, mu_hi + eps/2]

A query returns a safeguard.FeasibilityResult (or, for baselines, a dict with key
"feasible"). A FeasibilityResult without a verdict stops the search: it is never counted
as feasible.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .calibration import calibrate


@dataclass
class Query:
    mu: float
    lo: float              # bracket before the query
    hi: float
    phase: str
    result: Any
    feasible: bool
    wall_s: float


@dataclass
class SearchResult:
    lo: float
    hi: float
    interval: tuple[float, float] | None    # certified interval for the optimum
    w: float
    eta: float | None
    queries: list[Query] = field(default_factory=list)
    retained: Any = None                    # result of the last feasible query (its state)


def verdict_of(result) -> bool:
    if isinstance(result, dict):
        return bool(result["feasible"])
    if result.verdict is None:
        raise RuntimeError(f"a query returned no verdict ({result.reason})")
    return result.feasible


def run_query(query, mu, lo, hi, phase, queries, log=None) -> Query:
    t0 = time.perf_counter()
    res = query(mu)
    q = Query(mu, lo, hi, phase, res, verdict_of(res), time.perf_counter() - t0)
    queries.append(q)
    if log is not None:
        log(q)
    return q


def bisect(query, lo, hi, width, *, feasible_moves="lo", queries=None, log=None):
    """Bisection until hi - lo <= width. feasible_moves="lo": a feasible mu raises lo
    (maximisation threshold); "hi": a feasible mu lowers hi (minimisation threshold).
    Returns (lo, hi, queries, last feasible result)."""
    queries = [] if queries is None else queries
    retained = None
    while hi - lo > width:
        mu = 0.5 * (lo + hi)
        q = run_query(query, mu, lo, hi, "bisect", queries, log)
        if q.feasible:
            retained = q.result
        if q.feasible == (feasible_moves == "lo"):
            lo = mu
        else:
            hi = mu
    return lo, hi, queries, retained


def calibrated_search(query, eps_opt: float, kappa_sens: float, S_obj: float = 1.0,
                      log=None, initial_query: bool = True) -> SearchResult:
    """Calibrated binary search of the reduction. `query(mu, eta)` decides threshold mu at
    tolerance eta. initial_query=False skips the check at mu = -1 (e.g. for the zero-diagonal
    QUBO, whose first bisection query mu = 0 is attained by the feasible state I/n)."""
    w, eta = calibrate(eps_opt, kappa_sens, S_obj)
    q_mu = lambda mu: query(mu, eta)                          # noqa: E731
    queries: list[Query] = []
    first = None
    if initial_query:
        first = run_query(q_mu, -1.0, -1.0, 1.0, "initial", queries, log)
        if not first.feasible:
            raise RuntimeError("threshold -1 is always feasible: the query oracle is unsound")
    lo, hi, queries, retained = bisect(q_mu, -1.0, 1.0, w, queries=queries, log=log)
    interval = (S_obj * (lo - (kappa_sens + 2.0) * eta), S_obj * hi)
    return SearchResult(lo, hi, interval, w, eta, queries,
                        retained or (first.result if first is not None else None))


def min_threshold_search(query, lo: float, hi: float, eps: float, eta: float,
                         queries=None, log=None) -> SearchResult:
    """Portfolio search. `query(mu)` runs at tolerance eta = eps / (2 R_tr Gamma_port); lo must
    be certified infeasible and hi feasible. Returns mu* in [lo, hi + eps/2]."""
    lo, hi, queries, retained = bisect(query, lo, hi, eps / 2.0, feasible_moves="hi",
                                       queries=queries, log=log)
    return SearchResult(lo, hi, (lo, hi + eps / 2.0), eps / 2.0, eta, queries, retained)
