"""
The solvers compared in the paper, each as one feasibility query, and the searches that
turn feasibility queries into the optimum of an SDP.

    safeguarded_lbfgs(problem, eta)   the safeguarded algorithm with the SciPy L-BFGS-B proposal
    calibrated_search(C, eps)         the calibrated binary search for the uniform-diagonal QUBO SDPs
    hu(C, mu, eps)                    Hamiltonian Updates (vendored, unmodified)
    binary_search(...)                plain bisection: Henze et al.'s protocol for HU

The searches themselves are in safeguarded_sdp/search.py; this module only adds the CSV
records and the printed lines.

Every query returns a record (dict) with its verdict and its cost in Gibbs-dual
evaluations (n_oracle).
"""
from __future__ import annotations

import contextlib
import importlib
import io
import os
import sys

import numpy as np

from safeguarded_sdp import search
from safeguarded_sdp.calibration import kappa_sens_qubo, s_obj
from safeguarded_sdp.encoding import UniformDiagonalDual
from safeguarded_sdp.proposals import (ClippedNewtonProposal, GradientDescentProposal,
                                       NesterovProposal, NewtonProposal, ScipyLBFGSProposal)
from safeguarded_sdp.qubo import require_zero_diagonal
from safeguarded_sdp.safeguard import decide_feasibility

BENCHMARK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# safeguarded solvers: name -> proposal rule. lbfgs_scipy is the rule of the paper's
# experiments; the others are compared with it, and with HU, on the same instances.
PROPOSAL_RULES = {"lbfgs_scipy": ScipyLBFGSProposal, "newton": NewtonProposal,
                  "nesterov": NesterovProposal, "gd": GradientDescentProposal,
                  "clipped_newton": ClippedNewtonProposal}
SAFEGUARDED_SOLVERS = tuple(PROPOSAL_RULES)
MAX_STEPS = 1_000_000  # safety net per query (a query reaching it has no verdict); the slow
                       # first-order rules can need more than 50000 steps at the smallest eta


# ----------------------------------------------------------------------------- safeguarded

def record(r) -> dict:
    """CSV record of one query result: a safeguard.FeasibilityResult or an HU dict."""
    if isinstance(r, dict):
        return dict(r)
    return {
        "feasible": r.feasible, "verdict": r.verdict or "uncertified", "reason": r.reason,
        "n_oracle": r.n_evals, "n_iter": r.n_proposals + r.n_hu, "n_updates": r.n_updates,
        "n_prop_attempts": r.n_proposals, "n_prop_accepted": r.n_accepted,
        "n_fallback": r.n_hu, "n_hessians": getattr(r, "n_hessians", 0), "grad_inf": r.grad_inf, "U_final": r.U,
        "lam_l1": float(np.abs(r.lam).sum()),
    }


def safeguarded_query(problem, eta, solver="lbfgs_scipy"):
    """One feasibility query at tolerance eta: the safeguarded algorithm with the proposal rule
    `solver` (a fresh rule per query). Hessians used by the Newton rules are not counted as
    Gibbs-dual evaluations; they are recorded as n_hessians."""
    rule = PROPOSAL_RULES[solver]()
    r = decide_feasibility(problem, eta, rule, max_steps=MAX_STEPS)
    r.n_hessians = getattr(rule, "n_hessians", 0)
    return r


def safeguarded_lbfgs(problem, eta):
    """One feasibility query at tolerance eta: safeguarded algorithm + SciPy L-BFGS-B proposal."""
    return safeguarded_query(problem, eta, "lbfgs_scipy")


def records(queries, query_eps=None) -> list[dict]:
    """CSV rows of a list of search.Query."""
    rows = []
    for i, q in enumerate(queries, 1):
        row = {**record(q.result), "q": i, "phase": q.phase, "mu": q.mu, "lo_before": q.lo,
               "hi_before": q.hi, "wall_s": round(q.wall_s, 4)}
        if query_eps is not None:
            row["query_eps"] = query_eps
        rows.append(row)
    return rows


def logger(log):
    """search.Query -> one printed line."""
    if log is None:
        return None
    count = [0]

    def line(q):
        count[0] += 1
        r = record(q.result)
        log(f"  q{count[0]:>2} {q.phase:7s} mu={q.mu:+.6f} {r.get('verdict', ''):10s} "
            f"oracle={r.get('n_oracle', '')!s:>7} {q.wall_s:8.2f}s")
    return line


def calibrated_search(C, eps, log=None, solver="lbfgs_scipy"):
    """Calibrated binary search for the QUBO relaxation, every query decided by the safeguarded
    algorithm with proposal rule `solver` on the direct encoding (zero-diagonal C, so no slack
    qubit is needed: see safeguarded_sdp/qubo.py). Returns (lo, hi, records, (cert_lo, cert_hi))."""
    C = require_zero_diagonal(C)
    res = search.calibrated_search(lambda mu, eta: safeguarded_query(UniformDiagonalDual(C, mu), eta, solver),
                                   eps, kappa_sens_qubo(C), s_obj(1.0, np.linalg.norm(C, 2)),
                                   log=logger(log), initial_query=False)
    return res.lo, res.hi, records(res.queries, res.eta), res.interval


def binary_search(query, lo, hi, width, log=None):
    """Plain bisection to `width` (Henze et al.'s protocol for HU). Returns (lo, hi, records)."""
    lo, hi, queries, _ = search.bisect(query, lo, hi, width, log=logger(log))
    return lo, hi, records(queries)


# ----------------------------------------------------------------------------- HU

HU_DIRS = {"henze": os.path.join(BENCHMARK, "third_party", "hu_henze"),        # Henze et al.
           "ostermann": os.path.join(BENCHMARK, "third_party", "hu_ostermann")}  # Ostermann et al.
_hu_loaded: dict = {}


def _hamiltonian_update(impl):
    """Import the vendored HU function. Both copies are packaged as a top-level module
    named `src`, so a process can use only one of them."""
    if impl not in _hu_loaded:
        if _hu_loaded:
            raise RuntimeError("only one HU implementation per process")
        sys.path.insert(0, HU_DIRS[impl])
        with contextlib.redirect_stdout(io.StringIO()):          # silence its import banner
            _hu_loaded[impl] = importlib.import_module("src.hamiltonian_updates").hamiltonian_update
    return _hu_loaded[impl]


def hu(C, mu, eps, impl="henze", **kwargs):
    """One HU feasibility query. Oracle calls = matrix exponentials = updates + overshoots."""
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            accepted, H, t, F, qc, logs = _hamiltonian_update(impl)(C, mu, eps, **kwargs)
        except Exception as exc:                                 # raised when HU hits T_max
            if "maximum number of iterations" not in str(exc):
                raise
            return {"feasible": False, "verdict": "uncertified", "reason": "hu_T_max"}
    overshoots = int(logs.get("overshot_c", 0)) + int(logs.get("overshot_d", 0))
    return {
        "feasible": bool(accepted),
        "verdict": "feasible" if accepted else "infeasible",
        "reason": "hu_eps_feasible" if accepted else "hu_free_energy_positive",
        "n_oracle": int(t) + overshoots, "n_iter": int(t), "n_updates": int(t),
        "hu_overshoots": overshoots,
    }


# ----------------------------------------------------------------------------- summary

def totals(records):
    """Summary columns of one search from its query records."""
    s = {k: sum(int(r.get(k) or 0) for r in records)
         for k in ("n_oracle", "n_iter", "n_updates", "n_prop_attempts", "n_prop_accepted",
                   "n_fallback", "n_hessians")}
    s["n_queries"] = len(records)
    s["n_uncertified_queries"] = sum(r["verdict"] not in ("feasible", "infeasible") for r in records)
    return s
