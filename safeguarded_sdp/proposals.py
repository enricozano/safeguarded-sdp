"""
Proposal rules A(lambda) for safeguard.decide_feasibility.

A rule only proposes; the safeguard decides. It never has to be trusted: every candidate
is tested against the certified objective bound, and a rejected candidate switches the
run to Hamiltonian Updates for good.

To write a new rule, subclass `Proposal` and implement `propose`:

    reset(problem, eps)
        Called once at the start of every feasibility query (clears all state).
    propose(lam, f, g, oracle) -> (lam', f', g') or None
        One candidate from the current iterate (lam, F_hat(lam), g_hat(lam)). Every
        Gibbs-dual evaluation goes through `oracle(x) -> (F_hat, g_hat)`, so it is
        counted, stays inside the proposal domain, and can end the query with a
        certificate. Return a point that was evaluated with `oracle`, together with its
        (F_hat, g_hat), or None when there is no candidate.
    accepted(lam, g, lam', g')
        Called when the candidate was accepted (e.g. to update a curvature model).
    n_updates
        Parameter updates made by the last propose() call (default 1).

Rules:
    GradientDescentProposal   gradient step with backtracking
    NesterovProposal          accelerated gradient with backtracking and adaptive restart
    NewtonProposal            damped Newton (exact Kubo-Mori Hessian, Armijo line search)
    ClippedNewtonProposal     the radius-one clipped Newton rule of the paper's introductory
                              example and of its needle / elliptope comparisons
    ScipyLBFGSProposal        the L-BFGS rule of the paper's numerical experiments: one
                              complete SciPy L-BFGS-B run per proposal
HU updates only: pass proposal=None to the safeguard.

The safeguard accepts a candidate only if F_hat(lambda') + tau <= U, so a rule should
propose non-increasing points; the momentum rules below fall back to a gradient step
whenever their extrapolation would increase F_hat.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict

import numpy as np


class Proposal(ABC):
    n_updates = 1

    def reset(self, problem, eps: float) -> None:
        self.problem = problem
        self.eps = eps
        self.tau = eps / 16.0

    @abstractmethod
    def propose(self, lam, f, g, oracle):
        ...

    def accepted(self, lam, g, lam_new, g_new) -> None:
        pass


def backtracking(lam, f, d, slope, oracle, t=1.0, c1=1e-4, shrink=0.5, max_probes=30):
    """Bounded Armijo search along d on absolute objective estimates:
    the first t in t, t*shrink, ... with F_hat(lam + t d) <= f + c1 t slope (slope < 0) and
    F_hat(lam + t d) < f. Returns (t, x, F_hat(x), g_hat(x)), or None if no probe decreased
    F_hat at all; if some probes decreased it but none passed the test, the lowest one is
    returned. The strict decrease matters when the predicted decrease t*slope falls below
    the rounding error of F_hat (large ||lambda||): the Armijo test alone then accepts a
    step that changes nothing, and the safeguard would accept it again and again."""
    best = None
    for _ in range(max_probes):
        x = lam + t * d
        fx, gx = oracle(x)
        if fx < f and fx <= f + c1 * t * slope:
            return t, x, fx, gx
        if fx < f and (best is None or fx < best[2]):
            best = (t, x, fx, gx)
        t *= shrink
    return best


def newton_direction(H, g, rcond, floor=False):
    """d = -H^+ g with the pseudo-inverse of H (eigenvalues below rcond * max dropped), or -g
    if that is not a descent direction. With floor=True those eigenvalues are raised to
    rcond * max instead of dropped: nearly flat directions of F_b (e.g. the one leading to a
    certificate of infeasibility just past the optimum) then get long steps instead of none."""
    evals, vecs = np.linalg.eigh(H)
    cut = max(rcond * max(float(evals[-1]), 0.0), np.finfo(float).tiny)
    if floor:
        d = -vecs @ ((vecs.T @ g) / np.maximum(evals, cut))
    else:
        keep = evals > cut
        d = -vecs[:, keep] @ ((vecs[:, keep].T @ g) / evals[keep])
    if not float(g @ d) < 0.0:
        d = -g
    return d


class GradientDescentProposal(Proposal):
    """lambda' = lambda - t g_hat, with t found by backtracking from `growth` times the
    last successful step (sufficient decrease F(lambda') <= F(lambda) - (t/2) ||g||^2)."""

    def __init__(self, t0: float = 1.0, growth: float = 2.0):
        self.t0, self.growth = t0, growth

    def reset(self, problem, eps):
        super().reset(problem, eps)
        self.t = self.t0

    def propose(self, lam, f, g, oracle):
        found = backtracking(lam, f, -g, -float(g @ g), oracle, t=self.growth * self.t, c1=0.5)
        if found is None:
            return None
        self.t = found[0]
        return found[1:]


class ClippedNewtonProposal(Proposal):
    """Clipped Newton step: d = -H^+ g_hat with H the exact Kubo-Mori Hessian
    (problem.hessian), scaled down to ||d||_1 <= radius. No line search: the safeguard
    alone decides. H can be singular (for the QUBO encodings, F_b is constant
    along lambda_1 = ... = lambda_n), hence the pseudo-inverse with relative cutoff `rcond`.
    The Hessian is taken at the current iterate and is not counted as an evaluation;
    n_hessians counts them."""

    def __init__(self, radius: float = 1.0, rcond: float = 1e-10):
        self.radius, self.rcond = radius, rcond

    def reset(self, problem, eps):
        super().reset(problem, eps)
        self.n_hessians = 0

    def propose(self, lam, f, g, oracle):
        self.n_hessians += 1
        d = newton_direction(self.problem.hessian(lam), g, self.rcond)
        size = float(np.abs(d).sum())
        if size > self.radius:
            d *= self.radius / size
        x = lam + d
        return (x, *oracle(x))


class NewtonProposal(Proposal):
    """Damped Newton step: d = -H^{-1} g_hat with H the exact Kubo-Mori Hessian, its
    eigenvalues floored at rcond * the largest (a truncating pseudo-inverse would ignore the
    nearly flat direction towards a certificate of infeasibility for thresholds just above
    the optimum, and stall there). Step length by Armijo backtracking from t = 1 (unlike
    ClippedNewtonProposal, no radius cap). The Hessian is not counted as a Gibbs-dual
    evaluation; n_hessians counts them."""

    def __init__(self, rcond: float = 1e-10, c1: float = 1e-4):
        self.rcond, self.c1 = rcond, c1

    def reset(self, problem, eps):
        super().reset(problem, eps)
        self.n_hessians = 0

    def propose(self, lam, f, g, oracle):
        self.n_hessians += 1
        d = newton_direction(self.problem.hessian(lam), g, self.rcond, floor=True)
        found = backtracking(lam, f, d, float(g @ d), oracle, t=1.0, c1=self.c1)
        return None if found is None else found[1:]


class NesterovProposal(Proposal):
    """Nesterov's accelerated gradient: from the extrapolated point
    y = lambda + k/(k+3) (lambda - lambda_prev), a gradient step y - t grad F(y) with t found
    by backtracking (sufficient decrease from y, step grown by `growth` each time). If the
    result does not decrease F_hat below its value at lambda, the momentum is reset
    (adaptive restart) and a plain gradient step from lambda is proposed instead."""

    def __init__(self, t0: float = 1.0, growth: float = 2.0):
        self.t0, self.growth = t0, growth

    def reset(self, problem, eps):
        super().reset(problem, eps)
        self.t, self.k, self.prev, self._k_next = self.t0, 0, None, 0

    def propose(self, lam, f, g, oracle):
        lam = np.asarray(lam, dtype=np.float64)
        if self.prev is not None and self.k > 0:
            y = lam + self.k / (self.k + 3.0) * (lam - self.prev)
            fy, gy = oracle(y)
            found = backtracking(y, fy, -gy, -float(gy @ gy), oracle, t=self.growth * self.t, c1=0.5)
            if found is not None and found[2] <= f:
                self.t, self._k_next = found[0], self.k + 1
                return found[1:]
        found = backtracking(lam, f, -g, -float(g @ g), oracle, t=self.growth * self.t, c1=0.5)
        if found is None:
            return None
        self.t, self._k_next = found[0], 1
        return found[1:]

    def accepted(self, lam, g, lam_new, g_new):
        self.prev, self.k = np.array(lam, dtype=np.float64), self._k_next


class ScipyLBFGSProposal(Proposal):
    """The proposal rule of the experiments: one complete SciPy L-BFGS-B run
    (memory 10) from the current iterate, stopped once ||g||_inf <= gtol_factor * eps
    (just below the safeguard's threshold 15 eps / 16) or after maxiter iterations. Its
    endpoint is the candidate. Every point SciPy evaluates goes through the oracle; the
    starting point and the endpoint are not evaluated twice. n_updates = L-BFGS
    iterations; `iterates` keeps the L-BFGS iterates of the current query (for plots).
    Returns None if the run did not decrease F_hat."""

    def __init__(self, memory: int = 10, gtol_factor: float = 0.9, maxiter: int = 50000,
                 maxfun: int = 500000):
        self.memory, self.gtol_factor = memory, gtol_factor
        self.maxiter, self.maxfun = maxiter, maxfun

    def reset(self, problem, eps):
        super().reset(problem, eps)
        self.iterates = []

    def propose(self, lam, f, g, oracle):
        from scipy.optimize import minimize

        seen = OrderedDict([(np.asarray(lam, dtype=np.float64).tobytes(), (f, g))])

        def fun(x):
            key = x.tobytes()
            if key not in seen:
                seen[key] = oracle(x)
                if len(seen) > 8:
                    seen.popitem(last=False)
            return seen[key]

        self.n_updates = 0

        def count(xk, *_):
            self.n_updates += 1
            self.iterates.append(np.array(xk, dtype=np.float64))

        res = minimize(fun, lam, jac=True, method="L-BFGS-B", callback=count,
                       options={"maxcor": self.memory, "gtol": self.gtol_factor * self.eps,
                                "ftol": 0.0, "maxiter": self.maxiter, "maxfun": self.maxfun})
        x = np.asarray(res.x, dtype=np.float64)
        fx, gx = fun(x)
        return (x, fx, gx) if fx < f else None
