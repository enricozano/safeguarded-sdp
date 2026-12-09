"""
The safeguarded algorithm of the paper: Gibbs-dual proposals with a Hamiltonian Update
(HU) fallback.

Decides l_inf-approximate feasibility of a target b (is there a state rho with
|Tr(rho A_i) - b_i| <= eps for every i?) by following one trajectory lambda of the Gibbs
dual F_b. With the oracle accuracy tau = eps/16:

  - U is a certified upper bound on F_b at the current iterate. It starts at
    U_0 = log N + 2 tau (F_b(0) = log N), is tightened to min{U, F_hat + 3 tau} at every
    visited iterate, and is never raised;
  - F_hat + tau < 0 or U < 0 certify infeasibility (F_b >= 0 for every feasible target);
  - ||g_hat||_inf <= 15 eps / 16 certifies that rho_lambda is eps-feasible;
  - a proposal lambda' = A(lambda) is accepted iff F_hat(lambda') + tau <= U (the
    objective-bound test); accepting it leaves U unchanged;
  - after the first rejected or inadmissible candidate, or after K_prop proposal
    attempts, every step is the certified HU step:
    j = argmax |g_hat_i|, r = |g_hat_j| - tau, lambda_j -= (r/4) sign(g_hat_j), U -= r^2/8.

The oracle `problem(lambda) -> (F_hat, g_hat)` is exact here (dense eigendecomposition),
so the guarantees of the paper's convergence theorem hold deterministically; the tau
margins are kept as in the paper. Estimated moments are clipped to [-1, 1], i.e.
g_hat_i <- b_i - clip(b_i - g_hat_i, -1, 1), as in the paper.

Proposal rules (proposals.py) get an oracle that

  - refuses points outside the proposal domain ||lambda||_1 <= R_prop (the radius cap
    of the quantum cost analysis), which makes the candidate resource-inadmissible, and
  - stops the proposal at the first point it evaluates with F_hat + tau < 0, which then
    becomes the candidate (and is returned as a negative certificate). A proposal rule
    may return any point it evaluated, so this is one particular rule.

A rule returns None when it has no candidate (e.g. its line search found no decrease);
that is treated like an inadmissible candidate (switch to HU for good).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class FeasibilityResult:
    """Output of one feasibility query.

    verdict  "feasible": rho_lam is eps-feasible; "infeasible": lam certifies
             infeasibility (F_b(lam) < 0); None: max_steps reached, no verdict.
    reason   "gradient" (residual test passed), "negative_estimate" (F_hat + tau < 0 at
             the iterate or at a candidate), "objective_bound" (U < 0), "max_steps".
    """
    verdict: str | None
    reason: str
    lam: np.ndarray
    U: float
    grad_inf: float                 # ||g_hat||_inf at the last visited iterate
    n_evals: int                    # Gibbs-dual evaluations (LogPart + Grad at one point)
    n_visits: int                   # visited iterates
    n_proposals: int                # proposal attempts (counter a)
    n_accepted: int                 # accepted proposals
    n_hu: int                       # HU fallback updates
    n_updates: int                  # parameter updates: proposals' inner updates + HU updates
    K_prop: int
    S_max: int
    trace: list[dict] = field(default_factory=list)

    @property
    def feasible(self) -> bool:
        return self.verdict == "feasible"


def hu_decrease(eps: float) -> float:
    """d_eps = 49 eps^2 / 512: the smallest certified decrease of one HU step (r > 7 eps/8)."""
    return 49.0 * eps * eps / 512.0


def hu_budget(N: int, eps: float) -> int:
    """S_max = floor((log N + 2 tau) / d_eps) + 1: after this many HU steps U < 0."""
    return math.floor((math.log(N) + 2.0 * eps / 16.0) / hu_decrease(eps)) + 1


class _Inadmissible(Exception):
    pass


class _NegativeCandidate(Exception):
    def __init__(self, lam, f, g):
        self.candidate = (lam, f, g)


def decide_feasibility(problem, eps: float, proposal=None, *, K_prop: int | None = None,
                       R_prop: float | None = None, max_steps: int | None = None,
                       record: bool = False) -> FeasibilityResult:
    """Run the safeguarded algorithm on `problem` at tolerance eps with the rule `proposal`.

    proposal   a proposals.Proposal, or None for HU updates only (K_prop = 0).
    K_prop     proposal cap; default S_max, so the total number of updates is at most
               K_env = K_prop + S_max = O(log N / eps^2), the HU iteration scale.
    R_prop     proposal domain ||lambda||_1 <= R_prop (default: unrestricted).
    max_steps  optional cap on proposal attempts + HU updates (safety net; reaching it
               returns verdict None). The algorithm itself stops after at most K_env.
    record     keep a trace: one dict per visited iterate (used by the notebook).
    """
    if not 0.0 < eps <= 1.0:
        raise ValueError("eps must lie in (0, 1]")
    b = np.asarray(problem.b, dtype=np.float64)
    tau = eps / 16.0
    S_max = hu_budget(problem.N, eps)
    K_prop = 0 if proposal is None else (S_max if K_prop is None else int(K_prop))
    trace: list[dict] = []
    n = {"evals": 0, "visits": 0, "proposals": 0, "accepted": 0, "hu": 0, "updates": 0}

    def estimate(x):
        """One Gibbs-dual evaluation, with the moments clipped to [-1, 1]."""
        n["evals"] += 1
        f, g = problem(x)
        return float(f), b - np.clip(b - g, -1.0, 1.0)

    def proposal_oracle(x):
        x = np.asarray(x, dtype=np.float64)
        if R_prop is not None and np.abs(x).sum() > R_prop:
            raise _Inadmissible
        f, g = estimate(x)
        if f + tau < 0.0:
            raise _NegativeCandidate(x.copy(), f, g)
        return f, g

    def attempt(lam, f, g):
        """One proposal request: a candidate (lam', F_hat', g_hat') or None."""
        proposal.n_updates = 1
        try:
            return proposal.propose(lam, f, g, proposal_oracle)
        except _NegativeCandidate as stop:
            return stop.candidate
        except _Inadmissible:
            return None
        finally:
            n["updates"] += proposal.n_updates

    def result(verdict, reason, lam, U, ginf):
        return FeasibilityResult(verdict, reason, lam, U, ginf, n["evals"], n["visits"],
                                 n["proposals"], n["accepted"], n["hu"], n["updates"],
                                 K_prop, S_max, trace)

    if proposal is not None:
        proposal.reset(problem, eps)
    mode = "proposal" if K_prop > 0 else "safe"
    lam = np.zeros(problem.m)
    U = math.log(problem.N) + 2.0 * tau                       # U_0 = F_b(0) + 2 tau
    f, g = estimate(lam)
    via, ginf = "start", math.inf

    while True:
        n["visits"] += 1                                      # visit lam: sign, bound, residual
        if f + tau < 0.0:
            return result("infeasible", "negative_estimate", lam, U, ginf)
        U = min(U, f + 3.0 * tau)
        ginf = float(np.max(np.abs(g)))
        if record:
            trace.append({"visit": n["visits"], "via": via, "F": f, "U": U, "grad_inf": ginf,
                          "n_evals": n["evals"], "lam": lam.copy(), "next": None})
        if U < 0.0:
            return result("infeasible", "objective_bound", lam, U, ginf)
        if ginf <= 15.0 * eps / 16.0:
            return result("feasible", "gradient", lam, U, ginf)
        if max_steps is not None and n["proposals"] + n["hu"] >= max_steps:
            return result(None, "max_steps", lam, U, ginf)

        if mode == "proposal" and n["proposals"] < K_prop:   # proposal phase
            n["proposals"] += 1
            cand = attempt(lam, f, g)
            if cand is not None:
                lam_c, f_c, g_c = np.asarray(cand[0], dtype=np.float64), float(cand[1]), cand[2]
                if f_c + tau < 0.0:                           # candidate certifies infeasibility
                    if record:
                        trace[-1].update(next="certificate", F_candidate=f_c)
                    return result("infeasible", "negative_estimate", lam_c, U, ginf)
                if f_c + tau <= U:                            # objective-bound test: accept, U unchanged
                    proposal.accepted(lam, g, lam_c, g_c)
                    if record:
                        trace[-1]["next"] = "accepted"
                    n["accepted"] += 1
                    lam, f, g, via = lam_c, f_c, g_c, "proposal"
                    continue
                if record:
                    trace[-1].update(next="rejected", F_candidate=f_c)
            elif record:
                trace[-1]["next"] = "no_candidate"
            mode = "safe"                                     # rejected / no candidate: HU for good

        j = int(np.argmax(np.abs(g)))                         # certified HU step
        r = abs(float(g[j])) - tau
        lam = lam.copy()
        lam[j] -= 0.25 * r * math.copysign(1.0, g[j])
        U -= r * r / 8.0
        n["hu"] += 1
        n["updates"] += 1
        if record and trace[-1]["next"] is None:
            trace[-1]["next"] = "hu"
        if U < 0.0:
            return result("infeasible", "objective_bound", lam, U, ginf)
        f, g = estimate(lam)
        via = "hu"
