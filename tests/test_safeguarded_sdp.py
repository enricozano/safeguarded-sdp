"""Consistency checks of safeguarded_sdp against the paper.  Run:  pytest"""
import math

import numpy as np
import pytest

from safeguarded_sdp.calibration import calibrate, max_queries
from safeguarded_sdp.encoding import (UniformDiagonalDual, qubo_threshold_observables,
                                      slack_qubit_threshold)
from safeguarded_sdp.gibbs_dual import GibbsDualObjective
from safeguarded_sdp.proposals import (ClippedNewtonProposal, GradientDescentProposal,
                                       NesterovProposal, NewtonProposal, Proposal,
                                       ScipyLBFGSProposal)
from safeguarded_sdp.qubo import qubo_search, synthetic_cost_matrix
from safeguarded_sdp.safeguard import decide_feasibility, hu_budget
from safeguarded_sdp.search import bisect, min_threshold_search

RULES = {"hu": None, "gd": GradientDescentProposal, "nesterov": NesterovProposal,
         "lbfgs": ScipyLBFGSProposal, "newton": NewtonProposal,
         "clipped_newton": ClippedNewtonProposal}
C8 = synthetic_cost_matrix(3, seed=0)
V_STAR_C8 = 0.5467193220926729          # Clarabel, max Tr(C rho), diag(rho) = 1/8


@pytest.mark.parametrize("slack", (False, True))
def test_structured_dual_equals_explicit_encoding(slack):
    """UniformDiagonalDual is the Gibbs dual of the explicit observables, in both encodings."""
    rng = np.random.default_rng(1)
    for mu in ((-1.0, 0.2, 0.9) if slack else (0.0, 0.2, 0.9)):
        fast = UniformDiagonalDual(C8, mu, slack=slack)
        slow = GibbsDualObjective(*qubo_threshold_observables(C8, mu, slack=slack))
        assert (fast.N, fast.m) == (slow.N, slow.m) == (16 if slack else 8, 9)
        for _ in range(3):
            lam = 3.0 * rng.normal(size=fast.m)
            (f1, g1), (f2, g2) = fast(lam), slow(lam)
            assert abs(f1 - f2) < 1e-12 and np.abs(g1 - g2).max() < 1e-12
            assert np.abs(fast.hessian(lam) - slow.hessian(lam)).max() < 1e-12


def test_gibbs_dual_basics():
    """F_b(0) = log N, gradient and Kubo-Mori Hessian against finite differences."""
    prob = GibbsDualObjective(*qubo_threshold_observables(C8, 0.3))
    assert abs(prob(np.zeros(prob.m))[0] - math.log(prob.N)) < 1e-12
    lam, h = np.random.default_rng(2).normal(size=prob.m), 1e-6
    E = np.eye(prob.m)
    g_fd = np.array([(prob(lam + h * e)[0] - prob(lam - h * e)[0]) / (2 * h) for e in E])
    H_fd = np.array([(prob(lam + h * e)[1] - prob(lam - h * e)[1]) / (2 * h) for e in E])
    assert np.abs(g_fd - prob(lam)[1]).max() < 1e-7
    assert np.abs(H_fd - prob.hessian(lam)).max() < 1e-7


def test_threshold_minus_one_is_solved_at_the_maximally_mixed_state():
    r = decide_feasibility(UniformDiagonalDual(C8, -1.0, slack=True), 1e-3, ScipyLBFGSProposal())
    assert r.verdict == "feasible" and r.n_evals == 1


@pytest.mark.parametrize("rule", RULES)
def test_verdicts_away_from_the_optimum(rule):
    eps = 1e-2
    for mu, verdict in ((V_STAR_C8 - 0.05, "feasible"), (V_STAR_C8 + 0.05, "infeasible")):
        prop = RULES[rule]() if RULES[rule] else None
        r = decide_feasibility(UniformDiagonalDual(C8, mu), eps, prop)
        assert r.verdict == verdict
        assert r.n_proposals <= r.K_prop and r.n_hu <= r.S_max == hu_budget(8, eps)
        if verdict == "feasible":   # the returned state is eps-feasible
            assert np.abs(UniformDiagonalDual(C8, mu)(r.lam)[1]).max() <= eps
        else:                       # the returned parameter certifies infeasibility
            assert UniformDiagonalDual(C8, mu)(r.lam)[0] < 0


@pytest.mark.parametrize("rule", RULES)
def test_certified_interval_contains_the_optimum(rule):
    # HU alone needs Theta(1/eta) to Theta(1/eta^2) steps per query: a coarser eps keeps it
    # to seconds (at eps = 1e-2 its search takes ~400k Gibbs-dual evaluations)
    eps = 1e-1 if rule == "hu" else 1e-2
    s = qubo_search(C8, eps, RULES[rule])
    lo, hi = s.interval
    assert lo <= V_STAR_C8 <= hi and hi - lo <= eps
    assert (s.w, s.eta) == calibrate(eps, 8.0) == (eps / 2, eps / 20)     # kappa_sens = N
    assert len(s.queries) <= max_queries(eps)
    assert s.queries[0].mu == 0.0 and min(q.mu for q in s.queries) >= 0.0     # direct encoding exact


def test_safeguard_rejects_a_bad_proposal():
    """A candidate whose objective lies above the bound is rejected; HU takes over."""
    class Overshoot(Proposal):
        def propose(self, lam, f, g, oracle):
            x = lam - 50.0 * g
            return (x, *oracle(x))

    r = decide_feasibility(UniformDiagonalDual(C8, 0.3), 1e-2, Overshoot(), record=True)
    assert r.verdict == "feasible" and r.n_accepted == 0 and r.n_proposals == 1 and r.n_hu > 0
    assert r.trace[0]["next"] == "rejected"
    assert all(t["U"] >= u["U"] for t, u in zip(r.trace, r.trace[1:]))      # U never increases


def test_proposal_domain():
    """Candidates outside ||lambda||_1 <= R_prop are resource-inadmissible."""
    r = decide_feasibility(UniformDiagonalDual(C8, 0.3), 1e-2, ClippedNewtonProposal(radius=10.0),
                           R_prop=0.5, record=True)
    assert r.verdict == "feasible" and r.trace[0]["next"] == "no_candidate"


def test_slack_qubit_is_exact_for_every_threshold():
    """The slack-qubit row accepts every mu <= v*, the plain equality row
    Tr(C rho) = mu rejects mu below min Tr(C rho) (here at mu = -1)."""
    assert decide_feasibility(UniformDiagonalDual(C8, -1.0, slack=True), 1e-2, ScipyLBFGSProposal()).feasible
    n = C8.shape[0]
    P = np.stack([np.diag(e) for e in np.eye(n)])
    plain = GibbsDualObjective(np.concatenate([P, C8[None]]), np.append(np.full(n, 1 / n), -1.0))
    assert decide_feasibility(plain, 1e-2, ScipyLBFGSProposal()).verdict == "infeasible"


def test_direct_encoding_is_exact_above_the_value_of_the_mixed_state():
    """For mu >= Tr(C)/n (= 0: C8 has a zero diagonal) both encodings give the same verdicts;
    below, the direct encoding refuses the query, and the QUBO search refuses a nonzero diagonal."""
    for mu in (0.0, 0.3, V_STAR_C8 - 0.05, V_STAR_C8 + 0.05):
        direct = decide_feasibility(UniformDiagonalDual(C8, mu), 1e-2, ScipyLBFGSProposal())
        slack = decide_feasibility(UniformDiagonalDual(C8, mu, slack=True), 1e-2, ScipyLBFGSProposal())
        assert direct.verdict == slack.verdict == ("feasible" if mu <= V_STAR_C8 else "infeasible")
    with pytest.raises(ValueError):
        UniformDiagonalDual(C8, -0.01)
    with pytest.raises(ValueError):
        qubo_search(0.5 * C8 + 0.1 * np.eye(8), 1e-1)


def test_general_encoding_matches_the_qubo_case():
    A, b = qubo_threshold_observables(C8, 0.3, slack=True)
    P = np.stack([np.diag(e) for e in np.eye(8)])
    A2, b2 = slack_qubit_threshold(P, np.full(8, 1 / 8), C8, 0.3)
    assert np.array_equal(A, A2) and np.array_equal(b, b2)


def test_min_threshold_search_on_a_known_function():
    """Portfolio-type search: feasible iff mu >= 0.3 (minimisation)."""
    s = min_threshold_search(lambda mu: {"feasible": mu >= 0.3}, -1.0, 1.0, 1e-3, 1e-4)
    assert s.interval[0] <= 0.3 <= s.interval[1] and s.interval[1] - s.interval[0] <= 1e-3
    lo, hi, qs, _ = bisect(lambda mu: {"feasible": mu <= 0.3}, -1.0, 1.0, 1e-3)
    assert lo <= 0.3 <= hi


def test_needle_family_clipped_newton_vs_hu():
    """Needle family max Tr(P rho), P = |1><1|, at the boundary target Tr(P rho) = 1:
    radius-one clipped Newton is never rejected, takes no HU step and needs at most
    K_clip = ceil(log((N - 1)(1 - e) / e)), e = 7 eps / 8, updates; HU alone needs more."""
    N, eps = 64, 1e-2
    P = np.zeros((1, N, N))
    P[0, 0, 0] = 1.0
    needle = GibbsDualObjective(P, [1.0])
    e = 7 * eps / 8
    K_clip = math.ceil(math.log((N - 1) * (1 - e) / e))
    r = decide_feasibility(needle, eps, ClippedNewtonProposal(radius=1.0))
    assert r.verdict == "feasible" and r.n_hu == 0 and r.n_accepted <= K_clip
    hu = decide_feasibility(needle, eps, None)
    assert hu.verdict == "feasible" and hu.n_hu > 5 * r.n_accepted
