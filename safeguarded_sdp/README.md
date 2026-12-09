# safeguarded_sdp

A minimal implementation of the algorithm of the paper (safeguarded Gibbs-dual proposals
with a Hamiltonian Update fallback), the proposal rules, and the reduction that turns
feasibility queries into a certified interval for an SDP optimum. Depends only on NumPy
and SciPy (`pip install -e .` from the repository root). One module per concept:

```
                                feasibility
gibbs_dual.py   the oracle: F_b, gradient, Kubo-Mori Hessian for explicit observables
safeguard.py    the safeguarded algorithm: decide_feasibility(problem, eps, proposal)
proposals.py    proposal rules: Proposal (base class), GradientDescentProposal,
                NesterovProposal, NewtonProposal, ClippedNewtonProposal,
                ScipyLBFGSProposal (the L-BFGS rule of the experiments)
                                optimization
encoding.py     threshold query -> expectation matching, with a slack qubit or (QUBO) the
                direct objective row; the QUBO case explicit and as the structured oracle
                UniformDiagonalDual
calibration.py  query tolerances: the dual-multiplier bound of the uniform-diagonal SDP,
                (w, eta) of the calibrated search, Gamma_port and (w, eta) for the portfolio
search.py       bisect; calibrated_search; min_threshold_search (portfolio)
                                instances
qubo.py         the QUBO relaxation end to end (qubo_search) and the synthetic cost matrices
```

Each layer only uses the ones above it: `search` does not know about Gibbs duals, and
`safeguard` does not know about thresholds. Everything listed in `__init__.py` is
importable from the package (`from safeguarded_sdp import decide_feasibility, ...`); see the
quick start in `../README.md`. The portfolio embedding is instance-specific and lives in
`../benchmark/experiments/lift.py`. A generic normalisation of an arbitrary SDP (with a
trace-filling coordinate) is not implemented.

## Correspondence with the paper

| paper | code |
|---|---|
| Gibbs dual (log-partition objective); gradient = residual b - a(rho) | `GibbsDualObjective.__call__`, `UniformDiagonalDual.__call__` |
| Kubo-Mori Hessian | `.hessian` (used by `NewtonProposal` and `ClippedNewtonProposal`) |
| oracle accuracy tau = eps/16 | `safeguard.decide_feasibility` |
| U_0 = log N + 2 tau; tightening min{U, F_hat + 3 tau}; sign tests F_hat + tau < 0 and U < 0 | same |
| moment clipping g_i <- b_i - Pi_[-1,1](b_i - g_i) | `estimate` |
| residual stopping test ||g_hat||_inf <= 15 eps/16 | same |
| objective-bound acceptance F_hat(lambda') + tau <= U; permanent switch to HU after a rejection | same |
| certified HU step: r = |g_j| - tau, step r/4, debit r^2/8 >= d_eps = 49 eps^2/512 | same, `hu_decrease` |
| HU budget S_max, proposal cap K_prop = O(log N / eps^2) | `hu_budget`; default `K_prop = S_max` |
| proposal domain ||lambda||_1 <= R_prop (radius cap of the quantum cost analysis) | `R_prop` (default: unrestricted) |
| L-BFGS proposal (experiments: a complete L-BFGS-B run) | `ScipyLBFGSProposal` (SciPy's own curvature-pair test and line search, not the noise-tolerant pair test of the paper's L-BFGS instantiation) |
| radius-one clipped Newton proposal (introductory example; needle and elliptope families) | `ClippedNewtonProposal` |
| other rules (not in the paper; compared in the notebooks) | `GradientDescentProposal`, `NesterovProposal`, `NewtonProposal` |
| bounded slack-qubit reduction of a threshold query; its QUBO case (dimension 2N, N + 1 observables) | `encoding.slack_qubit_threshold`, `qubo_threshold_observables(slack=True)`, `UniformDiagonalDual(slack=True)` |
| (not in the paper) direct objective row for the zero-diagonal QUBO searches (dimension N): exact for every mu >= 0 | `qubo_threshold_observables`, `UniformDiagonalDual` (default), `qubo.qubo_search` |
| objective scale R_tr beta_0 | `calibration.s_obj` |
| dual-multiplier bound Lambda = n ||C||_op <= n for the uniform-diagonal SDP | `calibration.kappa_sens_uniform_diagonal`, `kappa_sens_qubo` (kappa_sens = Lambda / beta_0) |
| bracket width w and query tolerance eta of the optimization-from-feasibility reduction; its number of feasibility calls | `calibration.calibrate`, `max_queries` |
| calibrated binary search and its certified interval (initial query at mu = -1; skipped by the QUBO searches, whose first query mu = 0 is attained by I/n) | `search.calibrated_search` |
| Gamma_port, eta = eps/(2 R_tr Gamma_port), interval [lo, hi + eps/2] (portfolio) | `calibration.gamma_port`, `calibrate_portfolio`, `search.min_threshold_search` |
| normalisation of a general SDP with a trace-filling coordinate | not implemented (QUBO: not needed; portfolio: `benchmark/experiments/lift.py`) |

Implementation choices that the paper leaves open:

* The oracles are exact: one dense eigendecomposition per Gibbs-dual evaluation, with no
  sampling noise. The tau margins are kept anyway, so the tests are the paper's.
* A proposal is stopped at the first point it evaluates with `F_hat + tau < 0`, and that
  point becomes its candidate, which the safeguard then returns as a certificate. This is
  allowed: a rule may return any point it evaluated.
* A rule returns `None` when it has no candidate (e.g. its line search found no decrease).
  That is handled like an inadmissible candidate (switch to HU).
* The QUBO searches (`qubo_search`, and `benchmark/experiments/`) match the objective
  directly, Tr(C rho) = mu, instead of through the paper's slack qubit. With a zero diagonal
  the feasible state I/n has value 0, so the values of the feasible states fill an interval
  [v_min, v*] with v_min <= 0. The bisection of [-1, 1] first asks mu = 0 and then only moves
  up, and for every mu >= 0 "is mu attained?" and "is v* >= mu?" have the same answer.
  `UniformDiagonalDual` refuses a direct query below Tr(C)/n; `qubo_search` refuses a
  nonzero diagonal. The calibration is unchanged (an eta-feasible state now has
  Tr(C rho) >= mu - eta instead of mu - 2 eta).
* `UniformDiagonalDual` computes the Gibbs dual with one n x n eigendecomposition, in both
  encodings: H = K with K = Diag(lambda) + lambda_obj C (direct), or, with `slack=True`,
  H = K (x) I_2 + (lambda_obj/2) I_n (x) Z with K = Diag(lambda) + (lambda_obj/2) C, so
  Z = Tr e^{-K} * 2 cosh(lambda_obj/2). Both agree with the explicit observables to machine
  precision (`tests/`).
* `max_steps` is an optional safety cap. A query that reaches it has no verdict and is never
  counted as feasible.

## Writing a proposal rule

Subclass `proposals.Proposal` and implement `propose(lam, f, g, oracle)`. Return a
candidate `(lam', F_hat(lam'), g_hat(lam'))` evaluated through `oracle`, or `None`.
Optionally implement `accepted(...)` to update internal state, and set `n_updates`. The
safeguard tests every candidate, so the rule needs no convergence guarantee of its own.
