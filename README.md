# Safeguarded Hamiltonian Updates for semidefinite programming

Code and data for the numerical experiments of

> E. Zanoni, R. A. Macedo, D. Stilck França, *Safeguarded Hamiltonian Updates for
> Semidefinite Programming* (2026).

The method decides SDP feasibility queries by minimizing the Gibbs dual. Any proposal rule
(here L-BFGS) suggests the steps, and a safeguard tests each one against a certified bound,
with Hamiltonian Updates (HU) as the fallback. Binary searches over the objective threshold
turn these queries into a certified interval for the optimum.

This is a proof of concept for the instances of the paper, not an efficient solver: every
Gibbs-dual evaluation is a dense eigendecomposition, and the comparison with HU is in
numbers of evaluations.

## Contents

```
safeguarded_sdp/        the method, as a Python package (see safeguarded_sdp/README.md)
notebooks/
  overview.ipynb        an illustrated overview of the method, computed live (about two
                        minutes)
  results.ipynb         the paper's experiments from benchmark/results/, live comparisons of
                        the proposal rules, the paper's closed forms checked, a reproducibility
                        spot check (about two minutes)
  helpers.py            plotting style and small instances shared by the notebooks
tests/                  consistency checks (pytest)
benchmark/
  experiments/          the three experiments (precision_scaling.py, logistics.py,
                        portfolio.py), the solvers and searches (solvers.py), the instances
  results/              the results used in the paper (CSV)
  figures/              the paper's figures and make_figures.py, which draws them
  data/                 logistics QUBOs and reference values; download script for the
                        portfolio returns
  third_party/          the Hamiltonian Updates code of Henze et al. and of Ostermann et al.
```

## Installation

Python 3.10 or later (tested with 3.12, NumPy 2.5, SciPy 1.18):

```bash
python3 -m venv venv && source venv/bin/activate
pip install -e ".[benchmark,dev]"     # the package; experiments, figures, notebooks and tests
pytest                                # a few seconds
```

`pip install -e .` alone installs the package with its only dependencies, NumPy and SciPy.

## Quick start

```python
from safeguarded_sdp import (ScipyLBFGSProposal, UniformDiagonalDual, decide_feasibility,
                             qubo_search, synthetic_cost_matrix)

C = synthetic_cost_matrix(k=4, seed=0)                       # N = 16, zero diagonal
r = decide_feasibility(UniformDiagonalDual(C, mu=0.3), 1e-3, ScipyLBFGSProposal())
r.verdict, r.n_evals, r.n_hu          # 'feasible', Gibbs-dual evaluations, HU fallback steps

s = qubo_search(C, 1e-3, ScipyLBFGSProposal)                 # calibrated binary search
s.interval                                                   # certified interval for the optimum
```

A general feasibility problem is a `GibbsDualObjective(A, b)` with observables `A` of shape
(m, N, N) and targets `b`. A new proposal rule subclasses `Proposal` (see
`safeguarded_sdp/README.md`).

## Reproducing the paper

**Figures.** `python benchmark/figures/make_figures.py` redraws the paper's figures from
`benchmark/results/` in a few seconds (`precision_qubo`, `dimension_qubo` and `portfolio`
in `benchmark/figures/`). `notebooks/results.ipynb` shows the same figures and the
logistics results.

**Experiments.**

```bash
python benchmark/experiments/precision_scaling.py        # synthetic QUBO-SDPs, N = 16 .. 1024
python benchmark/experiments/logistics.py --problem asp  # logistics QUBOs of Ostermann et al.
python benchmark/experiments/logistics.py --problem vrp
python benchmark/experiments/portfolio.py                # needs the portfolio returns, see below
```

Each script runs its binary searches one after another and appends one row per search and
one per query to `benchmark/results/<experiment>/`. Finished searches are skipped, so an
interrupted run continues where it stopped. To write elsewhere, pass
`--out DIR/<experiment>` (and plot with `make_figures.py --results DIR`). `--help` lists the
options; the defaults are the paper's grids. A quick subset:

```bash
python benchmark/experiments/precision_scaling.py --k 4-6 --seeds 0-2 --out test_run/precision_scaling
```

The full grids take several CPU-hours: HU dominates at small N, the safeguarded solver at
N = 1024 and on the OVRP instances (N = 1751, 3381). The stored results were computed with
one BLAS thread per search (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`).

**Portfolio returns.** They are not redistributed (Yahoo Finance's terms). Download them
once with `python benchmark/data/portfolio/download_returns.py`, which writes
`benchmark/data/portfolio/returns_liquid_us.csv` (174 tickers, 2018-01-03 to 2024-12-30)
and reports whether it matches the paper's copy (SHA-256). Yahoo re-adjusts past prices,
so a fresh download can differ slightly (in a test on 2026-10-03, by at most 1.5e-6 per
entry, moving the optima by at most 2.2e-7). The certified intervals are unaffected, but
the evaluation counts of single searches can change by tens of percent (e.g. 1136
instead of 904 for n = 6, eps = 1e-3), because nearby thresholds can be much easier or
harder to decide. The figures, the notebooks and the stored results do not need the
returns.

## The searches

**Safeguarded L-BFGS** (`lbfgs_scipy`) decides each query with the safeguarded algorithm
(`safeguarded_sdp/safeguard.py`) and the SciPy L-BFGS-B proposal (one complete L-BFGS-B
run per proposal), inside a calibrated binary search whose result is a certified interval
of width at most eps (`cert_lo`, `cert_hi`):

* synthetic and logistics SDPs (`rho_ii = 1/N`, cost matrix with zero diagonal):
  bisection of [-1, 1] to width eps/2, every query at tolerance eta = eps / (2 (N + 2)).
  Each query matches the objective directly, Tr(C rho) = mu, on dimension N. The paper's
  slack qubit is not needed here: I/N is feasible with value 0, the search starts at
  mu = 0 and only moves up, and for mu >= 0 "is mu attained?" and "is the optimum at
  least mu?" have the same answer (`safeguarded_sdp/qubo.py`; `notebooks/overview.ipynb`
  shows a general SDP that needs the slack qubit);
* portfolio: bracket width eps/2, every query at eta = eps / (2 R_tr Gamma_port), with
  R_tr the trace bound of the lift and Gamma_port the sensitivity constant computed from
  the dual multipliers of the lifted SDP (solved by Clarabel).

Only precisions whose query tolerance is at least 1e-7 are run: below it, double
precision no longer resolves the decrease of the Gibbs dual in the line search. The
smallest precision therefore grows with N (7.7e-6 at N = 16, 4.6e-4 at N = 1024).

**Hamiltonian Updates** (`hu`) follow Henze et al.'s protocol: bisection of [-1, 1] to width
eps, every query at tolerance eps (not calibrated, so the bracket is not a certified
interval). The code is theirs, unmodified (momentum, adaptive step sizes, step halving on
overshoots, their stopping test): Henze et al.'s copy for the synthetic SDPs, and the copy
in Ostermann et al.'s benchmark, which produced their published numbers, for the logistics
SDPs. One HU evaluation is one matrix exponential (updates plus overshoot retries).

**Interior point** (`clarabel`): the lifted portfolio SDP solved by Clarabel through CVXPY.

| setting | value |
|---|---|
| L-BFGS-B proposal | memory 10, stops at projected-gradient norm `0.9 eta` (just below the safeguard's `15 eta / 16`), `ftol = 0`, at most 50000 iterations and 500000 evaluations; its endpoint is the candidate |
| safeguard | `tau = eta / 16`, proposal cap `K_prop = S_max`, a safety cap on proposal attempts + HU steps per query (`solvers.MAX_STEPS`, never reached) |
| synthetic instances | Henze et al.'s: `C = C~ / norm(C~, inf)`, `C~ = [[0, B], [B^T, 0]]`, `B` an N/2 x N/2 standard Gaussian matrix on a random symmetric sparsity pattern with at most 16 nonzeros in the busiest row (dense for N <= 32); seeds 0..9. The sparsity is not exploited; it keeps the instances those of Henze et al. and of the stored HU results |
| synthetic grids | safeguarded L-BFGS: N = 2^4 .. 2^10, 10 log-spaced eps in [1e-6, 1e-2] with eta >= 1e-7; HU: N = 2^4 .. 2^7, 6 log-spaced eps in [1e-4, 1e-2] |
| logistics grids | safeguarded L-BFGS: eps = 1e-2, 1e-3, 1e-4 (ASP), 1e-2, 1e-3 (OVRP); HU: 1e-2, 1e-3 (ASP), 1e-2 (OVRP) |
| portfolio instances | n = 6, 8, 10, 12, 14 assets drawn with seed 0, first T = 2n daily returns, `Sigma = M^T M` with `M` the centred returns, risk aversion q = 1, transaction limit zeta_i = 0.05, equal-weight reference portfolio; eps = 1e-2 .. 1e-5 with eta >= 1e-7 |
| portfolio search | initial bracket [-max_i u_i - 1, cost of the reference portfolio]; the lower end is checked infeasible (moved down if not) |

## Results files

`benchmark/results/<experiment>/summary.csv` has one row per binary search, `queries.csv`
one row per feasibility query (joined on `run_id`):

| column | meaning |
|---|---|
| `solver` | `lbfgs_scipy` (safeguarded L-BFGS), `hu`, `clarabel` (interior point, portfolio) |
| `eps` | target precision of the search |
| `lo`, `hi`, `estimate` | final bracket of the threshold and its midpoint |
| `cert_lo`, `cert_hi` | safeguarded L-BFGS: certified interval containing the optimum |
| `n_oracle` | Gibbs-dual evaluations: eigendecompositions (safeguarded L-BFGS) or matrix exponentials including overshoots (HU) |
| `n_queries`, `n_iter` | feasibility queries; proposal attempts + HU steps (safeguarded L-BFGS) or updates (HU) |
| `n_updates` | L-BFGS iterations inside the proposals + HU steps (safeguarded L-BFGS) or updates (HU) |
| `n_uncertified_queries`, `n_fallback` | queries without a certified verdict; HU fallback steps of the safeguard |
| `wall_s` | wall time (s) |
| `k`, `N`, `seed` | synthetic instance (N = 2^k) |
| `instance`, `lower_bound`, `optimum`, `rel_error` | logistics instance; QUBO lower bound from `hi`; `abs(LB - opt) / abs(opt)` |
| `n`, `D`, `m_constraints`, `R_tr`, `gamma_port` | portfolio: assets, SDP dimension, constraints, trace bound, sensitivity constant |
| `mu_star`, `mu_ipm`, `p_star_socp` | portfolio: the safeguarded threshold, Clarabel's value of the same SDP, the SOCP optimum |

Per query, `queries.csv` adds the threshold `mu`, the tolerance `query_eps`, the
certified `verdict` and its `reason` (`gradient`, `negative_estimate` or `objective_bound`
for safeguarded L-BFGS; `hu_eps_feasible` or `hu_free_energy_positive` for HU), the
evaluations `n_oracle`, the final bound `U_final` and `lam_l1`, the l1 norm of the final
multipliers. The stored results predate the `n_updates` and `lam_l1` columns, which are
therefore empty for safeguarded L-BFGS, and the HU searches on the logistics instances
have a summary row only. Re-run with the current code, every stored safeguarded search
with N <= 256 and every ASP search gives the same verdicts and brackets. The evaluation
counts are identical except for floating-point drift in some L-BFGS runs, which changes
totals by less than 1%.

Checks against classical solvers: Clarabel's value of the portfolio SDP lies inside every
certified interval and agrees with the SOCP optimum to 6e-10. On the ASP instances with
n = 30 and 60, the certified lower bound is never above MOSEK's SDP bound (Ostermann et al.,
`benchmark/data/logistics/reference/`).

## Licence and third-party material

The original code is under the MIT License (`LICENSE`). The vendored HU code, the QUBO
conversion and the logistics instances keep their own licences, listed in `NOTICE`.

## Citing

```bibtex
@misc{zanoni2026safeguarded,
  title  = {Safeguarded Hamiltonian Updates for Semidefinite Programming},
  author = {Zanoni, Enrico and Macedo, Rafael A. and Stilck Fran{\c{c}}a, Daniel},
  year   = {2026}
}
```
