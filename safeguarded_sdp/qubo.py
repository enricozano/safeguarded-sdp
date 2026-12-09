"""
The trace-normalised uniform-diagonal QUBO relaxation, end to end:

    v* = max Tr(C rho)  s.t.  rho >= 0, Tr rho = 1, <j|rho|j> = 1/n,   ||C||_op <= 1.

qubo_search          certified interval of width <= eps for v*: direct encoding +
                     safeguarded algorithm + calibrated binary search (kappa_sens = n)
require_zero_diagonal the condition under which the search needs no slack qubit
synthetic_cost_matrix the synthetic family of Henze et al.

Why no slack qubit: with a zero diagonal, the feasible state I/n has value Tr(C rho) = 0, so
the values of the feasible states fill an interval [v_min, v*] with v_min <= 0 <= v*. The
bisection of [-1, 1] first asks mu = 0, which is feasible, and then only moves up. For every
mu >= 0, "is Tr(C rho) = mu attained?" and "is v* >= mu?" have the same answer, so the direct
row Tr(C rho) = mu decides each query exactly (encoding.py). The calibration is unchanged:
an eta-feasible state has Tr(C rho) >= mu - eta, better than the slack qubit's mu - 2 eta.
"""
from __future__ import annotations

import numpy as np

from .calibration import kappa_sens_qubo, s_obj
from .encoding import UniformDiagonalDual
from .safeguard import decide_feasibility
from .search import SearchResult, calibrated_search


def require_zero_diagonal(C: np.ndarray) -> np.ndarray:
    C = np.asarray(C, dtype=np.float64)
    if np.any(np.diag(C) != 0.0):
        raise ValueError("the QUBO search needs C with a zero diagonal (the diagonal only adds the "
                         "constant Tr(C)/n: drop it and renormalise)")
    return C


def qubo_search(C: np.ndarray, eps: float, make_proposal=None, log=None,
                **safeguard_kwargs) -> SearchResult:
    """`make_proposal()` returns a fresh proposal rule per query (None: HU only). Here
    R_tr = 1 (unit trace, no trace-filling coordinate) and S_obj = max{1, ||C||_op} = 1.
    Every query uses the direct encoding (Hilbert dimension n), so C needs a zero diagonal."""
    C = require_zero_diagonal(C)

    def query(mu, eta):
        proposal = make_proposal() if make_proposal is not None else None
        return decide_feasibility(UniformDiagonalDual(C, mu), eta, proposal, **safeguard_kwargs)

    return calibrated_search(query, eps, kappa_sens_qubo(C), s_obj(1.0, np.linalg.norm(C, 2)),
                             log=log, initial_query=False)


def synthetic_cost_matrix(k: int, *, seed: int = 0, sparsity: int | None = 16) -> np.ndarray:
    """The synthetic family of Henze et al. (their `gen_C_til`): n = 2^k, C = C~ / ||C~||_inf
    with C~ = [[0, B], [B^T, 0]] and B an (n/2 x n/2) standard Gaussian matrix, masked by a
    random symmetric pattern until its busiest row has `sparsity` nonzeros (no mask if
    sparsity >= n/2, i.e. n <= 32 by default). So ||C||_op <= 1 and C_ii = 0.

    No solver here exploits the sparsity (every Gibbs-dual evaluation is a dense
    eigendecomposition). The default s = 16 is kept because it defines the instances: those
    of Henze et al.'s benchmark and of the HU results in benchmark/results/."""
    n = 2 ** k
    rng = np.random.default_rng(seed)
    half = n // 2
    B = rng.normal(size=(half, half))
    if sparsity is not None and sparsity < half:
        mask = np.zeros((half, half))
        while np.max(np.sum(mask, axis=1)) < sparsity:        # symmetric pairs
            i, j = int(rng.integers(half)), int(rng.integers(half))
            if i != j:
                mask[i, j] = mask[j, i] = 1.0
        B = B * mask
    C = np.block([[np.zeros((half, half)), B], [B.T, np.zeros((half, half))]])
    return C / np.linalg.norm(C, ord=np.inf)
