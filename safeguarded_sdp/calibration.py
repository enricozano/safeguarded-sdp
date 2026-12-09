"""
Tolerances that turn feasibility queries into a certified optimum.

An infeasibility certificate at threshold mu is exact (v* < mu). An eta-feasible state is
not: it may violate the equality rows by eta, which the optimum can exploit by at most
(dual multipliers) x eta. The query tolerance eta is therefore set from a bound on the
dual multipliers, once, before the search.

Normalised SDPs with the slack qubit (the paper's reduction from optimization to
feasibility). The QUBO searches use the direct objective row instead, whose eta-feasible
states satisfy Tr(C rho) >= mu - eta rather than mu - 2 eta, so the same calibration holds.
In the paper's notation, with trace bound R_tr, beta_0 = max{1, ||C||_op} and a bound
Lambda on the weighted dual multipliers sum_j beta_j |y_j*|:

    w   = eps / (2 R_tr beta_0)                  bracket width
    eta = eps / (2 R_tr (Lambda + 2 beta_0))     tolerance of every query

Here S_obj = R_tr beta_0 is the objective scale and kappa_sens = Lambda / beta_0, so that
w = eps / (2 S_obj) and eta = eps / (2 S_obj (kappa_sens + 2)).

Portfolio (scalar slack, minimisation; the paper's portfolio calibration):
    Gamma_port = beta_obj + sum_j |y_j*| beta_j; a feasible verdict implies
    mu >= mu* - R_tr Gamma_port eta, so w = eps / 2 and eta = eps / (2 R_tr Gamma_port).
"""
from __future__ import annotations

import math

import numpy as np


def s_obj(R_tr: float, C_op_norm: float) -> float:
    """S_obj = R_tr max{1, ||C||_op}: the original optimum is S_obj times the normalised one."""
    return float(R_tr) * max(1.0, float(C_op_norm))


def kappa_sens_uniform_diagonal(d: int) -> float:
    """kappa_sens for the uniform-diagonal SDP max Tr(C X) s.t. X_ii = r: its dual attains
    the optimum at multipliers with sum_i |y_i*| <= d ||C||_op <= d (no condition on the
    sign of C_ii, and no trace-filling coordinate needed since Tr X is fixed)."""
    if d <= 0:
        raise ValueError("d must be positive")
    return float(d)


def kappa_sens_qubo(C: np.ndarray) -> float:
    """kappa_sens = n for the trace-normalised QUBO relaxation with cost matrix C (n x n,
    ||C||_op <= 1): every query runs at eta = eps / (2 (n + 2))."""
    return kappa_sens_uniform_diagonal(C.shape[0])


def calibrate(eps_opt: float, kappa_sens: float, S_obj: float = 1.0) -> tuple[float, float]:
    """(w, eta): bracket width and the tolerance of every query."""
    if not 0.0 < eps_opt <= S_obj:
        raise ValueError("need 0 < eps_opt <= S_obj")
    return eps_opt / (2.0 * S_obj), eps_opt / (2.0 * S_obj * (kappa_sens + 2.0))


def max_queries(eps_opt: float, S_obj: float = 1.0) -> int:
    """1 + ceil(log2(4 S_obj / eps_opt)): feasibility calls of the calibrated search,
    including the initial query at mu = -1."""
    return 1 + math.ceil(math.log2(4.0 * S_obj / eps_opt))


def gamma_port(beta_obj: float, multipliers, betas) -> float:
    """Gamma_port = beta_obj + sum_j |y_j*| beta_j (portfolio calibration)."""
    return float(beta_obj + sum(abs(float(y)) * float(b) for y, b in zip(multipliers, betas)))


def calibrate_portfolio(eps: float, R_tr: float, gamma: float) -> tuple[float, float]:
    """(w, eta) = (eps/2, eps / (2 R_tr Gamma_port)) of the portfolio calibration."""
    return eps / 2.0, eps / (2.0 * R_tr * gamma)
