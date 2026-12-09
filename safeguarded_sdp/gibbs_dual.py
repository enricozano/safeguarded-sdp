"""
The Gibbs dual (maximum-entropy dual) for explicit Hermitian observables A_1..A_m,
||A_i||_op <= 1, and a target b in [-1, 1]^m:

    H_lambda    = sum_i lambda_i A_i,         rho_lambda = exp(-H_lambda) / Z_lambda,
    F_b(lambda) = log Z_lambda + lambda^T b                     (log-partition objective)
    grad F_b    = b - a(rho_lambda),  a_i = Tr(rho_lambda A_i)  (gradient = residual)
    Hessian     = Kubo-Mori covariance of the A_i under rho_lambda

One call returns (F_b, grad F_b) at the same point: one evaluation of the LogPart and Grad
primitives of the paper's oracle model, here computed exactly by one dense
eigendecomposition.

Any object with the same interface (`__call__`, `b`, `m`, `N`, optionally `hessian`)
can be passed to the safeguard, e.g. encoding.UniformDiagonalDual.
"""
from __future__ import annotations

import numpy as np


def gibbs_spectrum(energies: np.ndarray) -> tuple[float, np.ndarray]:
    """(log sum_k exp(-e_k), p) with p_k = exp(-e_k) / Z, computed without overflow."""
    w = -np.asarray(energies, dtype=np.float64)
    shift = float(w.max())
    q = np.exp(w - shift)
    Z = float(q.sum())
    return shift + np.log(Z), q / Z


def kubo_mori_weights(energies: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Phi_kl = (p_k - p_l) / (e_l - e_k), Phi_kk = p_k: the divided differences of
    exp(-e)/Z at the eigenvalues e of H, so that the Kubo-Mori covariance is
    sum_kl (X)_kl (Y)_lk Phi_kl - Tr(rho X) Tr(rho Y) in the eigenbasis of H.
    Written as p_low * (1 - exp(-|e_k - e_l|)) / |e_k - e_l| (p_low = p at the lower
    energy), which neither cancels for close eigenvalues nor overflows for far ones."""
    e = np.asarray(energies, dtype=np.float64)
    d = np.abs(e[:, None] - e[None, :])
    p_low = np.where(e[:, None] <= e[None, :], p[:, None], p[None, :])
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(d > 1e-12, -np.expm1(-d) / d, 1.0 - 0.5 * d)
    return p_low * ratio


class GibbsDualObjective:
    """F_b and its gradient for a stack of real symmetric observables (m, N, N)."""

    def __init__(self, observables, b):
        A = np.asarray(observables, dtype=np.float64)
        if A.ndim != 3 or A.shape[1] != A.shape[2] or A.shape[0] == 0:
            raise ValueError("observables must have shape (m, N, N) with m >= 1")
        self.A = A
        self.m, self.N = A.shape[0], A.shape[1]
        self.b = np.asarray(b, dtype=np.float64)
        if self.b.shape != (self.m,):
            raise ValueError("b must have length m")

    def hamiltonian(self, lam: np.ndarray) -> np.ndarray:
        return np.tensordot(np.asarray(lam, dtype=np.float64), self.A, axes=1)

    def _eigh(self, lam):
        """Spectrum (e, V) of H_lambda, computed as minus that of -H_lambda: the same in
        exact arithmetic, and it keeps the stored portfolio results bit-for-bit."""
        w, V = np.linalg.eigh(-self.hamiltonian(lam))
        return -w, V

    def __call__(self, lam: np.ndarray) -> tuple[float, np.ndarray]:
        lam = np.asarray(lam, dtype=np.float64)
        e, V = self._eigh(lam)
        log_Z, p = gibbs_spectrum(e)
        rho = (V * p) @ V.T
        a = np.einsum("jk,ijk->i", rho, self.A)          # Tr(rho A_i), A_i symmetric
        return log_Z + float(lam @ self.b), self.b - a

    def hessian(self, lam: np.ndarray) -> np.ndarray:
        """Exact Hessian of F_b (Kubo-Mori covariance), for Newton-type proposals."""
        e, V = self._eigh(lam)
        _, p = gibbs_spectrum(e)
        At = np.einsum("ka,iab,bl->ikl", V.T, self.A, V, optimize=True)
        a = np.einsum("ikk,k->i", At, p)
        B = (At * np.sqrt(kubo_mori_weights(e, p))).reshape(self.m, -1)
        return B @ B.T - np.outer(a, a)
