"""
Threshold queries as expectation matching.

A query "is v* >= mu?" for the normalised SDP  v* = max Tr(C rho)  s.t.  Tr(A_j rho) = b_j,
rho a density matrix, must be posed as exact expectation matching (the Gibbs dual has free
multipliers, so equality rows only). Two ways to write the objective row:

* the bounded slack-qubit reduction of the paper, on C^D (x) C^2:

      A_j (x) I_2,                         target b_j          (j = 1..m0),
      (C (x) I_2 + I_D (x) Z) / 2,         target (mu + 1)/2,      Z = diag(1, -1).

  The objective row reads c + z = mu + 1 with c = Tr(C rho), z = <Z> in [-1, 1], i.e.
  c - mu = 1 - z in [0, 2]: the qubit is a bounded slack. Matching is feasible iff v* >= mu
  for every mu in [-1, 1], and an eta-feasible state has Tr(C rho) >= mu - 2 eta.

* the direct row Tr(C rho) = mu, on C^D. The feasible states attain every value in an
  interval [v_min, v*], so this is feasible iff v* >= mu only when mu >= v_min; below v_min it
  is infeasible although v* >= mu. In the uniform-diagonal QUBO SDP the maximally mixed state
  I/n is feasible with value Tr(C)/n, so v_min <= Tr(C)/n and the direct row is exact for every
  mu >= Tr(C)/n: for every mu >= 0 when C has a zero diagonal, as in the synthetic and
  logistics instances. An eta-feasible state has Tr(C rho) >= mu - eta.

The QUBO searches (qubo.py, benchmark/experiments/) use the direct row, and the slack qubit is
for general SDPs. UniformDiagonalDual refuses a direct query below Tr(C)/n.

slack_qubit_threshold       the slack-qubit encoding for any normalised observables (explicit matrices)
qubo_threshold_observables  the QUBO case, explicit: projectors |j><j| with b_j = 1/n, plus the objective row
UniformDiagonalDual         the Gibbs dual of the QUBO case without forming the observables
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .gibbs_dual import gibbs_spectrum, kubo_mori_weights

PAULI_Z = np.diag([1.0, -1.0])


def slack_qubit_threshold(A, b, C, mu: float) -> tuple[np.ndarray, np.ndarray]:
    """Observables (m0 + 1, 2D, 2D) and target of the slack-qubit reduction, for normalised
    observables A (m0, D, D) with targets b, normalised objective C (||C||_op <= 1)."""
    A, C = np.asarray(A, dtype=np.float64), np.asarray(C, dtype=np.float64)
    if not -1.0 <= mu <= 1.0:
        raise ValueError("the threshold mu must lie in [-1, 1]")
    I2, ID = np.eye(2), np.eye(C.shape[0])
    obs = [np.kron(Aj, I2) for Aj in A] + [0.5 * (np.kron(C, I2) + np.kron(ID, PAULI_Z))]
    return np.stack(obs), np.append(np.asarray(b, dtype=np.float64), 0.5 * (mu + 1.0))


def check_cost_matrix(C: np.ndarray) -> np.ndarray:
    C = np.asarray(C, dtype=np.float64)
    if C.ndim != 2 or C.shape[0] != C.shape[1] or not np.allclose(C, C.T):
        raise ValueError("C must be a real symmetric square matrix")
    if np.linalg.norm(C, 2) > 1.0 + 1e-9:
        raise ValueError("||C||_op > 1: normalise C first")
    return C


def check_direct_threshold(C: np.ndarray, mu: float) -> None:
    """The direct row Tr(C rho) = mu answers "v* >= mu?" only for mu >= Tr(C)/n (the value of
    the feasible state I/n); refuse anything below."""
    if mu < np.trace(C) / C.shape[0] - 1e-12:
        raise ValueError(f"the direct encoding is exact only for mu >= Tr(C)/n = {np.trace(C) / C.shape[0]:.6g}, "
                         f"not mu = {mu:.6g}: use slack=True")


def qubo_threshold_observables(C: np.ndarray, mu: float, slack: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """The uniform-diagonal SDP max Tr(C rho), <j|rho|j> = 1/n: observables (|1><1|, ..., |n><n|, C)
    with targets (1/n, ..., 1/n, mu) on C^n, or with slack=True the slack-qubit version on
    C^2n. m = n + 1; lambda = (lambda_1..n, lambda_obj)."""
    C = check_cost_matrix(C)
    n = C.shape[0]
    projectors = np.stack([np.diag(e) for e in np.eye(n)])
    if slack:
        return slack_qubit_threshold(projectors, np.full(n, 1.0 / n), C, mu)
    check_direct_threshold(C, mu)
    return np.concatenate([projectors, C[None]]), np.append(np.full(n, 1.0 / n), float(mu))


class UniformDiagonalDual:
    """The Gibbs dual of the QUBO threshold query with one n x n eigendecomposition and
    O(n^2) memory, for either encoding. With K = Diag(lambda_1..n) + s lambda_obj C:

        direct (default, s = 1):   H_lambda = K on C^n;
        slack=True (s = 1/2):      H_lambda = K (x) I_2 + (lambda_obj / 2) I_n (x) Z on C^2n,
                                   never formed: Z_lambda = Tr exp(-K) * 2 cosh(lambda_obj / 2),
                                   rho_lambda = rho_K (x) omega, Tr(Z omega) = -tanh(lambda_obj / 2).

    Agrees with GibbsDualObjective(*qubo_threshold_observables(C, mu, slack)) to machine
    precision. The direct encoding refuses mu < Tr(C)/n, where it would answer the wrong question."""

    def __init__(self, C: np.ndarray, mu: float, slack: bool = False):
        C = check_cost_matrix(C)
        self.n = C.shape[0]
        self.slack = bool(slack)
        self.mu = float(mu)
        if not self.slack:
            check_direct_threshold(C, self.mu)
        self.N = 2 * self.n if self.slack else self.n     # Hilbert dimension of the feasibility problem
        self.m = self.n + 1
        self._s = 0.5 if self.slack else 1.0
        self.b = np.append(np.full(self.n, 1.0 / self.n), 0.5 * (self.mu + 1.0) if self.slack else self.mu)
        self.C = C
        self._C_mul = sp.csr_matrix(C) if np.count_nonzero(C) < 0.05 * C.size else C
        self._diag = np.diag_indices(self.n)

    def _spectrum(self, lam):
        lam = np.asarray(lam, dtype=np.float64)
        K = (self._s * lam[-1]) * self.C
        K[self._diag] += lam[:-1]
        e, V = np.linalg.eigh(K)
        log_ZK, p = gibbs_spectrum(e)
        return lam, e, V, log_ZK, p

    def __call__(self, lam: np.ndarray) -> tuple[float, np.ndarray]:
        lam, _, V, log_Z, p = self._spectrum(lam)
        a = np.empty(self.m)
        a[:-1] = (V * V) @ p                                            # <j|rho_K|j>
        tr_C = float(p @ np.einsum("il,il->l", V, self._C_mul @ V))     # Tr(rho_K C)
        a[-1] = self._s * tr_C
        if self.slack:
            x = 0.5 * lam[-1]
            log_Z += abs(x) + np.log1p(np.exp(-2.0 * abs(x)))          # + log(2 cosh x)
            a[-1] -= 0.5 * np.tanh(x)
        return log_Z + float(lam @ self.b), self.b - a

    def hessian(self, lam: np.ndarray) -> np.ndarray:
        """Kubo-Mori covariance: the covariance under rho_K of (|1><1|, ..., |n><n|, s C),
        plus Var_omega(Z)/4 in the objective entry with the slack qubit. O(n^4) time: for small n."""
        lam, e, V, _, p = self._spectrum(lam)
        Phi = kubo_mori_weights(e, p)
        Ct = self._s * (V.T @ (self._C_mul @ V))
        a = np.append((V * V) @ p, float(p @ np.diag(Ct)))
        H = np.empty((self.m, self.m))
        R = (V[:, :, None] * V[:, None, :] * np.sqrt(Phi)).reshape(self.n, -1)
        H[:-1, :-1] = R @ R.T
        H[:-1, -1] = H[-1, :-1] = np.einsum("ik,kl,il->i", V, Ct * Phi, V, optimize=True)
        H[-1, -1] = float(np.sum(Ct * Ct * Phi))
        H -= np.outer(a, a)
        if self.slack:
            H[-1, -1] += 0.25 * (1.0 - np.tanh(0.5 * lam[-1]) ** 2)
        return H
