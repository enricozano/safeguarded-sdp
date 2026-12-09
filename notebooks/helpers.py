"""Shared by the two notebooks: colours and plotting style, the proposal rules compared, an
interior-point reference value, and the paper's two analytic boundary families."""
import math

import cvxpy as cp
import matplotlib.pyplot as plt
import numpy as np

from safeguarded_sdp import (GibbsDualObjective, GradientDescentProposal, NesterovProposal,
                             NewtonProposal, ScipyLBFGSProposal)

# one colour per method, the same in every figure
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2")
CRITICAL = "#dc3c3d"                          # a rejected proposal, a wrong verdict
INK, INK2, GRID, FILL = "#191919", "#6b6b6b", "#ececec", "#eaf1fb"

# the proposal rules compared: factory (None = HU alone), colour, marker
RULES = {
    "HU only":          (None, ORANGE, "s"),
    "gradient descent": (GradientDescentProposal, YELLOW, "v"),
    "Nesterov":         (NesterovProposal, MAGENTA, "^"),
    "L-BFGS":           (ScipyLBFGSProposal, BLUE, "o"),
    "Newton":           (NewtonProposal, VIOLET, "P"),
}


def use_style():
    plt.rcParams.update({
        "figure.dpi": 120, "font.size": 10, "axes.titlesize": 10.5, "axes.titlelocation": "left",
        "axes.titlepad": 10, "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5, "legend.frameon": False, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": INK2, "axes.linewidth": 0.7,
        "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.6,
        "mathtext.fontset": "dejavusans",
    })


def sdp_optimum(C):
    """v* = max Tr(C rho) s.t. rho >= 0, rho_jj = 1/N, by an interior-point method (Clarabel)."""
    N = C.shape[0]
    X = cp.Variable((N, N), PSD=True)
    return cp.Problem(cp.Maximize(cp.trace(C @ X)), [cp.diag(X) == 1.0 / N]).solve(solver=cp.CLARABEL)


def label_end(ax, x, y, text, dx=6, dy=0, **kw):
    """Direct label in ink colour next to the end of a line."""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va="center",
                color=INK, fontsize=8.5, **kw)


def legend_below(fig, names=tuple(RULES), extra=()):
    handles = [plt.Line2D([], [], color=RULES[n][1], marker=RULES[n][2], ms=6, mec="white", mew=0.5, label=n)
               for n in names]
    fig.legend(handles=handles + list(extra), loc="lower center", ncols=len(handles) + len(extra),
               bbox_to_anchor=(0.5, -0.005), handlelength=1.6, columnspacing=1.1)


# ----------------------------------------------------- the paper's analytic boundary families

class Needle:
    """max Tr(P rho), P = |1><1| on C^N, target Tr(P rho) = 1: Gibbs dual in closed form (m = 1)."""

    def __init__(self, N):
        self.N, self.m, self.b = N, 1, np.array([1.0])

    def _a(self, lam):
        log_Z = np.logaddexp(-float(lam[0]), np.log(self.N - 1))
        return log_Z, np.exp(-float(lam[0]) - log_Z)           # log Z, Tr(P rho)

    def __call__(self, lam):
        log_Z, a = self._a(lam)
        return log_Z + float(lam[0]), np.array([1.0 - a])

    def hessian(self, lam):
        _, a = self._a(lam)
        return np.array([[a * (1.0 - a)]])

    def residual(self, t):
        """Residual along the ray lambda = t."""
        return (self.N - 1) / (math.exp(t) + self.N - 1)


def elliptope(q):
    """C = (1/q) sum_j X_j on q qubits with every parity constraint <Z_A> = 0 and target
    Tr(C rho) = 1 (N = 2^q): explicit observables [C, Z_A for every nonempty A]."""
    X, Z, I2 = np.array([[0.0, 1.0], [1.0, 0.0]]), np.diag([1.0, -1.0]), np.eye(2)

    def kron_all(ops):
        out = np.ones((1, 1))
        for o in ops:
            out = np.kron(out, o)
        return out

    C = sum(kron_all([X if k == j else I2 for k in range(q)]) for j in range(q)) / q
    parities = [kron_all([Z if (A >> k) & 1 else I2 for k in range(q)]) for A in range(1, 2 ** q)]
    problem = GibbsDualObjective(np.stack([C] + parities), np.r_[1.0, np.zeros(2 ** q - 1)])
    problem.residual = lambda t: 1 - math.tanh(t / q)          # along the ray lambda = (t, 0, ..., 0)
    return problem


def closed_forms(family, eps, N=None, q=None):
    """The paper's update counts: radius-one clipped Newton (upper bound), canonical HU with
    steps eps/16, and the two-sided bound on the safeguard's HU fallback (eps_bar = 7 eps / 8)."""
    eb = 7 * eps / 8
    if family == "needle":
        I = lambda h: 4 * math.log((N - 1) * (1 - h) / h) + 4 * (1 / h - 1 - 1 / (N - 1))   # noqa: E731
        a = 1.0
        clip = math.ceil(math.log((N - 1) * (1 - eb) / eb))
        canonical = math.ceil(16 / eps * math.log((N - 1) * (1 - eps) / eps))
    else:
        I = lambda h: q * (2 / h - 2 + math.log(2 / h - 1))                                  # noqa: E731
        a = 2.0 / q
        clip = math.ceil(q / 2 * math.log(2 / eb - 1))
        canonical = math.ceil(8 * q / eps * math.log(2 / eps - 1))
    return {"clipped_newton": clip, "canonical_hu": canonical,
            "hu_lo": math.exp(-a / 4) * I(eps), "hu_hi": 7 / 6 * I(7 * eps / 8) + 1}


def canonical_hu_steps(residual, eps):
    """Smallest k with residual(k eps/16) <= eps, by iterating along the ray."""
    k, t = 0, 0.0
    while residual(t) > eps:
        k, t = k + 1, t + eps / 16
    return k
