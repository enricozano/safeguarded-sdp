"""Safeguarded Hamiltonian Updates for semidefinite programming.

Gibbs-dual feasibility queries decided by a safeguarded algorithm (any proposal rule, with a
certified Hamiltonian Update fallback), and the binary searches that turn them into a
certified interval for an SDP optimum. See README.md in this directory.
"""
from .calibration import calibrate, calibrate_portfolio
from .encoding import UniformDiagonalDual, qubo_threshold_observables, slack_qubit_threshold
from .gibbs_dual import GibbsDualObjective
from .proposals import (ClippedNewtonProposal, GradientDescentProposal, NesterovProposal,
                        NewtonProposal, Proposal, ScipyLBFGSProposal)
from .qubo import qubo_search, synthetic_cost_matrix
from .safeguard import FeasibilityResult, decide_feasibility
from .search import bisect, calibrated_search, min_threshold_search

__all__ = [
    "GibbsDualObjective", "decide_feasibility", "FeasibilityResult",
    "Proposal", "GradientDescentProposal", "NesterovProposal",
    "ScipyLBFGSProposal", "NewtonProposal", "ClippedNewtonProposal",
    "UniformDiagonalDual", "slack_qubit_threshold", "qubo_threshold_observables",
    "bisect", "calibrated_search", "min_threshold_search", "calibrate", "calibrate_portfolio",
    "qubo_search", "synthetic_cost_matrix",
]
