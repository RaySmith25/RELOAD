"""Strict FREE reproduction components.

The default package intentionally contains no FREE(relax) implementation.
"""

from .coupling import CouplingResult, reflection_maximal_coupling
from .schedules import FixedPosteriorDDPMSchedule, TransitionStatistics

__all__ = [
    "CouplingResult",
    "FixedPosteriorDDPMSchedule",
    "TransitionStatistics",
    "reflection_maximal_coupling",
]

