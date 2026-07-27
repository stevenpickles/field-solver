"""Validation tooling: convergence studies, error norms, and report generation.

These are first-class parts of the package rather than test helpers, because
"how accurate is this answer" is a question a user of a field solver must be able
to ask at runtime, not only a question the test suite asks at build time.
"""

from .convergence import (
    ConvergenceStudy,
    assert_converges_at_order,
    richardson_extrapolate,
    run_convergence_study,
)

__all__ = [
    "ConvergenceStudy",
    "assert_converges_at_order",
    "richardson_extrapolate",
    "run_convergence_study",
]
