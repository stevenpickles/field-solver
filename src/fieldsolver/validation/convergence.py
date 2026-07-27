"""Convergence studies: measure the order of accuracy a solver actually achieves.

A field solver that produces a plausible number is worthless; a field solver that
produces a number *and* demonstrates it is converging at the theoretically expected
rate is trustworthy. This module provides the second part.

The central object is :class:`ConvergenceStudy`, which evaluates a solver over a
ladder of mesh refinements and fits the observed order of accuracy ``p`` in

    error(h) ~ C * h^p

Two modes are supported:

**Reference known.** When an exact answer exists (the coax and stripline oracles in
``tests/analytic/exact.py``), errors are measured directly and ``p`` comes from a
least-squares fit of ``log(error)`` against ``log(h)``.

**Reference unknown.** For geometries with no closed form -- which is most of the
interesting ones -- the exact value, the constant, and the order are all fitted
simultaneously from the sequence itself via Richardson extrapolation. This still
gives a meaningful accuracy claim, and the extrapolated limit is a far better
estimate of truth than the finest mesh alone.

Expected orders, for reference when setting assertions:

===========================  ==================  =====================
Quantity                     Linear elements     Quadratic elements
===========================  ==================  =====================
Field / energy norm          O(h^1)              O(h^2)
Capacitance (energy funcs.)  O(h^2)              O(h^4)
===========================  ==================  =====================

Energy-derived functionals such as capacitance converge at roughly twice the rate
of the field itself, because the energy is stationary with respect to errors in the
solution. Asserting the field-norm rate for a capacitance study would therefore pass
trivially and prove nothing -- assert the doubled rate.

A caveat worth stating plainly: **singularities break these rates.** At a right-angle
metal corner the charge density diverges as ``r^(-1/3)``, and uniform refinement
around it degrades the observed order regardless of element order. Recovering the
nominal rate requires graded meshes. A convergence study that reports a
disappointing ``p`` on a sharp-cornered trace is usually reporting a meshing
problem, not a solver bug.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

__all__ = [
    "ConvergenceStudy",
    "assert_converges_at_order",
    "richardson_extrapolate",
    "run_convergence_study",
]


@dataclass
class ConvergenceStudy:
    """Results of evaluating a quantity over a ladder of mesh refinements.

    Attributes
    ----------
    h
        Refinement parameter for each run, in decreasing order (finest last).
        Any measure proportional to element size works -- what matters for the
        fitted order is the ratio between successive entries, not the absolute
        scale.
    values
        The computed quantity at each refinement.
    reference
        Exact value, if known. ``None`` triggers Richardson extrapolation.
    dofs
        Degrees of freedom at each refinement, if the solver reported them. Used
        only for reporting cost alongside accuracy.
    label
        Human-readable name of the quantity, used in the report table.
    """

    h: np.ndarray
    values: np.ndarray
    reference: float | None = None
    dofs: np.ndarray | None = None
    label: str = "quantity"
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.h = np.asarray(self.h, dtype=float)
        self.values = np.asarray(self.values, dtype=float)
        if self.h.shape != self.values.shape:
            raise ValueError(
                f"h and values must have matching shapes, "
                f"got {self.h.shape} and {self.values.shape}"
            )
        if self.h.size < 3:
            raise ValueError(
                f"need at least 3 refinements to fit an order, got {self.h.size}"
            )
        if np.any(self.h <= 0):
            raise ValueError("refinement parameters must be positive")
        if np.any(np.diff(self.h) >= 0):
            raise ValueError(
                "refinements must be ordered coarse-to-fine (strictly decreasing h)"
            )
        if self.dofs is not None:
            self.dofs = np.asarray(self.dofs)

    # ----------------------------------------------------------------------------

    @property
    def best_estimate(self) -> float:
        """The most trustworthy value available: the reference, else the Richardson limit."""
        if self.reference is not None:
            return float(self.reference)
        return self.richardson_limit

    @property
    def richardson_limit(self) -> float:
        """Extrapolated ``h -> 0`` limit, fitted from the sequence itself."""
        return self._fit()[0]

    @property
    def observed_order(self) -> float:
        """Fitted order of accuracy ``p``.

        With a known reference this is the slope of ``log(error)`` against
        ``log(h)``. Without one it comes from the three-parameter Richardson fit.
        """
        if self.reference is None:
            return self._fit()[1]
        return self._order_against_reference()

    @property
    def errors(self) -> np.ndarray:
        """Absolute error at each refinement, against :attr:`best_estimate`."""
        return np.abs(self.values - self.best_estimate)

    @property
    def relative_errors(self) -> np.ndarray:
        """Relative error at each refinement, against :attr:`best_estimate`."""
        target = self.best_estimate
        if target == 0.0:
            raise ZeroDivisionError(
                "cannot form relative errors against a zero reference value"
            )
        return self.errors / abs(target)

    @property
    def is_converging(self) -> bool:
        """True when errors decrease monotonically -- the minimum bar for a valid study.

        A study whose errors wander is not in the asymptotic regime, and any order
        fitted from it is meaningless regardless of how good the number looks.
        """
        errors = self.errors
        # Ignore the finest point when it is compared against a Richardson limit
        # derived from it, since that error is fitted to be small by construction.
        if self.reference is None:
            errors = errors[:-1]
        return bool(np.all(np.diff(errors) < 0.0))

    # ----------------------------------------------------------------------------

    def _order_against_reference(self) -> float:
        """Least-squares slope of log(error) vs log(h)."""
        errors = np.abs(self.values - float(self.reference))
        # A run that hits the reference exactly gives log(0); drop such points
        # rather than poisoning the fit with -inf.
        usable = errors > 0.0
        if usable.sum() < 2:
            raise ValueError(
                "cannot fit an order: fewer than two refinements have nonzero error "
                "(the solver may be exact for this case, which is not a failure)"
            )
        slope, _ = np.polyfit(np.log(self.h[usable]), np.log(errors[usable]), 1)
        return float(slope)

    def _fit(self) -> tuple[float, float]:
        """Fit ``value(h) = limit + C*h^p``, returning ``(limit, p)``.

        Solved by a 1-D search on ``p``: for any trial ``p`` the model is linear in
        ``limit`` and ``C``, so those come from an exact least-squares solve and only
        ``p`` needs searching. That is far more robust than a general three-parameter
        nonlinear fit, which is easy to start outside its basin of attraction.
        """
        if "fit" in self._cache:
            return self._cache["fit"]

        h, u = self.h, self.values

        def residual_for(p: float) -> tuple[float, float, float]:
            # Design matrix [1, h^p]; solve for [limit, C].
            a = np.column_stack([np.ones_like(h), h**p])
            coeffs, *_ = np.linalg.lstsq(a, u, rcond=None)
            resid = float(np.sum((a @ coeffs - u) ** 2))
            return resid, float(coeffs[0]), float(coeffs[1])

        # Seed from a Richardson triple on the finest three points when the ladder
        # has a usable constant ratio there; otherwise scan.
        best = (math.inf, 0.0, 0.0, 1.0)
        for p in np.linspace(0.25, 8.0, 311):
            resid, limit, _c = residual_for(float(p))
            if resid < best[0]:
                best = (resid, limit, _c, float(p))

        # Golden-section refinement around the best grid point.
        lo, hi = max(0.05, best[3] - 0.05), best[3] + 0.05
        for _ in range(60):
            mid_lo = lo + 0.382 * (hi - lo)
            mid_hi = lo + 0.618 * (hi - lo)
            if residual_for(mid_lo)[0] < residual_for(mid_hi)[0]:
                hi = mid_hi
            else:
                lo = mid_lo
        p_final = 0.5 * (lo + hi)
        _, limit, _ = residual_for(p_final)

        result = (limit, p_final)
        self._cache["fit"] = result
        return result

    # ----------------------------------------------------------------------------

    def table(self) -> str:
        """Render the study as a fixed-width table for logs and validation reports."""
        target = self.best_estimate
        source = "exact" if self.reference is not None else "Richardson limit"

        lines = [
            f"Convergence study: {self.label}",
            f"  reference ({source}): {target:.10g}",
            f"  observed order:       {self.observed_order:.3f}",
            f"  monotonic:            {'yes' if self.is_converging else 'NO'}",
            "",
        ]
        has_dofs = self.dofs is not None
        header = f"  {'h':>12}  {'dofs':>9}  {'value':>18}  {'rel error':>12}  {'rate':>7}"
        if not has_dofs:
            header = f"  {'h':>12}  {'value':>18}  {'rel error':>12}  {'rate':>7}"
        lines.append(header)
        lines.append("  " + "-" * (len(header) - 2))

        errors = self.errors
        for i in range(self.h.size):
            rel = errors[i] / abs(target) if target != 0 else float("nan")
            # Local rate between consecutive refinements: log(e1/e2)/log(h1/h2).
            if i == 0 or errors[i] <= 0 or errors[i - 1] <= 0:
                rate = "     --"
            else:
                rate_val = math.log(errors[i - 1] / errors[i]) / math.log(
                    self.h[i - 1] / self.h[i]
                )
                rate = f"{rate_val:7.2f}"
            if has_dofs:
                lines.append(
                    f"  {self.h[i]:12.5g}  {self.dofs[i]:9d}  "
                    f"{self.values[i]:18.10g}  {rel:12.3e}  {rate}"
                )
            else:
                lines.append(
                    f"  {self.h[i]:12.5g}  {self.values[i]:18.10g}  "
                    f"{rel:12.3e}  {rate}"
                )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.table()


# ================================================================================


def run_convergence_study(
    solve: Callable[[float], float | tuple[float, int]],
    refinements: Sequence[float],
    reference: float | None = None,
    label: str = "quantity",
) -> ConvergenceStudy:
    """Evaluate ``solve`` across a refinement ladder and fit the order of accuracy.

    Parameters
    ----------
    solve
        Called once per refinement with the refinement parameter. Returns either the
        computed quantity, or a ``(quantity, dofs)`` pair so the report can show cost
        alongside accuracy.
    refinements
        Refinement parameters, coarse to fine. A constant ratio between successive
        entries (halving is conventional) gives the cleanest fit, but is not
        required. At least three are needed to fit an order.
    reference
        Exact value if one is known. When omitted, the limit is extrapolated.
    label
        Name of the quantity, for the report.

    Examples
    --------
    >>> study = run_convergence_study(
    ...     lambda h: 1.0 + 3.0 * h**2, [0.4, 0.2, 0.1, 0.05], reference=1.0
    ... )
    >>> round(study.observed_order, 6)
    2.0
    """
    refinements = list(refinements)
    values: list[float] = []
    dofs: list[int] = []

    for h in refinements:
        outcome = solve(h)
        if isinstance(outcome, tuple):
            value, n = outcome
            dofs.append(int(n))
        else:
            value = outcome
        values.append(float(value))

    return ConvergenceStudy(
        h=np.asarray(refinements, dtype=float),
        values=np.asarray(values, dtype=float),
        reference=reference,
        dofs=np.asarray(dofs, dtype=int) if dofs else None,
        label=label,
    )


def richardson_extrapolate(
    values: Sequence[float], ratio: float
) -> tuple[float, float]:
    """Estimate the exact limit and order from three values at a constant mesh ratio.

    Given ``u1, u2, u3`` computed at mesh sizes ``h``, ``h/ratio``, ``h/ratio^2``
    and assuming ``u(h) = u_exact + C*h^p``::

        p       = ln|(u1 - u2) / (u2 - u3)| / ln(ratio)
        u_exact = u3 - (u2 - u3) / (ratio^p - 1)

    The correction *subtracts*: writing ``d2 = u2 - u3 = C*h3^p*(ratio^p - 1)`` gives
    ``C*h3^p = d2/(ratio^p - 1)``, which is precisely the error still present in
    ``u3``, so it must be removed rather than added.

    Returns
    -------
    ``(limit, order)``

    Raises
    ------
    ValueError
        If the differences do not shrink, which means the sequence is not in the
        asymptotic regime and extrapolating it would invent precision that the data
        does not contain.
    """
    if len(values) != 3:
        raise ValueError(f"Richardson extrapolation needs exactly 3 values, got {len(values)}")
    if ratio <= 1.0:
        raise ValueError(f"refinement ratio must exceed 1, got {ratio}")

    u1, u2, u3 = (float(v) for v in values)
    d1, d2 = u1 - u2, u2 - u3

    if d2 == 0.0:
        raise ValueError("the two finest values are identical; cannot fit an order")
    if abs(d2) >= abs(d1):
        raise ValueError(
            "successive differences are not shrinking, so the sequence is not in the "
            "asymptotic regime; refine further before extrapolating"
        )

    order = math.log(abs(d1 / d2)) / math.log(ratio)
    limit = u3 - d2 / (ratio**order - 1.0)
    return limit, order


def assert_converges_at_order(
    study: ConvergenceStudy,
    expected: float,
    tol: float = 0.3,
    require_monotonic: bool = True,
) -> None:
    """Assert that a study achieved its theoretical order of accuracy.

    Parameters
    ----------
    study
        The completed study.
    expected
        Theoretical order. For capacitance from an energy functional this is roughly
        twice the element order -- see the module docstring.
    tol
        Allowed shortfall. The observed order must exceed ``expected - tol``.
        Exceeding the expected order is never a failure (superconvergence happens);
        only falling short is.
    require_monotonic
        Also require that errors decrease monotonically. Leave this on unless the
        study is known to be near round-off, where errors legitimately plateau.

    Raises
    ------
    AssertionError
        With the full study table attached, so a CI failure is diagnosable without
        re-running anything.
    """
    if require_monotonic and not study.is_converging:
        raise AssertionError(
            f"errors are not decreasing monotonically, so the fitted order is not "
            f"meaningful.\n\n{study.table()}"
        )

    observed = study.observed_order
    if observed < expected - tol:
        raise AssertionError(
            f"observed order {observed:.3f} falls short of the expected "
            f"{expected:.3f} (tolerance {tol}).\n\n{study.table()}"
        )
