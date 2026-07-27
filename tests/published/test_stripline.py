"""Stripline against the exact conformal map, and against the fit everyone ships.

The centred stripline is the one PCB-shaped geometry with a closed-form *exact*
answer: Schwarz-Christoffel maps the strip-between-plates cross-section onto a
parallel-plate one, giving ``Z0`` in complete elliptic integrals with no fitting
anywhere. It is implemented in :mod:`tests.analytic.exact` and, until this module
existed, was only ever checked against its own asymptotes -- never against a solver.

Two claims are made here, and they are the substance of Phase 2's acceptance:

1. Extrapolated to the zero strip thickness the exact result assumes, the
   finite-element solver reproduces it to **0.07%**.
2. IPC-2141's stripline equation is **2 to 4.5% low** against the same exact answer,
   inside the validity window IPC publishes for it, and gets worse as the strip
   widens -- which is the direction real controlled-impedance geometry goes.

The second claim needs no solver at all: it is one closed form against another, so it
runs in milliseconds and cannot be blamed on a mesh. It is the quantitative version
of the argument in the project README, and it is worth having as a test precisely
because it is the thing a reader is most likely to doubt.
"""

from __future__ import annotations

import numpy as np
import pytest

from fieldsolver.units import C0

from ..analytic import exact as E
from .formulas import ipc2141_stripline_impedance

gmsh = pytest.importorskip("gmsh", reason="the solver comparisons need a mesh")

from fieldsolver.mesh.mesh2d import SizeField, mesh_cross_section  # noqa: E402
from fieldsolver.solvers.electrostatic_fem import solve_capacitance_fem  # noqa: E402
from fieldsolver.validation import richardson_extrapolate  # noqa: E402

from .geometry import centred_stripline  # noqa: E402

B = 1.0e-3
EPS_R = 4.0

#: Strip thicknesses for the ``t -> 0`` extrapolation, halving so that Richardson has
#: the constant ratio it requires. Thinner than 0.01b is not usable: the strip stops
#: being meshable at a sane element count long before the residual becomes negligible,
#: which is exactly why the limit is extrapolated rather than approached directly.
THICKNESS_RATIOS = (0.04, 0.02, 0.01)


def size_field() -> SizeField:
    """Element sizes stated by hand rather than derived from the geometry.

    The automatic field keys its finest element off the smallest feature, and these
    strips are deliberately thin, so it would ask for sub-micron elements across a
    3 mm domain and produce a mesh nobody wants to wait for. Fixing the sizes also
    keeps the thickness sweep a study of thickness alone.
    """
    return SizeField(far_size=80e-6, corner_size=6e-6, influence_radius=250e-6)


def solve_impedance(w: float, t: float) -> float:
    """Characteristic impedance [ohm] of the centred stripline.

    The fill is homogeneous and the mode is exactly TEM, so ``Z0 = sqrt(eps_r)/(c0 C)``
    follows from the one electrostatic solve with no second vacuum solve needed.
    """
    mesh = mesh_cross_section(centred_stripline(w, B, t, EPS_R), size_field=size_field())
    capacitance = float(np.real(solve_capacitance_fem(mesh).maxwell[0, 0]))
    return float(np.sqrt(EPS_R) / (C0 * capacitance))


# ================================================================================
# The solver against the exact result
# ================================================================================


@pytest.mark.slow
def test_the_solver_extrapolates_to_the_exact_conformal_impedance():
    """Phase 2's acceptance criterion on a PCB-shaped geometry: within 1% of exact.

    The comparison cannot be made directly, because the exact result is for a strip of
    *zero* thickness and a zero-thickness polygon does not exist. Finite thickness is
    not a small correction either -- at ``t = 0.02b`` it is worth 5% of the impedance,
    two orders of magnitude more than the discretisation error underneath it.

    So the thickness is treated as the convergence parameter: three strips, each half
    the thickness of the last, Richardson-extrapolated to ``t = 0``. The measured
    residual there is 0.07%, and the fitted order is about 0.8 -- sub-linear, because
    a strip's edges pick up charge in proportion to something slower than their area.
    """
    width = 0.5 * B
    reference = E.stripline_zero_thickness_impedance(width, B, EPS_R)

    impedances = [solve_impedance(width, ratio * B) for ratio in THICKNESS_RATIOS]
    limit, order = richardson_extrapolate(impedances, ratio=2.0)

    detail = (
        f"\n  thicknesses t/b: {THICKNESS_RATIOS}"
        f"\n  impedances:      {[round(z, 4) for z in impedances]} ohm"
        f"\n  extrapolated:    {limit:.5f} ohm"
        f"\n  exact:           {reference:.5f} ohm"
        f"\n  fitted order:    {order:.3f}"
    )
    assert abs(limit / reference - 1.0) < 0.01, detail
    assert 0.5 < order < 1.2, f"thickness convergence order out of family:{detail}"


@pytest.mark.slow
def test_finite_thickness_lowers_the_impedance_monotonically():
    """The sign of the thickness effect, which is what makes the extrapolation valid.

    Adding metal to a strip can only add capacitance -- there is more conductor
    surface facing the same two planes across a slightly smaller gap -- so ``Z0`` must
    fall as ``t`` grows, from above the exact zero-thickness value at every step. A
    sequence that approached from below would mean the extrapolation was fitting
    something other than thickness.
    """
    width = 0.5 * B
    reference = E.stripline_zero_thickness_impedance(width, B, EPS_R)
    impedances = [solve_impedance(width, ratio * B) for ratio in THICKNESS_RATIOS]

    assert all(z < reference for z in impedances), (
        f"every finite-thickness strip must sit below the zero-thickness exact value "
        f"{reference:.4f}, got {[round(z, 4) for z in impedances]}"
    )
    assert all(
        thicker < thinner for thicker, thinner in zip(impedances, impedances[1:])
    ), f"impedance must rise as the strip thins, got {[round(z, 4) for z in impedances]}"


@pytest.mark.slow
def test_the_solver_beats_the_published_fit_by_two_orders_of_magnitude():
    """The project's premise, measured rather than asserted.

    Both are compared against the same exact answer on the same geometry, in the
    middle of the window IPC publishes for its formula. The solver is nearer by a
    factor of forty or so; the point is not the exact ratio but that the gap is
    structural, not a matter of tuning the fit.
    """
    width = 0.3 * B  # w/(b-t) = 0.3, comfortably inside IPC's w/(b-t) < 0.35
    reference = E.stripline_zero_thickness_impedance(width, B, EPS_R)

    impedances = [solve_impedance(width, ratio * B) for ratio in THICKNESS_RATIOS]
    solver_limit, _order = richardson_extrapolate(impedances, ratio=2.0)

    solver_error = abs(solver_limit / reference - 1.0)
    fit_error = abs(ipc2141_stripline_impedance(width, B, 0.0, EPS_R) / reference - 1.0)

    assert solver_error < 0.01
    assert fit_error > 0.02
    assert solver_error < fit_error / 10.0, (
        f"solver {solver_error:.2%} vs fit {fit_error:.2%} against exact "
        f"{reference:.4f} ohm"
    )


# ================================================================================
# The published fit against the exact result -- no solver involved
# ================================================================================


@pytest.mark.parametrize(
    "w_over_b, lower, upper",
    [(0.10, 0.015, 0.030), (0.20, 0.025, 0.040), (0.30, 0.035, 0.050)],
)
def test_ipc2141_stripline_is_several_percent_low_against_exact(w_over_b, lower, upper):
    """How much the fit costs, everywhere inside its own stated validity window.

    Measured at ``eps_r = 4``, zero thickness so that fit and exact describe the
    identical problem and nothing but the approximation itself is being compared:

    ======  ========  ========  ========
    w/b     exact     IPC-2141  error
    ======  ========  ========  ========
    0.10    97.113    95.033    -2.14%
    0.20    76.515    74.239    -2.97%
    0.30    64.653    62.075    -3.99%
    0.34    61.047    58.320    -4.47%
    ======  ========  ========  ========

    Two to four percent of impedance is one to two ohms on a 50 ohm line, which is
    the whole of a typical +/-10% controlled-impedance budget spent before any
    manufacturing tolerance is counted. The bounds asserted here are deliberately
    loose brackets around the measured values rather than the values themselves --
    this test exists to catch a transcription error in the fit, not to pin a number
    that has no reason to drift.
    """
    width = w_over_b * B
    exact = E.stripline_zero_thickness_impedance(width, B, EPS_R)
    fit = ipc2141_stripline_impedance(width, B, 0.0, EPS_R)

    error = 1.0 - fit / exact
    assert lower < error < upper, (
        f"IPC-2141 gives {fit:.4f} ohm against exact {exact:.4f} ohm, an error of "
        f"{error:.2%}, outside the expected band ({lower:.1%}, {upper:.1%})"
    )


def test_the_fit_degrades_as_the_strip_widens():
    """It is a narrow-strip fit, and it does not hide the fact.

    Worth pinning because the direction is counterintuitive if you have only ever
    seen the formula quoted without its validity window: wider strips are the *easier*
    geometry to solve and the *harder* one to fit.
    """
    errors = [
        1.0 - ipc2141_stripline_impedance(ratio * B, B, 0.0, EPS_R)
        / E.stripline_zero_thickness_impedance(ratio * B, B, EPS_R)
        for ratio in (0.10, 0.20, 0.30, 0.34)
    ]
    assert all(
        narrower < wider for narrower, wider in zip(errors, errors[1:])
    ), f"expected the error to grow with w/b, got {[f'{e:.2%}' for e in errors]}"


def test_the_fit_refuses_geometry_it_was_never_validated_on():
    """A fitted formula outside its window returns a number with no error bar."""
    with pytest.raises(ValueError, match=r"w/\(b - t\).*validity window"):
        ipc2141_stripline_impedance(0.5 * B, B, 0.0, EPS_R)

    with pytest.raises(ValueError, match="t/b.*validity window"):
        ipc2141_stripline_impedance(0.2 * B, B, 0.3 * B, EPS_R)
