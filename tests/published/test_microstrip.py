"""Microstrip against the two closed forms the industry actually uses.

Unlike the stripline, microstrip has no exact solution -- the mode is not TEM and the
dielectric is not homogeneous, so every closed form for it is a fit. That changes what
this module can claim. It cannot say the solver is right to a tenth of a percent,
because there is nothing here accurate enough to say that against. What it can say is
that the solver lands inside the spread of the published fits, and that where it
differs from them it differs in the direction physics requires.

The two fits, and how much they disagree
----------------------------------------
At ``h = 200 um``, ``eps_r = 4.3``, zero thickness:

=====  ============  ==========  ==========
w/h    Hammerstad    IPC-2141    IPC / Ham
=====  ============  ==========  ==========
0.50   96.30         98.47       +2.25%
1.00   71.77         73.24       +2.04%
2.00   49.37         48.00       -2.76%
=====  ============  ==========  ==========

Five percent apart, at ``w/h = 2``, on the single most common structure on a printed
circuit board. Neither is wrong exactly -- they are fits to different data over
different ranges -- but it does dispose of the idea that there is one published number
to be checked against. The solver is compared against Hammerstad, the better of the
two, with a tolerance chosen from Hammerstad's own accuracy class rather than from
what the solver happens to produce.

Where the solver differs, and why that is the right direction
-------------------------------------------------------------
Both fits assume a strip of zero thickness. Real copper has thickness, and thickness
adds capacitance -- more conductor surface facing the same plane -- so a solved
impedance must come out *below* the fit, by more as the copper gets thicker. Measured
at ``w/h = 1``:

======  ========  ===============  ===============
t/h     Z0        vs Hammerstad    eps_eff vs Ham
======  ========  ===============  ===============
0.175   67.06     -6.57%           -3.95%
0.100   68.61     -4.41%           -2.39%
0.050   69.87     -2.65%           -1.06%
0.025   70.61     -1.62%           -0.22%
======  ========  ===============  ===============

That table is the argument for the whole project in miniature. One-ounce copper on
8 mil prepreg is ``t/h`` near 0.175, and a formula that ignores it is 6.6% out on
impedance before etch factor, solder mask, plating or anisotropy is considered -- none
of which any of these formulas can represent at all.
"""

from __future__ import annotations

import numpy as np
import pytest

from .formulas import hammerstad_microstrip, ipc2141_microstrip_impedance

gmsh = pytest.importorskip("gmsh", reason="the solver comparisons need a mesh")

from fieldsolver.mesh.mesh2d import SizeField, mesh_cross_section  # noqa: E402
from fieldsolver.solvers.electrostatic_fem import solve_capacitance_fem  # noqa: E402
from fieldsolver.units import C0 as LIGHT  # noqa: E402
from fieldsolver.units import EPS0, MU0  # noqa: E402

from .geometry import ideal_microstrip  # noqa: E402

H = 200e-6
EPS_R = 4.3

#: Thin enough that the comparison is against the fits' own idealisation rather than
#: against their missing thickness term, thick enough to mesh without heroics.
THIN = 0.025 * H


def solve(w: float, t: float, scale: float = 1.0) -> tuple[float, float]:
    """``(Z0, eps_eff)`` from the filled and vacuum solves on one shared mesh.

    Element sizes are stated rather than derived: the automatic field keys its finest
    element off the trace thickness, and these traces are deliberately thin, so it
    would ask for sub-micron elements across a 4 mm domain.
    """
    mesh = mesh_cross_section(
        ideal_microstrip(w, H, t, EPS_R),
        size_field=SizeField(
            far_size=scale * 60e-6, corner_size=scale * 5e-6, influence_radius=200e-6
        ),
    )
    capacitance = float(np.real(solve_capacitance_fem(mesh).maxwell[0, 0]))
    vacuum = float(np.real(solve_capacitance_fem(mesh, vacuum=True).maxwell[0, 0]))

    inductance = MU0 * EPS0 / vacuum
    return float(np.sqrt(inductance / capacitance)), float(
        LIGHT**2 * inductance * capacitance
    )


# ================================================================================
# The solver against Hammerstad
# ================================================================================


@pytest.mark.slow
@pytest.mark.parametrize("w_over_h", [0.5, 1.0, 2.0])
def test_impedance_agrees_with_hammerstad_within_its_accuracy_class(w_over_h):
    """Within 3.5% across the useful width range, and always on the low side.

    Measured -2.73%, -1.60% and -0.95% at w/h of 0.5, 1 and 2. The tolerance is set
    from Hammerstad's own claimed accuracy plus the solver's remaining thickness
    residual, not from the measurement -- a test tuned to what the code currently
    prints stops being able to fail.
    """
    z0, _eps_eff = solve(w_over_h * H, THIN)
    reference, _ = hammerstad_microstrip(w_over_h * H, H, EPS_R)

    deviation = z0 / reference - 1.0
    assert abs(deviation) < 0.035, (
        f"solver {z0:.4f} ohm vs Hammerstad {reference:.4f} ohm ({deviation:+.2%})"
    )
    assert deviation < 0.0, (
        f"a strip with thickness must come out below a zero-thickness fit, "
        f"got {z0:.4f} ohm against {reference:.4f} ohm"
    )


@pytest.mark.slow
@pytest.mark.parametrize("w_over_h", [0.5, 1.0, 2.0])
def test_effective_permittivity_agrees_with_hammerstad(w_over_h):
    """The sharper of the two comparisons.

    ``eps_eff`` is a ratio of two solves on the same mesh, so the discretisation error
    largely cancels -- which is why it tracks the fit three times more closely than
    the impedance does (measured -0.92%, -0.24%, +0.51%). It is also the quantity that
    sets propagation delay, and therefore the one a timing budget actually depends on.
    """
    _z0, eps_eff = solve(w_over_h * H, THIN)
    _, reference = hammerstad_microstrip(w_over_h * H, H, EPS_R)

    assert eps_eff == pytest.approx(reference, rel=0.015), (
        f"solver eps_eff {eps_eff:.4f} vs Hammerstad {reference:.4f}"
    )


@pytest.mark.slow
def test_thicker_copper_moves_further_below_the_zero_thickness_fits():
    """Thickness is what the fits leave out, and this measures what it is worth.

    Not a convergence check -- it is a statement that the solver models something the
    closed forms cannot, and models it in the direction that adding metal to a
    conductor requires.
    """
    thick, thin = 0.100 * H, 0.025 * H
    reference, _ = hammerstad_microstrip(H, H, EPS_R)

    z0_thick, eps_thick = solve(H, thick)
    z0_thin, eps_thin = solve(H, thin)

    assert z0_thick < z0_thin < reference, (
        f"impedance must rise as copper thins, towards but not past the "
        f"zero-thickness fit: {z0_thick:.4f} -> {z0_thin:.4f} -> {reference:.4f}"
    )
    assert eps_thick < eps_thin, (
        f"eps_eff must rise as copper thins: {eps_thick:.4f} -> {eps_thin:.4f}"
    )
    # One-ounce copper on thin prepreg is worth several percent, not a rounding error.
    assert 1.0 - z0_thick / reference > 0.02


# ================================================================================
# The published fits against each other -- no solver involved
# ================================================================================


@pytest.mark.parametrize("w_over_h", [0.5, 1.0, 2.0])
def test_the_two_published_fits_disagree_by_more_than_either_claims(w_over_h):
    """There is no single "published" microstrip impedance to be checked against.

    Both formulas are in daily use and both are quoted with accuracies around 1-2%.
    They differ from each other by more than that everywhere in the range, and change
    sign in the middle of it, so agreeing with one means disagreeing with the other.
    """
    hammerstad, _ = hammerstad_microstrip(w_over_h * H, H, EPS_R)
    ipc = ipc2141_microstrip_impedance(w_over_h * H, H, 0.0, EPS_R)

    assert abs(ipc / hammerstad - 1.0) > 0.02, (
        f"at w/h = {w_over_h} the two fits give {ipc:.4f} and {hammerstad:.4f} ohm"
    )


def test_the_disagreement_between_the_fits_changes_sign():
    """Pinned because it rules out the comfortable reading of the test above.

    Two fits differing by a consistent offset would suggest one has a correctable
    bias. These cross over between ``w/h`` of 1 and 2, which means the disagreement is
    in the shape of the fitted curve and no constant correction reconciles them.
    """
    narrow = ipc2141_microstrip_impedance(0.5 * H, H, 0.0, EPS_R) / hammerstad_microstrip(
        0.5 * H, H, EPS_R
    )[0]
    wide = ipc2141_microstrip_impedance(2.0 * H, H, 0.0, EPS_R) / hammerstad_microstrip(
        2.0 * H, H, EPS_R
    )[0]

    assert narrow > 1.0 > wide, (
        f"expected the fits to cross, got ratios {narrow:.4f} and {wide:.4f}"
    )


def test_hammerstad_branches_meet_within_half_a_percent_at_the_crossover():
    """The published form is piecewise and slightly discontinuous at ``w/h = 1``.

    Measured at -0.386%. It is a real property of the 1975 equations, not a
    transcription slip, and it is pinned here so that a later "fix" has to argue with
    a test rather than with a comment.
    """
    below, _ = hammerstad_microstrip(H * (1.0 - 1e-9), H, EPS_R)
    above, _ = hammerstad_microstrip(H * (1.0 + 1e-9), H, EPS_R)

    jump = above / below - 1.0
    assert -0.005 < jump < 0.0, f"branch discontinuity {jump:+.4%}"
