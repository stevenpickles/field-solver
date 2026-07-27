"""Where the open-region boundary goes, and how much it costs to put it there.

The finite-element domain has to end somewhere, and it ends in the natural condition
``dphi/dn = 0``. That is a magnetic wall: field lines meet it at right angles, so it
mirrors the structure rather than absorbing it. For an enclosed geometry -- a coax, a
stripline between its planes -- that is exact, because the field has already died out
before the wall. For a microstrip it is an approximation, and these tests are what
turns "the domain is big enough" from an assertion into a measurement.

Two knobs are checked separately, because they fail differently:

``air_height``
    Distance to the lid. A lid too close suppresses the upward fringing field and
    takes capacitance away. This is the dangerous one: with no air declared at all the
    answer is 10% low, which is large enough to matter and quiet enough to pass every
    other test in the suite.

``domain_width``
    Distance to the side walls, which also truncates the reference plane. Mirroring
    here emulates an adjacent trace, so the error has the opposite sign -- but the
    field decays much faster laterally than upward, and the default is already well
    past where it stops moving.

The tests are written as *sensitivity* checks rather than against fixed numbers: the
question is not "is C equal to 76.4 pF/m" but "does C still care where the wall is".
That keeps them meaningful when the geometry or the mesher changes. The absolute
values live in ``tests/regression`` instead.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gmsh", reason="truncation studies need a mesh")

from fieldsolver.mesh.mesh2d import mesh_cross_section  # noqa: E402
from fieldsolver.solvers.electrostatic_fem import solve_capacitance_fem  # noqa: E402
from fieldsolver.stackup.geometry import CrossSection  # noqa: E402
from fieldsolver.stackup.presets import (  # noqa: E402
    DEFAULT_AIR_FACTOR,
    DEFAULT_DOMAIN_FACTOR,
    coplanar_waveguide,
    microstrip,
    stripline,
)
from fieldsolver.units import mil  # noqa: E402

from ..test_mesh2d import four_layer  # noqa: E402

#: Prepreg between F.Cu and the plane below it in the four-layer test stackup. Both
#: truncation defaults are multiples of this, so it is the yardstick throughout.
SUBSTRATE = 200e-6

WIDTH = mil(5)

#: Element-size noise measured across these sweeps: refining or enlarging the domain
#: changes the mesh everywhere, so successive points wobble at roughly this level even
#: where the physics has fully converged. Assertions are set above it, since a
#: tolerance below the noise floor tests the random number generator in Gmsh.
MESH_NOISE = 2e-3


def solve_pair(section: CrossSection) -> tuple[float, float]:
    """``(C, C0)`` [F/m]: the filled solve and the vacuum solve, on one shared mesh.

    Both are returned because they do not converge together, and the vacuum one is the
    binding constraint. ``extract_rlgc`` meshes once and solves twice in exactly this
    way, so a single mesh has to satisfy the stricter of the two.
    """
    mesh = mesh_cross_section(section, refinement=1.0)
    filled = float(np.real(solve_capacitance_fem(mesh).maxwell[0, 0]))
    vacuum = float(np.real(solve_capacitance_fem(mesh, vacuum=True).maxwell[0, 0]))
    return filled, vacuum


def capacitance(section: CrossSection) -> float:
    """Self-capacitance of the first signal conductor [F/m]."""
    return solve_pair(section)[0]


def without_air(section: CrossSection) -> CrossSection:
    """The same cross-section with its declared air region removed."""
    return CrossSection(
        conductors=section.conductors,
        dielectrics=tuple(
            region for region in section.dielectrics if region.name != "air"
        ),
        background=section.background,
        name=f"{section.name} (no air)",
    )


# ================================================================================
# The air above an open structure
# ================================================================================


@pytest.mark.slow
def test_the_default_air_height_is_where_both_solves_have_stopped_moving():
    """Doubling the default must move neither the filled nor the vacuum capacitance.

    This is the acceptance test for :data:`DEFAULT_AIR_FACTOR`. Both are checked
    because they do not converge together -- see the sensitivity test below -- and
    checking only the filled one would pass a domain that is still truncating ``L``.
    """
    stackup = four_layer()
    default = solve_pair(microstrip(stackup, "F.Cu", WIDTH, etch_factor=2.5))
    doubled = solve_pair(
        microstrip(
            stackup,
            "F.Cu",
            WIDTH,
            etch_factor=2.5,
            air_height=2.0 * DEFAULT_AIR_FACTOR * SUBSTRATE,
        )
    )

    for label, near, far in zip(("filled C", "vacuum C0"), default, doubled):
        assert abs(far / near - 1.0) < MESH_NOISE, (
            f"{label} moved by {(far / near - 1.0) * 100:.3f}% when the air above the "
            f"trace was doubled, so DEFAULT_AIR_FACTOR = {DEFAULT_AIR_FACTOR} is not "
            f"far enough out: {near * 1e12:.4f} -> {far * 1e12:.4f} pF/m"
        )


@pytest.mark.slow
def test_the_vacuum_solve_needs_more_air_than_the_filled_one():
    """The trap in extracting L, and the reason the default is set from ``C0``.

    ``L = mu0 eps0 C0^-1`` comes from a second solve with every permittivity set to 1.
    Taking the substrate away removes the thing that was holding the field down, so a
    larger share of it reaches upward and the lid matters more. Measured on the 5 mil
    microstrip, going from four substrate heights of air to eight:

    ========  ==========  ==========
    quantity  4h          8h
    ========  ==========  ==========
    C         76.243      76.384  (+0.19%)
    C0        23.796      23.958  (+0.69%)
    ========  ==========  ==========

    Three to four times the sensitivity. An air height tuned by watching ``C`` settle
    therefore leaves ``C0`` still truncated, which biases ``L`` high, and ``Z0`` and
    ``eps_eff`` high with it -- a plausible-looking error in the direction that makes
    a board look better than it is.
    """
    stackup = four_layer()
    near_c, near_c0 = solve_pair(
        microstrip(stackup, "F.Cu", WIDTH, etch_factor=2.5, air_height=4.0 * SUBSTRATE)
    )
    far_c, far_c0 = solve_pair(
        microstrip(stackup, "F.Cu", WIDTH, etch_factor=2.5, air_height=8.0 * SUBSTRATE)
    )

    filled_shift = far_c / near_c - 1.0
    vacuum_shift = far_c0 / near_c0 - 1.0

    assert vacuum_shift > 0.0 and filled_shift > 0.0, (
        f"raising the lid must add capacitance to both solves, got "
        f"{filled_shift:+.3%} and {vacuum_shift:+.3%}"
    )
    assert vacuum_shift > 2.0 * filled_shift, (
        f"the vacuum solve is expected to be markedly the more sensitive of the two, "
        f"but moved {vacuum_shift:+.3%} against the filled solve's {filled_shift:+.3%}"
    )


@pytest.mark.slow
def test_a_lid_on_the_solder_mask_costs_ten_percent_of_the_capacitance():
    """Why the air region exists at all, stated as a number.

    Without it the domain ends at the top of the mask, a few tens of microns above the
    copper, and the magnetic wall there erases most of the upward fringing field. The
    result is not a rounding error -- it is a 10% capacitance shortfall, which is a 5%
    impedance error in the *optimistic* direction, on the single most common structure
    on any board.

    Pinned as a regression because the failure is silent: the solve converges, the
    mesh is clean, every symmetry and identity test still passes, and the number is
    simply wrong.
    """
    section = microstrip(four_layer(), "F.Cu", WIDTH, etch_factor=2.5)
    with_air = capacitance(section)
    lidded = capacitance(without_air(section))

    shortfall = 1.0 - lidded / with_air
    assert 0.05 < shortfall < 0.20, (
        f"expected the lidded domain to lose roughly a tenth of the capacitance, "
        f"measured {shortfall * 100:.2f}% ({lidded * 1e12:.4f} vs "
        f"{with_air * 1e12:.4f} pF/m)"
    )


@pytest.mark.slow
def test_capacitance_rises_monotonically_as_the_lid_is_raised():
    """The sign of the error, checked directly.

    A magnetic wall suppresses fringing, so every truncation of the air *removes*
    capacitance. Seeing the sequence rise monotonically towards its limit is what
    distinguishes a converging truncation from a mesh that merely got luckier.
    """
    stackup = four_layer()
    values = [
        capacitance(
            microstrip(
                stackup, "F.Cu", WIDTH, etch_factor=2.5, air_height=k * SUBSTRATE
            )
        )
        for k in (1.0, 2.0, 4.0, 8.0)
    ]

    assert all(
        later > earlier for earlier, later in zip(values, values[1:])
    ), f"expected a monotonic rise, got {[v * 1e12 for v in values]} pF/m"

    # ... and the steps must shrink, or it is not converging to anything.
    steps = np.diff(values)
    assert all(
        later < earlier for earlier, later in zip(steps, steps[1:])
    ), f"steps are not shrinking: {steps * 1e12} pF/m"


@pytest.mark.slow
def test_a_grounded_cpw_needs_the_air_too_but_converges_sooner():
    """Coplanar ground captures much of the field a microstrip throws upward.

    Still not all of it, which is why the same default applies to both.
    """
    stackup = four_layer()
    near = capacitance(
        coplanar_waveguide(
            stackup, "F.Cu", mil(8), mil(6), etch_factor=2.5, air_height=2.0 * SUBSTRATE
        )
    )
    default = capacitance(
        coplanar_waveguide(stackup, "F.Cu", mil(8), mil(6), etch_factor=2.5)
    )
    far = capacitance(
        coplanar_waveguide(
            stackup,
            "F.Cu",
            mil(8),
            mil(6),
            etch_factor=2.5,
            air_height=2.0 * DEFAULT_AIR_FACTOR * SUBSTRATE,
        )
    )

    assert abs(far / default - 1.0) < MESH_NOISE, "the default is not far enough out"
    assert default > near, "raising the lid must not lower the capacitance"


def test_an_open_structure_refuses_a_zero_air_height():
    """The failure mode is silent, so the API does not permit asking for it."""
    with pytest.raises(ValueError, match="air_height must be positive"):
        microstrip(four_layer(), "F.Cu", WIDTH, air_height=0.0)


# ================================================================================
# The side walls
# ================================================================================


@pytest.mark.slow
def test_the_default_domain_width_is_where_the_answer_has_stopped_moving():
    """Acceptance test for :data:`DEFAULT_DOMAIN_FACTOR`.

    The lateral field decays far faster than the vertical one -- a stripline's decays
    exponentially, and even a microstrip's is negligible by ten substrate heights --
    so this converges long before the air height does.
    """
    stackup = four_layer()
    default = capacitance(microstrip(stackup, "F.Cu", WIDTH, etch_factor=2.5))
    doubled = capacitance(
        microstrip(
            stackup,
            "F.Cu",
            WIDTH,
            etch_factor=2.5,
            domain_width=2.0 * DEFAULT_DOMAIN_FACTOR * SUBSTRATE,
        )
    )

    assert abs(doubled / default - 1.0) < MESH_NOISE, (
        f"C moved by {(doubled / default - 1.0) * 100:.3f}% when the domain was "
        f"widened, so DEFAULT_DOMAIN_FACTOR = {DEFAULT_DOMAIN_FACTOR} is too narrow: "
        f"{default * 1e12:.4f} -> {doubled * 1e12:.4f} pF/m"
    )


@pytest.mark.slow
def test_an_enclosed_stripline_barely_notices_the_side_walls():
    """The contrast that makes the microstrip result meaningful.

    Between two planes the field decays exponentially with lateral distance, so
    halving the domain width should change nothing measurable. If this ever starts
    behaving like the microstrip case, the enclosure is not enclosing.
    """
    stackup = four_layer()
    default = capacitance(stripline(stackup, "In1.Cu", WIDTH, etch_factor=2.5))
    narrow = capacitance(
        stripline(
            stackup,
            "In1.Cu",
            WIDTH,
            etch_factor=2.5,
            domain_width=0.5 * DEFAULT_DOMAIN_FACTOR * 1.0e-3,
        )
    )

    assert abs(narrow / default - 1.0) < MESH_NOISE
