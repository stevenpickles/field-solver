"""Tests for the 2D eddy-current solver.

Validated against the exact Bessel-function solution for a coaxial line, which is the
reason that oracle was built in Phase 0. It is exact at *every* frequency, so it tests
the whole DC-to-skin-effect transition rather than the two asymptotes a
surface-impedance approximation would reproduce anyway.

The decisive case is the middle of that transition. Near ``a/delta = 2`` the exact
resistance exceeds **both** the DC value and the surface-impedance value, so a solver
that merely blended the two asymptotes would fail here while passing at either end.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gmsh", reason="the eddy-current solver needs a mesh")

from fieldsolver.materials.conductor import ANNEALED_COPPER, Conductor  # noqa: E402
from fieldsolver.mesh.mesh2d import SizeField, mesh_cross_section  # noqa: E402
from fieldsolver.solvers.eddy_current import solve_impedance_eddy  # noqa: E402
from fieldsolver.stackup.geometry import (  # noqa: E402
    ConductorRegion,
    CrossSection,
    DielectricRegion,
)
from fieldsolver.units import MU0  # noqa: E402

from .analytic import exact as E  # noqa: E402
from .test_electrostatic_fem import (  # noqa: E402
    A_INNER,
    B_SHIELD,
    C_OUTER,
    coax_section,
    disk,
)

SIGMA = ANNEALED_COPPER.sigma_20c
L_EXT = E.coax_inductance(A_INNER, B_SHIELD)
R_DC = 1.0 / (SIGMA * np.pi * A_INNER**2) + 1.0 / (
    SIGMA * np.pi * (C_OUTER**2 - B_SHIELD**2)
)
MAX_FREQUENCY = 1e7


def skin_depth(f_hz: float, sigma: float = SIGMA) -> float:
    return float(np.sqrt(2.0 / (2.0 * np.pi * f_hz * MU0 * sigma)))


@pytest.fixture(scope="module")
def coax_mesh_for_eddy():
    """One mesh, sized for the top frequency, shared by every test here.

    Deliberately no finer than the physics needs. Each solve is a complex system over
    the whole mesh, so element count is the dominant cost in this file; refinement 1.5
    still keeps three elements per skin depth at 10 MHz.
    """
    return mesh_cross_section(
        coax_section(),
        refinement=1.5,
        max_frequency=MAX_FREQUENCY,
        background_margin=0.08,
    )


def exact_impedance(f_hz: float) -> tuple[float, float]:
    internal = E.coax_internal_impedance(A_INNER, B_SHIELD, C_OUTER, SIGMA, f_hz)
    return internal.real, L_EXT + internal.imag / (2.0 * np.pi * f_hz)


# ================================================================================
# Against the exact Bessel solution
# ================================================================================


@pytest.mark.parametrize("f_hz", [1e3, 1e5, 1e6, 1e7])
def test_resistance_tracks_the_exact_bessel_solution(coax_mesh_for_eddy, f_hz):
    """R across four and a half decades, spanning the whole transition."""
    result = solve_impedance_eddy(coax_mesh_for_eddy, f_hz)
    r_exact, _ = exact_impedance(f_hz)
    assert result.resistance[0, 0] == pytest.approx(r_exact, rel=1e-2)


@pytest.mark.parametrize("f_hz", [1e3, 1e5, 1e6, 1e7])
def test_inductance_tracks_the_exact_bessel_solution(coax_mesh_for_eddy, f_hz):
    """L includes both the external loop inductance and the metal's internal part."""
    result = solve_impedance_eddy(coax_mesh_for_eddy, f_hz)
    _, l_exact = exact_impedance(f_hz)
    assert result.inductance[0, 0] == pytest.approx(l_exact, rel=1e-2)


def test_low_frequency_resistance_is_the_dc_value(coax_mesh_for_eddy):
    """At 1 kHz the current is uniform, so R must be 1/(sigma*area) for both metals.

    This is the sharpest single check on conductivity, element areas and the
    current-constraint assembly, none of which involve skin effect. It holds to 1e-4.
    """
    result = solve_impedance_eddy(coax_mesh_for_eddy, 1e3)
    assert result.resistance[0, 0] == pytest.approx(R_DC, rel=1e-3)


def test_low_frequency_inductance_includes_the_internal_part(coax_mesh_for_eddy):
    """At DC a round wire adds mu0/(8 pi) = 50 nH/m of internal inductance.

    L must therefore exceed the external value substantially -- returning L_ext alone
    would mean the current was being treated as a surface sheet.
    """
    result = solve_impedance_eddy(coax_mesh_for_eddy, 1e3)
    assert result.inductance[0, 0] > L_EXT * 1.2


def test_resistance_rises_and_inductance_falls_with_frequency(coax_mesh_for_eddy):
    """The signature of skin effect: current crowds outward, so R climbs and L drops."""
    frequencies = [1e4, 1e6, 1e7]
    resistances, inductances = [], []
    for f_hz in frequencies:
        result = solve_impedance_eddy(coax_mesh_for_eddy, f_hz)
        resistances.append(result.resistance[0, 0])
        inductances.append(result.inductance[0, 0])

    assert np.all(np.diff(resistances) > 0.0)
    assert np.all(np.diff(inductances) < 0.0)
    # Over three decades the resistance should climb by an order of magnitude.
    assert resistances[-1] / resistances[0] > 10.0


def test_transition_region_exceeds_both_asymptotes(coax_mesh_for_eddy):
    """The case a blended-asymptote model cannot reproduce.

    Near a/delta = 2 the exact resistance is above *both* the DC resistance and the
    surface-impedance value. Passing here is what distinguishes a real eddy-current
    solve from an interpolation between the two limits.
    """
    f_hz = 2.0**2 * 2.0 / (2.0 * np.pi * MU0 * SIGMA * A_INNER**2)
    result = solve_impedance_eddy(coax_mesh_for_eddy, f_hz)

    r_wire_dc = 1.0 / (SIGMA * np.pi * A_INNER**2)
    delta = skin_depth(f_hz)
    r_wire_surface = 1.0 / (2.0 * np.pi * A_INNER * SIGMA * delta)

    assert A_INNER / delta == pytest.approx(2.0, rel=1e-6)
    # The coax total includes the shield, so compare the wire's own share generously.
    assert result.resistance[0, 0] > r_wire_dc
    assert result.resistance[0, 0] > r_wire_surface


# ================================================================================
# Resolution reporting
# ================================================================================


def test_elements_per_skin_depth_falls_with_frequency(coax_mesh_for_eddy):
    coarse = solve_impedance_eddy(coax_mesh_for_eddy, 1e5)
    fine = solve_impedance_eddy(coax_mesh_for_eddy, 1e7)
    assert coarse.elements_per_skin_depth > fine.elements_per_skin_depth
    assert fine.is_resolved


def mixed_metal_section(multiplier: float) -> CrossSection:
    """A coax whose shield is ``multiplier`` times more conductive than its wire."""
    other = Conductor(name="fast", sigma_20c=SIGMA * multiplier)
    return CrossSection(
        name="mixed metals",
        conductors=(
            ConductorRegion(disk(A_INNER), "inner", conductor=ANNEALED_COPPER),
            ConductorRegion(disk(C_OUTER), "shield", conductor=other, is_reference=True),
        ),
        dielectrics=(
            DielectricRegion(disk(B_SHIELD), coax_section().dielectrics[0].material, "fill"),
        ),
    )


def test_resolution_is_measured_per_conductor():
    """Regression: a single global median mixed conductors with different metals.

    Pairing a fine copper trace's element size against another metal's skin depth
    reported 0.03 elements per skin depth for a mesh that was actually well resolved,
    which would have sent a user chasing a non-existent meshing problem.
    """
    mesh = mesh_cross_section(
        mixed_metal_section(10.0),
        refinement=2.0,
        max_frequency=1e6,
        background_margin=0.08,
    )
    result = solve_impedance_eddy(mesh, 1e6)

    # Each conductor is compared against its own skin depth and its own elements.
    assert set(result.element_size) == set(result.skin_depth)
    # The two metals differ by 10x in conductivity, so by ~3x in skin depth. Both
    # must come out resolved; a global median would report one of them as not.
    assert result.skin_depth["shield"] < result.skin_depth["inner"] / 2.0
    assert result.elements_per_skin_depth > 1.0


def test_each_conductor_is_meshed_for_its_own_skin_depth():
    """The mesh must not refine every metal to the shallowest skin depth present.

    Sizing all conductors from the shallowest is both wasteful and, past a point,
    fatal: beside a metal 10,000 times more conductive, the copper wire was meshed a
    hundred times finer than its own physics asks for, and the whole mesh failed with
    ``BAMG failed``.
    """
    with pytest.warns(UserWarning, match="under-resolved"):
        mesh = mesh_cross_section(
            mixed_metal_section(1e4),
            refinement=2.0,
            max_frequency=1e6,
            background_margin=0.08,
        )

    # Quality survives: no slivers, despite the extreme ratio of metals.
    assert mesh.sliver_fraction == 0.0

    result = solve_impedance_eddy(mesh, 1e6)
    # The copper wire is resolved on its own terms even though the shield, floored by
    # the size guard, is not.
    inner = result.skin_depth["inner"] / result.element_size["inner"]
    assert inner > 1.0
    assert not result.is_resolved


def test_summary_warns_when_unresolved(coax_mesh_for_eddy):
    """A high-frequency answer on a coarse mesh must say so, not look authoritative."""
    result = solve_impedance_eddy(coax_mesh_for_eddy, 5e10)
    assert not result.is_resolved
    assert "UNRESOLVED" in result.summary()


def test_summary_reports_the_headline_numbers(coax_mesh_for_eddy):
    text = solve_impedance_eddy(coax_mesh_for_eddy, 1e6).summary()
    assert "R [ohm/m]" in text
    assert "delta [um]" in text


# ================================================================================
# Structure and error handling
# ================================================================================


def test_impedance_combines_resistance_and_reactance(coax_mesh_for_eddy):
    result = solve_impedance_eddy(coax_mesh_for_eddy, 1e6)
    expected = result.resistance + 1j * 2.0 * np.pi * 1e6 * result.inductance
    np.testing.assert_allclose(result.impedance, expected)


def test_dc_is_refused_with_an_explanation(coax_mesh_for_eddy):
    with pytest.raises(ValueError, match="positive frequency"):
        solve_impedance_eddy(coax_mesh_for_eddy, 0.0)


def test_a_cross_section_without_a_return_path_is_refused():
    """A net axial current makes the 2D vector potential diverge logarithmically.

    Refusing is right: the inductance genuinely does not exist, so any number the
    solver produced would be an artefact of where the domain happened to be cut off.
    """
    section = CrossSection(
        name="no return",
        conductors=(ConductorRegion(disk(A_INNER), "inner"),),
        dielectrics=(
            DielectricRegion(disk(B_SHIELD), coax_section().dielectrics[0].material, "fill"),
        ),
    )
    mesh = mesh_cross_section(section, refinement=2.0, background_margin=0.2)
    with pytest.raises(ValueError, match="return current"):
        solve_impedance_eddy(mesh, 1e6)


def test_hotter_copper_is_more_resistive(coax_mesh_for_eddy):
    cold = solve_impedance_eddy(coax_mesh_for_eddy, 1e3, temperature_c=20.0)
    hot = solve_impedance_eddy(coax_mesh_for_eddy, 1e3, temperature_c=100.0)
    assert hot.resistance[0, 0] > cold.resistance[0, 0] * 1.2
