"""Tests for per-unit-length RLGC extraction.

The sharpest check here is not a comparison against a reference value but an
**identity**: for a line filled with a single homogeneous dielectric, the extracted
effective permittivity must equal that dielectric's Dk *exactly*. It follows from
``L = mu0 eps0 C0^-1``, because the errors in ``C`` and ``C0`` cancel in the product
``LC``. It therefore holds at any mesh density, which makes it a test of the
formulation rather than of the resolution -- and it is what caught a modelling error
that a plausible-looking impedance would have hidden.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

pytest.importorskip("gmsh", reason="RLGC extraction needs a mesh")

from fieldsolver.tl.rlgc import extract_rlgc  # noqa: E402
from fieldsolver.units import mil  # noqa: E402

from .analytic import exact as E  # noqa: E402
from .test_electrostatic_fem import A_INNER, B_SHIELD, EPS_R, coax_section  # noqa: E402

BOARD = pathlib.Path(
    r"C:/Users/Steven/work/jetson-orin-baseboard/jetson-orin-baseboard.kicad_pcb"
)
requires_board = pytest.mark.skipif(not BOARD.exists(), reason="reference board absent")

EXACT_C = E.coax_capacitance(A_INNER, B_SHIELD, EPS_R)
EXACT_L = E.coax_inductance(A_INNER, B_SHIELD)
EXACT_Z0 = E.coax_impedance(A_INNER, B_SHIELD, EPS_R)


@pytest.fixture(scope="module")
def coax_bem():
    return extract_rlgc(coax_section(), f_hz=1e9, engine="bem", panel_size=15e-6)


# ================================================================================
# Against the analytic coax
# ================================================================================


def test_coax_capacitance_inductance_and_impedance(coax_bem):
    """All three per-unit-length quantities against exact closed forms."""
    assert coax_bem.capacitance[0, 0] == pytest.approx(EXACT_C, rel=1e-4)
    assert coax_bem.inductance[0, 0] == pytest.approx(EXACT_L, rel=1e-4)
    assert coax_bem.single_ended_impedance[0] == pytest.approx(EXACT_Z0, rel=1e-4)


def test_inductance_comes_from_the_vacuum_solve(coax_bem):
    """L = mu0 eps0 C0^-1, so L must match the analytic value without a magnetic solve.

    The inductance is never solved for directly. Getting it right confirms both that
    the vacuum solve is correct and that the quasi-TEM identity has been applied the
    right way round -- inverting the wrong matrix would still produce a number with
    the right units.
    """
    assert coax_bem.inductance[0, 0] == pytest.approx(EXACT_L, rel=1e-4)


def test_propagation_delay_matches_the_medium(coax_bem):
    """sqrt(LC) must equal 1/v = sqrt(eps_r)/c0 for a homogeneous fill."""
    from fieldsolver.units import C0 as SPEED_OF_LIGHT

    expected = np.sqrt(EPS_R) / SPEED_OF_LIGHT
    assert coax_bem.propagation_delay[0] == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("engine,kwargs", [("bem", dict(panel_size=15e-6)), ("fem", dict(refinement=0.6))])
def test_both_engines_extract_the_same_impedance(engine, kwargs):
    result = extract_rlgc(coax_section(), engine=engine, background_margin=0.08, **kwargs)
    assert result.single_ended_impedance[0] == pytest.approx(EXACT_Z0, rel=5e-3)


# ================================================================================
# The homogeneous-fill identity
# ================================================================================


@pytest.mark.parametrize("eps_r", [1.0, 2.2, 4.3, 10.2])
def test_effective_permittivity_equals_the_fill_exactly(eps_r):
    """eps_eff = c0^2 * LC must return the fill's Dk to machine precision.

    Exact regardless of mesh quality, because the discretisation error in C is
    cancelled by the same error in C0. A departure means the two solves are not
    seeing the same geometry, or that L was formed incorrectly.
    """
    result = extract_rlgc(coax_section(eps_r), engine="bem", panel_size=30e-6)
    assert result.effective_permittivity[0] == pytest.approx(eps_r, rel=1e-9)


@requires_board
def test_stripline_effective_permittivity_equals_its_dielectric():
    """A stripline is fully enclosed, so eps_eff must equal the laminate Dk exactly.

    Regression for a real modelling error: the space beside a trace on its own layer
    was being left as air rather than filled with the resin that flows there during
    lamination. On this board that was 6.3% of the cross-section, positioned exactly
    where the field is strongest, and it pulled eps_eff down from 4.26 to 3.78 -- an
    11% impedance error, in the optimistic direction, with nothing obviously wrong
    about the resulting number.
    """
    from fieldsolver.stackup import import_kicad_stackup, stripline

    stackup = import_kicad_stackup(BOARD)
    section = stripline(stackup, "In2.Cu", mil(5), etch_factor=2.5)

    result = extract_rlgc(section, f_hz=1e10, engine="fem", refinement=1.0)
    material = section.dielectrics[0].material.through_thickness.dk(1e10)

    assert result.effective_permittivity[0] == pytest.approx(material, rel=2e-3)


@requires_board
def test_no_air_remains_inside_an_enclosed_stripline():
    """The direct statement of the same fix, independent of the impedance."""
    from fieldsolver.mesh import mesh_cross_section
    from fieldsolver.stackup import import_kicad_stackup, stripline

    stackup = import_kicad_stackup(BOARD)
    mesh = mesh_cross_section(
        stripline(stackup, "In2.Cu", mil(5), etch_factor=2.5), refinement=2.0
    )

    air = sum(
        mesh.areas[mesh.region_ids == index].sum()
        for index, region in enumerate(mesh.regions)
        if region.kind.value == "background"
    )
    assert air / mesh.areas.sum() < 1e-6


# ================================================================================
# Multi-conductor
# ================================================================================


@requires_board
def test_differential_pair_modal_impedances():
    """Odd mode must see more capacitance, and therefore lower impedance, than even.

    In the Maxwell convention the off-diagonal is negative, so the odd mode's
    ``C11 - C12`` exceeds the even mode's ``C11 + C12`` -- the traces charge one
    another when driven oppositely.
    """
    from fieldsolver.stackup import differential_pair, import_kicad_stackup

    stackup = import_kicad_stackup(BOARD)
    section = differential_pair(stackup, "In2.Cu", mil(5), mil(5), etch_factor=2.5)
    result = extract_rlgc(section, f_hz=1e10, engine="fem", refinement=1.0)

    modal = result.modal_impedances()
    assert modal["odd"] < modal["even"]
    assert modal["differential"] == pytest.approx(2.0 * modal["odd"], rel=1e-12)
    assert modal["common"] == pytest.approx(modal["even"] / 2.0, rel=1e-12)
    # A 5/5 mil pair on this stackup lands near 100 ohm differential.
    assert 70.0 < modal["differential"] < 130.0


@requires_board
def test_symmetric_pair_gives_matched_conductors():
    from fieldsolver.stackup import differential_pair, import_kicad_stackup

    stackup = import_kicad_stackup(BOARD)
    section = differential_pair(stackup, "In2.Cu", mil(5), mil(5), etch_factor=2.5)
    result = extract_rlgc(section, f_hz=1e10, engine="fem", refinement=1.0)

    z0 = result.single_ended_impedance
    assert z0[0] == pytest.approx(z0[1], rel=2e-3)


def test_modal_impedances_refused_for_a_single_conductor(coax_bem):
    with pytest.raises(ValueError, match="two-conductor"):
        coax_bem.modal_impedances()


# ================================================================================
# Loss
# ================================================================================


@requires_board
def test_lossy_dielectric_produces_conductance():
    """G must come out positive, and its effective loss tangent match the material."""
    from fieldsolver.stackup import import_kicad_stackup, stripline

    stackup = import_kicad_stackup(BOARD)
    section = stripline(stackup, "In2.Cu", mil(5), etch_factor=2.5)
    result = extract_rlgc(section, f_hz=1e10, engine="fem", refinement=1.5)

    assert result.conductance[0, 0] > 0.0
    material_df = section.dielectrics[0].material.through_thickness.df(1e10)
    assert result.loss_tangent[0] == pytest.approx(material_df, rel=0.05)


def test_lossless_material_gives_zero_conductance(coax_bem):
    assert np.allclose(coax_bem.conductance, 0.0)


def test_resistance_is_absent_and_says_so(coax_bem):
    """R needs the eddy-current solve; it must be None rather than a guess."""
    assert coax_bem.resistance is None
    assert "eddy-current" in coax_bem.summary()


# ================================================================================
# Reporting and validation
# ================================================================================


def test_summary_reports_the_headline_numbers(coax_bem):
    text = coax_bem.summary()
    assert "Z0 [ohm]" in text
    assert "eps_eff" in text


def test_unknown_engine_is_refused():
    with pytest.raises(ValueError, match="engine must be"):
        extract_rlgc(coax_section(), engine="magic")
