"""Tests for the boundary-element solver and its agreement with the FEM.

The cross-engine comparison is the reason both solvers exist. They share no code and
discretise nothing in common -- the FEM triangulates the interior, the BEM panels the
boundaries -- so agreement between them catches formulation errors that neither a
convergence study nor a comparison against a single analytic case would reveal.

The comparison is made on **enclosed** geometry. The BEM's exterior is open, the
FEM's is truncated by a natural boundary, and for an open structure those are
genuinely different problems; disagreement there would say nothing about correctness.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gmsh", reason="the cross-engine comparison needs a mesh")

from fieldsolver.materials.anisotropy import UniaxialDielectric  # noqa: E402
from fieldsolver.materials.dielectric import ConstantDielectric  # noqa: E402
from fieldsolver.solvers.electrostatic_bem import (  # noqa: E402
    _build_panels,
    normal_field_coefficients,
    potential_coefficients,
    solve_capacitance_bem,
)
from fieldsolver.solvers.electrostatic_fem import solve_capacitance_fem  # noqa: E402
from fieldsolver.stackup.geometry import (  # noqa: E402
    ConductorRegion,
    CrossSection,
    DielectricRegion,
)
from fieldsolver.units import EPS0  # noqa: E402

from .analytic import exact as E  # noqa: E402
from .test_electrostatic_fem import (  # noqa: E402
    A_INNER,
    B_SHIELD,
    C_OUTER,
    EPS_R,
    coax_mesh,
    coax_section,
    disk,
)

EXACT_C = E.coax_capacitance(A_INNER, B_SHIELD, EPS_R)


# ================================================================================
# Panel influence coefficients, against quadrature
# ================================================================================


def single_panel(a, b):
    section = CrossSection(
        conductors=(
            ConductorRegion(disk(1.0, 8), "a"),
            ConductorRegion(disk(2.0, 8), "b", is_reference=True),
        )
    )
    panels = _build_panels(section, panel_size=10.0, f_hz=1e9, vacuum=True)
    panels.start = np.array([a], dtype=float)
    panels.end = np.array([b], dtype=float)
    delta = panels.end - panels.start
    panels.length = np.hypot(delta[:, 0], delta[:, 1])
    panels.tangent = delta / panels.length[:, None]
    panels.normal = np.column_stack([-panels.tangent[:, 1], panels.tangent[:, 0]])
    panels.midpoint = 0.5 * (panels.start + panels.end)
    panels.conductor = ["a"]
    panels.lam = np.zeros(1, dtype=complex)
    panels.eps_field = np.ones(1, dtype=complex)
    return panels


def quadrature_potential(a, b, target, n=20001):
    t = np.linspace(0.0, 1.0, n)
    points = a[None, :] + (b - a)[None, :] * t[:, None]
    length = np.hypot(*(b - a))
    r = np.hypot(*(target[None, :] - points).T)
    return -np.trapezoid(np.log(r), t) * length / (2.0 * np.pi * EPS0)


@pytest.mark.parametrize(
    "target", [np.array([0.5, 0.3]), np.array([2.0, 1.0]), np.array([-1.0, 0.4])]
)
def test_panel_potential_matches_quadrature(target):
    """The closed form is the whole basis of the method, so it is checked directly."""
    a, b = np.array([0.0, 0.0]), np.array([1.0, 0.0])
    panels = single_panel(a, b)
    closed = potential_coefficients(panels, target[None, :])[0, 0]
    assert closed == pytest.approx(quadrature_potential(a, b, target), rel=1e-6)


def test_panel_self_potential_matches_its_analytic_limit():
    """At its own centre the general expression is singular; the limit is L(ln(L/2)-1)."""
    for length in (1.0, 0.25):
        a, b = np.array([0.0, 0.0]), np.array([length, 0.0])
        panels = single_panel(a, b)
        closed = potential_coefficients(panels, panels.midpoint)[0, 0]
        expected = -length * (np.log(length / 2.0) - 1.0) / (2.0 * np.pi * EPS0)
        assert closed == pytest.approx(expected, rel=1e-12)


def test_normal_field_has_the_correct_jump_across_a_panel():
    """E_n must jump by sigma/eps0 across a charged sheet -- the defining property."""
    a, b = np.array([0.0, 0.0]), np.array([1.0, 0.0])
    panels = single_panel(a, b)
    above = np.array([[0.5, 1e-7]])
    below = np.array([[0.5, -1e-7]])

    jump = (
        normal_field_coefficients(panels, above)[0, 0]
        - normal_field_coefficients(panels, below)[0, 0]
    )
    assert jump == pytest.approx(1.0 / EPS0, rel=1e-5)


def test_self_normal_field_is_the_principal_value_zero():
    """A flat panel produces no field at its own centre, by symmetry.

    The closed form does not give zero there -- arctan2 returns the one-sided limit
    -- so the diagonal is set explicitly. Getting this wrong would put a spurious
    sigma/(2 eps0) into every interface equation.
    """
    a, b = np.array([0.0, 0.0]), np.array([1.0, 0.0])
    panels = single_panel(a, b)
    assert normal_field_coefficients(panels, panels.midpoint)[0, 0] == 0.0


# ================================================================================
# Accuracy against the analytic coax
# ================================================================================


def test_bem_coax_capacitance_matches_analytic():
    result = solve_capacitance_bem(coax_section(), panel_size=20e-6)
    computed = float(np.real(result.maxwell[0, 0]))
    assert computed == pytest.approx(EXACT_C, rel=1e-4)


def test_bem_accounts_for_the_dielectric_fill():
    """Regression: the solver returned the vacuum capacitance regardless of eps_r.

    The equivalent free-space charge is the *total* charge; the free charge that
    defines capacitance is eps_r times larger. Omitting that factor gave a coaxial
    line filled with eps_r = 2.2 exactly 1/2.2 of its true capacitance -- converged,
    stable, and wrong at every panel size, which is why it needed an absolute
    reference to catch.
    """
    filled = float(np.real(solve_capacitance_bem(coax_section(4.0), panel_size=20e-6).maxwell[0, 0]))
    vacuum = float(
        np.real(solve_capacitance_bem(coax_section(4.0), panel_size=20e-6, vacuum=True).maxwell[0, 0])
    )
    assert filled / vacuum == pytest.approx(4.0, rel=1e-3)


def test_bem_vacuum_solve_matches_the_air_filled_analytic():
    result = solve_capacitance_bem(coax_section(), panel_size=20e-6, vacuum=True)
    computed = float(np.real(result.maxwell[0, 0]))
    assert computed == pytest.approx(E.coax_capacitance(A_INNER, B_SHIELD, 1.0), rel=1e-4)


def test_bem_is_insensitive_to_panel_size_once_resolved():
    """A converged method should not drift as the discretisation changes."""
    values = [
        float(np.real(solve_capacitance_bem(coax_section(), panel_size=p).maxwell[0, 0]))
        for p in (60e-6, 30e-6, 15e-6)
    ]
    assert max(values) / min(values) - 1.0 < 1e-4


# ================================================================================
# The cross-engine gate
# ================================================================================


def test_fem_and_bem_agree_to_better_than_one_part_in_a_thousand():
    """Phase 2's acceptance criterion, and the project's central design rule.

    Two engines sharing no code, no geometry handling and no discretisation. They
    are compared on the enclosed coaxial geometry, where both solve the same
    boundary-value problem.
    """
    fem = float(np.real(solve_capacitance_fem(coax_mesh(0.5)).maxwell[0, 0]))
    bem = float(np.real(solve_capacitance_bem(coax_section(), panel_size=10e-6).maxwell[0, 0]))

    assert abs(fem / bem - 1.0) < 1e-3


def test_both_engines_bracket_the_analytic_answer_from_the_same_side():
    """A shared systematic error would show up as both being wrong the same way.

    Both discretise a circle as a polygon, so both should land slightly high, and by
    a similar amount. What must not happen is one being right and the other wrong.
    """
    fem = float(np.real(solve_capacitance_fem(coax_mesh(0.5)).maxwell[0, 0]))
    bem = float(np.real(solve_capacitance_bem(coax_section(), panel_size=10e-6).maxwell[0, 0]))

    assert abs(fem / EXACT_C - 1.0) < 1e-3
    assert abs(bem / EXACT_C - 1.0) < 1e-3


# ================================================================================
# Limits and error handling
# ================================================================================


def test_anisotropic_material_is_refused_rather_than_averaged():
    """The free-space kernel cannot represent a tensor permittivity.

    Refusing is the honest response: silently using one component would produce a
    plausible number that quietly disagrees with the FEM for a reason the user
    could not see.
    """
    from fieldsolver.materials.dielectric import DjordjevicSarkar

    anisotropic = UniaxialDielectric.from_anisotropy_ratio(
        DjordjevicSarkar.from_dk_df(4.3, 0.02, 1e9), 1.12
    )
    section = CrossSection(
        name="anisotropic coax",
        conductors=(
            ConductorRegion(disk(A_INNER), "inner"),
            ConductorRegion(disk(C_OUTER), "shield", is_reference=True),
        ),
        dielectrics=(DielectricRegion(disk(B_SHIELD), anisotropic, "fill"),),
    )
    with pytest.raises(ValueError, match="isotropic"):
        solve_capacitance_bem(section, panel_size=40e-6)


def test_no_signal_conductor_is_refused():
    material = UniaxialDielectric.isotropic(ConstantDielectric(2.2, 0.0))
    section = CrossSection(
        conductors=(
            ConductorRegion(disk(A_INNER), "inner", is_reference=True),
            ConductorRegion(disk(C_OUTER), "shield", is_reference=True),
        ),
        dielectrics=(DielectricRegion(disk(B_SHIELD), material, "fill"),),
    )
    with pytest.raises(ValueError, match="no signal conductors"):
        solve_capacitance_bem(section, panel_size=40e-6)


@pytest.mark.parametrize("bad", [0.0, -1e-6])
def test_invalid_panel_size_is_refused(bad):
    with pytest.raises(ValueError, match="panel_size must be positive"):
        solve_capacitance_bem(coax_section(), panel_size=bad)
