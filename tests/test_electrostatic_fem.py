"""Tests for the electrostatic finite-element solver.

Validated against the coaxial line, which has an exact closed-form capacitance and
is therefore the only case where "correct" can be stated without qualification. The
tests check three separate things:

1. **Accuracy** -- the computed capacitance approaches the analytic value.
2. **Convergence order** -- it does so at the rate the element order predicts. An
   answer that is close but converging at the wrong rate means something is wrong
   that a finer mesh will not fix.
3. **Structure** -- symmetry, sign conventions, and the vacuum/filled ratio, which
   catch assembly errors that a single-number comparison can miss.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gmsh", reason="FEM tests need a mesh")

from fieldsolver.materials.anisotropy import UniaxialDielectric  # noqa: E402
from fieldsolver.materials.dielectric import (  # noqa: E402
    ConstantDielectric,
    DjordjevicSarkar,
)
from fieldsolver.mesh.mesh2d import SizeField, mesh_cross_section  # noqa: E402
from fieldsolver.solvers.electrostatic_fem import solve_capacitance_fem  # noqa: E402
from fieldsolver.stackup.geometry import (  # noqa: E402
    ConductorRegion,
    CrossSection,
    DielectricRegion,
    Polygon,
    rectangular_trace,
)
from fieldsolver.validation import run_convergence_study  # noqa: E402

from .analytic import exact as E  # noqa: E402

# Coaxial geometry, chosen so the gap is wide enough to mesh comfortably.
A_INNER, B_SHIELD, C_OUTER = 0.5e-3, 1.6e-3, 2.0e-3
EPS_R = 2.2


def disk(radius: float, n_facets: int = 256) -> Polygon:
    """A regular polygon approximating a circle.

    256 facets keeps the geometric error near 1e-6 relative, an order of magnitude
    below the discretisation error being measured, so the analytic circular formula
    stays a valid reference.
    """
    angle = np.linspace(0.0, 2.0 * np.pi, n_facets, endpoint=False)
    return Polygon(np.column_stack([radius * np.cos(angle), radius * np.sin(angle)]))


def coax_section(eps_r: float = EPS_R) -> CrossSection:
    material = UniaxialDielectric.isotropic(ConstantDielectric(eps_r, 0.0))
    return CrossSection(
        name="coax",
        conductors=(
            ConductorRegion(disk(A_INNER), "inner"),
            ConductorRegion(disk(C_OUTER), "shield", is_reference=True),
        ),
        dielectrics=(DielectricRegion(disk(B_SHIELD), material, "fill"),),
    )


def coax_mesh(refinement: float, eps_r: float = EPS_R):
    field = SizeField(
        far_size=refinement * 120e-6,
        corner_size=refinement * 25e-6,
        influence_radius=400e-6,
    )
    # The margin keeps the round shield off the rectangular domain boundary. Without
    # it the two are tangent, which produces zero-angle wedges and a 0.33 degree
    # minimum angle.
    return mesh_cross_section(
        coax_section(eps_r), size_field=field, background_margin=0.08
    )


EXACT_C = E.coax_capacitance(A_INNER, B_SHIELD, EPS_R)


@pytest.fixture(scope="module")
def coax_result():
    return solve_capacitance_fem(coax_mesh(0.5))


# ================================================================================
# Accuracy against the analytic coax
# ================================================================================


def test_coax_capacitance_matches_the_analytic_value(coax_result):
    """The headline accuracy check, against an exactly known answer."""
    computed = float(np.real(coax_result.maxwell[0, 0]))
    assert computed == pytest.approx(EXACT_C, rel=1e-3)


@pytest.mark.slow
def test_coax_capacitance_reaches_the_target_accuracy():
    """Phase 2's acceptance criterion: within 0.05% of analytic.

    Separated and marked slow because it needs a mesh large enough to get there --
    measured 4.4e-5 relative error at refinement 0.22.
    """
    result = solve_capacitance_fem(coax_mesh(0.3))
    computed = float(np.real(result.maxwell[0, 0]))
    assert abs(computed / EXACT_C - 1.0) < 5e-4


def test_coax_converges_at_second_order():
    """Capacitance from P1 elements must converge as O(h^2).

    The energy functional converges at twice the rate of the field itself, so linear
    elements give a second-order capacitance. Getting the right answer at the wrong
    rate would mean an error that refinement cannot remove -- a boundary condition or
    an assembly mistake rather than a resolution limit.
    """

    def solve(refinement: float) -> tuple[float, int]:
        mesh = coax_mesh(refinement)
        result = solve_capacitance_fem(mesh)
        return float(np.real(result.maxwell[0, 0])), mesh.n_triangles

    study = run_convergence_study(
        solve, [1.0, 0.7, 0.5], reference=EXACT_C, label="coax C [F/m]"
    )
    assert study.is_converging, study.table()
    assert study.observed_order > 1.6, study.table()


def test_filled_and_vacuum_capacitance_differ_by_exactly_eps_r():
    """C/C0 must equal eps_r for a homogeneously filled line.

    A strong structural check: it holds regardless of mesh quality, so any departure
    means the permittivity is not being applied consistently between the two solves.
    """
    mesh = coax_mesh(0.7)
    filled = solve_capacitance_fem(mesh)
    vacuum = solve_capacitance_fem(mesh, vacuum=True)

    ratio = float(np.real(filled.maxwell[0, 0] / vacuum.maxwell[0, 0]))
    assert ratio == pytest.approx(EPS_R, rel=1e-9)


def test_vacuum_capacitance_matches_the_analytic_air_filled_value():
    result = solve_capacitance_fem(coax_mesh(0.5), vacuum=True)
    computed = float(np.real(result.maxwell[0, 0]))
    assert computed == pytest.approx(E.coax_capacitance(A_INNER, B_SHIELD, 1.0), rel=1e-3)


def test_capacitance_scales_with_permittivity():
    for eps_r in (1.0, 4.3):
        result = solve_capacitance_fem(coax_mesh(0.8, eps_r=eps_r), eps_r)
        computed = float(np.real(result.maxwell[0, 0]))
        assert computed == pytest.approx(
            E.coax_capacitance(A_INNER, B_SHIELD, eps_r), rel=5e-3
        )


# ================================================================================
# Parallel plate -- an exact answer with no curvature to approximate
# ================================================================================


def parallel_plate_section(width: float, gap: float, eps_r: float) -> CrossSection:
    """Two plates spanning the full domain width, so there is no fringing at all.

    The natural (Neumann) condition on the side walls mirrors the structure, which
    makes ``C = eps*W/h`` exact rather than approximate. Any fringing that leaked in
    would show up immediately as a positive bias.
    """
    material = UniaxialDielectric.isotropic(ConstantDielectric(eps_r, 0.0))
    plate = 20e-6
    return CrossSection(
        name="parallel plate",
        conductors=(
            ConductorRegion(rectangular_trace(width, plate, 0.0, 0.0), "lower", is_reference=True),
            ConductorRegion(rectangular_trace(width, plate, 0.0, plate + gap), "upper"),
        ),
        dielectrics=(
            DielectricRegion(
                rectangular_trace(width, gap, 0.0, plate), material, "fill"
            ),
        ),
    )


def test_parallel_plate_capacitance_is_exact():
    """No curvature, no fringing: the discretisation should be essentially perfect."""
    width, gap, eps_r = 2.0e-3, 200e-6, 4.3
    section = parallel_plate_section(width, gap, eps_r)
    field = SizeField(far_size=60e-6, corner_size=15e-6, influence_radius=200e-6)
    mesh = mesh_cross_section(section, size_field=field)

    result = solve_capacitance_fem(mesh)
    computed = float(np.real(result.maxwell[0, 0]))
    expected = E.parallel_plate_capacitance(width, gap, eps_r)

    assert computed == pytest.approx(expected, rel=2e-3)


# ================================================================================
# Matrix structure and conventions
# ================================================================================


def test_maxwell_matrix_is_symmetric():
    """Symmetry is exact in the continuum; its violation measures the discretisation."""
    from fieldsolver.stackup import differential_pair, import_kicad_stackup
    from fieldsolver.units import mil

    pytest.importorskip("olefile")
    import pathlib

    board = pathlib.Path(
        r"C:/Users/Steven/work/jetson-orin-baseboard/jetson-orin-baseboard.kicad_pcb"
    )
    if not board.exists():
        pytest.skip("reference board not present")

    stackup = import_kicad_stackup(board)
    section = differential_pair(stackup, "In2.Cu", mil(5), mil(5), etch_factor=2.5)
    result = solve_capacitance_fem(mesh_cross_section(section, refinement=1.0))

    matrix = np.real(result.maxwell)
    asymmetry = np.abs(matrix - matrix.T).max() / np.abs(matrix).max()
    assert asymmetry < 1e-6, f"asymmetry {asymmetry:.2e} is too large"


def test_differential_pair_has_the_right_matrix_signs():
    """Diagonals positive, off-diagonals negative -- the Maxwell convention."""
    from fieldsolver.stackup import differential_pair, import_kicad_stackup
    from fieldsolver.units import mil
    import pathlib

    board = pathlib.Path(
        r"C:/Users/Steven/work/jetson-orin-baseboard/jetson-orin-baseboard.kicad_pcb"
    )
    if not board.exists():
        pytest.skip("reference board not present")

    stackup = import_kicad_stackup(board)
    section = differential_pair(stackup, "In2.Cu", mil(5), mil(5), etch_factor=2.5)
    result = solve_capacitance_fem(mesh_cross_section(section, refinement=1.0))

    matrix = np.real(result.maxwell)
    assert result.n_conductors == 2
    assert np.all(np.diag(matrix) > 0.0)
    assert matrix[0, 1] < 0.0 and matrix[1, 0] < 0.0
    # Symmetric geometry, so the two traces must be equivalent.
    assert matrix[0, 0] == pytest.approx(matrix[1, 1], rel=1e-3)


def test_mutual_capacitance_conversion(coax_result):
    """The lumped form must reproduce the Maxwell form's row sums."""
    lumped = coax_result.mutual_capacitance
    assert lumped.shape == coax_result.maxwell.shape
    assert np.allclose(np.diag(lumped), coax_result.self_capacitance)


def test_energy_and_residual_capacitance_agree_by_construction(coax_result):
    """They are the same number algebraically; a mismatch means the solve failed.

    Documented as such rather than presented as independent validation -- the
    residual vanishes on free nodes, so ``phi^T K phi`` collapses to the conductor
    residual sum.
    """
    residual = np.real(np.diag(coax_result.maxwell))
    energy = np.real(coax_result.energy_capacitance())
    np.testing.assert_allclose(residual, energy, rtol=1e-10)


def test_complex_permittivity_gives_complex_capacitance():
    """Lossy dielectric must produce a complex C, whose imaginary part becomes G."""
    material = UniaxialDielectric.isotropic(
        DjordjevicSarkar.from_dk_df(4.3, 0.02, 1e9)
    )
    section = CrossSection(
        name="lossy coax",
        conductors=(
            ConductorRegion(disk(A_INNER), "inner"),
            ConductorRegion(disk(C_OUTER), "shield", is_reference=True),
        ),
        dielectrics=(DielectricRegion(disk(B_SHIELD), material, "fill"),),
    )
    field = SizeField(far_size=100e-6, corner_size=25e-6, influence_radius=400e-6)
    mesh = mesh_cross_section(section, size_field=field, background_margin=0.08)

    result = solve_capacitance_fem(mesh, f_hz=1e9)
    assert np.iscomplexobj(result.maxwell)
    # Passive lossy material: eps = eps' - j eps'', so C carries a negative imaginary part.
    assert result.maxwell[0, 0].imag < 0.0
    loss_tangent = -result.maxwell[0, 0].imag / result.maxwell[0, 0].real
    assert loss_tangent == pytest.approx(0.02, rel=0.05)


def test_summary_renders_the_matrix(coax_result):
    text = coax_result.summary()
    assert "pF/m" in text
    assert "inner" in text


# ================================================================================
# Floating regions and error handling
# ================================================================================


def test_region_unreachable_from_any_conductor_is_excluded():
    """The air outside a coaxial shield has no boundary condition at all.

    Its potential is undefined -- only its charge is -- and including it makes the
    stiffness matrix exactly singular. It carries no field and must be dropped rather
    than artificially grounded, which would invent a conductor that is not there.
    This is the case that made the first coaxial solve fail.
    """
    mesh = coax_mesh(1.0)
    # The domain extends past the shield, so such a region certainly exists.
    x_min, y_min, x_max, y_max = mesh.points.min(axis=0), None, None, None
    assert mesh.points[:, 0].min() < -C_OUTER

    result = solve_capacitance_fem(mesh)  # must not raise
    assert np.isfinite(np.real(result.maxwell)).all()


def test_a_cross_section_with_no_signal_conductor_is_refused():
    material = UniaxialDielectric.isotropic(ConstantDielectric(2.2, 0.0))
    section = CrossSection(
        name="all reference",
        conductors=(
            ConductorRegion(disk(A_INNER), "inner", is_reference=True),
            ConductorRegion(disk(C_OUTER), "shield", is_reference=True),
        ),
        dielectrics=(DielectricRegion(disk(B_SHIELD), material, "fill"),),
    )
    field = SizeField(far_size=200e-6, corner_size=50e-6, influence_radius=400e-6)
    mesh = mesh_cross_section(section, size_field=field, background_margin=0.08)

    with pytest.raises(ValueError, match="no signal conductors"):
        solve_capacitance_fem(mesh)
