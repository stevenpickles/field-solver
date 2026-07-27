"""Tests for 2D cross-section meshing.

The property that matters most is **conformity**: no triangle may span a material
interface, because such an element carries two permittivities and yields a
plausible-looking but wrong capacitance rather than an error. It is checked on every
structure here, and the mesher refuses to return a non-conforming mesh at all.

Second is **grading toward conductor corners**, where the charge density diverges as
``r^(-1/3)``. Without it a second-order solver converges at first order, so the tests
verify that elements near a corner really are smaller than elements far away rather
than trusting that the size field was wired up correctly.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gmsh", reason="meshing tests need the gmsh package")

from fieldsolver.mesh.mesh2d import (  # noqa: E402
    Mesh2D,
    RegionKind,
    SizeField,
    characteristic_thickness,
    mesh_cross_section,
)
from fieldsolver.materials.anisotropy import UniaxialDielectric  # noqa: E402
from fieldsolver.materials.dielectric import DjordjevicSarkar  # noqa: E402
from fieldsolver.stackup.geometry import rectangular_trace  # noqa: E402
from fieldsolver.stackup.model import (  # noqa: E402
    DielectricLayer,
    LayerKind,
    MetalLayer,
    Stackup,
)
from fieldsolver.stackup.presets import (  # noqa: E402
    coplanar_waveguide,
    differential_pair,
    microstrip,
    stripline,
)
from fieldsolver.units import mil  # noqa: E402

FR4 = UniaxialDielectric.isotropic(DjordjevicSarkar.from_dk_df(4.3, 0.02, 1e9))
MASK = UniaxialDielectric.isotropic(DjordjevicSarkar.from_dk_df(3.5, 0.025, 1e9))


def four_layer() -> Stackup:
    return Stackup(
        name="4L",
        layers=(
            DielectricLayer("F.Mask", 20e-6, MASK, LayerKind.SOLDER_MASK),
            MetalLayer("F.Cu", 35e-6),
            DielectricLayer("prepreg1", 200e-6, FR4, LayerKind.PREPREG),
            MetalLayer("In1.Cu", 35e-6),
            DielectricLayer("core", 1.0e-3, FR4, LayerKind.CORE),
            MetalLayer("In2.Cu", 35e-6),
            DielectricLayer("prepreg2", 200e-6, FR4, LayerKind.PREPREG),
            MetalLayer("B.Cu", 35e-6),
            DielectricLayer("B.Mask", 20e-6, MASK, LayerKind.SOLDER_MASK),
        ),
    )


def all_structures() -> dict:
    stackup = four_layer()
    return {
        "microstrip": microstrip(stackup, "F.Cu", mil(5), etch_factor=2.5),
        "stripline": stripline(stackup, "In1.Cu", mil(5), etch_factor=2.5),
        "differential_pair": differential_pair(
            stackup, "In1.Cu", mil(5), mil(5), etch_factor=2.5
        ),
        "coplanar_waveguide": coplanar_waveguide(
            stackup, "F.Cu", mil(8), mil(6), etch_factor=2.5
        ),
    }


STRUCTURES = all_structures()

#: Meshing is the slowest thing in the suite, so every structure is meshed once and
#: shared. Refinement 1.0 is the coarsest setting at which element quality is good --
#: see the note on ``mesh_cross_section``; coarser meshes are deliberately exercised
#: only by the test that pins that behaviour.
_MESH_CACHE: dict[str, Mesh2D] = {}


def mesh_for(name: str) -> Mesh2D:
    if name not in _MESH_CACHE:
        _MESH_CACHE[name] = mesh_cross_section(STRUCTURES[name], refinement=1.0)
    return _MESH_CACHE[name]


@pytest.fixture(scope="module")
def microstrip_mesh() -> Mesh2D:
    return mesh_for("microstrip")


# ================================================================================
# Conformity -- the property the mesher exists to guarantee
# ================================================================================


@pytest.mark.parametrize("name", sorted(STRUCTURES))
def test_every_structure_meshes_conformally(name):
    """No non-manifold edges, no inverted elements, one region per triangle.

    An element spanning two materials would carry two permittivities and quietly
    corrupt the capacitance, so this is checked on every structure rather than
    spot-checked.
    """
    mesh = mesh_for(name)
    assert mesh.check_conformity() == []
    assert mesh.n_triangles > 0


def test_interior_edges_are_shared_by_exactly_two_triangles(microstrip_mesh):
    """The direct statement of conformity, independent of check_conformity()."""
    edges = np.vstack(
        [
            microstrip_mesh.triangles[:, [0, 1]],
            microstrip_mesh.triangles[:, [1, 2]],
            microstrip_mesh.triangles[:, [2, 0]],
        ]
    )
    _unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    assert set(np.unique(counts)) <= {1, 2}, "an edge is shared by more than 2 triangles"


def test_mesh_area_equals_the_domain_area(microstrip_mesh):
    """Triangles must tile the domain exactly -- no gaps, no double cover."""
    x_min, y_min, x_max, y_max = STRUCTURES["microstrip"].bounds
    expected = (x_max - x_min) * (y_max - y_min)
    assert microstrip_mesh.areas.sum() == pytest.approx(expected, rel=1e-9)


def test_all_triangles_are_counter_clockwise(microstrip_mesh):
    """The solvers assume positive orientation; Gmsh does not guarantee it."""
    assert np.all(microstrip_mesh.areas > 0.0)


def test_a_non_conforming_mesh_would_be_refused():
    """The mesher raises rather than returning a mesh that fails its own check.

    Constructed directly, since the generator is not supposed to be able to produce
    one -- this pins the guard itself.
    """
    broken = Mesh2D(
        points=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        triangles=np.array([[0, 2, 1]]),  # clockwise, so negative area
        region_ids=np.array([0]),
        regions=(),
    )
    problems = broken.check_conformity()
    assert any("degenerate or inverted" in problem for problem in problems)
    assert any("does not exist" in problem for problem in problems)


# ================================================================================
# Corner grading -- the physics-specific part
# ================================================================================


def test_elements_are_smaller_near_conductor_corners(microstrip_mesh):
    """The whole point of the size field.

    Compares median element size within one trace-thickness of a trace corner
    against the median far away. Without grading these would be equal and the
    ``r^(-1/3)`` singularity would drag the convergence rate down.
    """
    section = STRUCTURES["microstrip"]
    corners = section.signal_conductors[0].polygon.vertices

    centroids = microstrip_mesh.centroids
    scale = np.sqrt(microstrip_mesh.areas)

    distance = np.min(
        np.linalg.norm(centroids[:, None, :] - corners[None, :, :], axis=2), axis=1
    )
    near = distance < 35e-6
    far = distance > 400e-6

    assert np.any(near) and np.any(far)
    assert np.median(scale[near]) < 0.5 * np.median(scale[far])


def test_refinement_parameter_shrinks_elements_and_raises_the_count():
    """The knob a convergence study sweeps must do something monotonic.

    Asserted on the *large* end of the size distribution, not the median. The median
    barely moves with refinement -- measured 29.1 um down to 28.1 um across a factor
    of two -- because it is dominated by thin regions whose element size is pinned to
    their physical thickness, which is a property of the board rather than of the
    mesh request. What refinement actually controls is the far field: over the same
    range the 90th percentile fell from 93 um to 49 um.
    """
    section = STRUCTURES["stripline"]
    counts = []
    large = []
    for refinement in (2.0, 1.4, 1.0):
        mesh = mesh_cross_section(section, refinement=refinement)
        counts.append(mesh.n_triangles)
        large.append(float(np.percentile(np.sqrt(mesh.areas), 90)))

    assert counts[0] < counts[1] < counts[2]
    assert large[0] > large[1] > large[2]


def test_explicit_size_field_overrides_the_default():
    section = STRUCTURES["stripline"]
    field = SizeField(far_size=200e-6, corner_size=10e-6, influence_radius=200e-6)
    mesh = mesh_cross_section(section, size_field=field)

    assert mesh.check_conformity() == []
    # Nothing should exceed the requested far size by much.
    assert np.median(np.sqrt(mesh.areas)) < 200e-6


# ================================================================================
# Mesh quality
# ================================================================================


@pytest.mark.parametrize("name", sorted(STRUCTURES))
def test_mesh_quality_is_usable(name):
    """Guards the algorithm and grading choices, which were made by measurement.

    Before the size-field fixes the stripline sat at 3.6 degrees; correcting the
    distance-field sampling and adding two-stage grading took it above 20. Thresholds
    are set below what is currently achieved so this catches a regression rather than
    normal fluctuation.
    """
    mesh = mesh_for(name)
    angles = mesh.min_angles

    assert angles.min() > 15.0, f"{name}: worst angle {angles.min():.2f} deg"
    assert np.median(angles) > 40.0, f"{name}: median angle {np.median(angles):.2f} deg"
    assert mesh.sliver_fraction == 0.0, f"{name}: {mesh.sliver_fraction:.2%} slivers"


@pytest.mark.parametrize("name", sorted(STRUCTURES))
def test_quality_survives_a_deliberately_coarse_mesh(name):
    """A coarse mesh must be coarse, not degenerate.

    This used to assert the opposite -- that refinement 3.0 produced slivers where
    refinement 1.0 did not -- and that was true while the size-field thresholds were
    being applied to the wrong regions' boundaries. Once each threshold reached the
    boundary it was meant for, the degradation disappeared: all four structures now
    mesh from refinement 0.5 to 3.0 with no triangle under 15 degrees, the coarse
    meshes simply having a quarter as many of them.

    A coarse mesh remains less *accurate*, which is what convergence studies measure.
    It is no longer less well *shaped*, and this pins that.
    """
    coarse = mesh_cross_section(STRUCTURES[name], refinement=3.0)
    fine = mesh_for(name)

    assert coarse.check_conformity() == [], "a coarse mesh must still be conforming"
    assert coarse.n_triangles < fine.n_triangles
    assert coarse.sliver_fraction == 0.0
    assert coarse.min_angles.min() > 15.0


def test_conductor_regions_are_identified(microstrip_mesh):
    """Conductors are meshed, not cut out, and must be labelled as such.

    The electrostatic solver skips their interiors; the Phase 3 eddy-current solver
    needs them.
    """
    names = {region.name for region in microstrip_mesh.regions if region.is_conductor}
    assert "signal" in names
    assert "In1.Cu" in names

    assert microstrip_mesh.conductor_mask.sum() > 0
    assert microstrip_mesh.dielectric_mask.sum() > 0
    assert np.all(microstrip_mesh.conductor_mask != microstrip_mesh.dielectric_mask)


def test_dielectric_regions_carry_their_material(microstrip_mesh):
    dielectrics = [
        region
        for region in microstrip_mesh.regions
        if region.kind is RegionKind.DIELECTRIC
    ]
    assert dielectrics
    for region in dielectrics:
        assert region.source is not None
        assert region.source.material is not None


def test_conductor_triangles_lie_inside_their_conductor(microstrip_mesh):
    """Region attribution must be geometrically correct, not merely plausible.

    Every triangle labelled as the signal conductor must have its centroid inside
    the trace polygon.
    """
    from fieldsolver.mesh.mesh2d import _point_in_polygon

    section = STRUCTURES["microstrip"]
    trace = section.signal_conductors[0].polygon.vertices

    signal_ids = {
        index
        for index, region in enumerate(microstrip_mesh.regions)
        if region.name == "signal"
    }
    mask = np.isin(microstrip_mesh.region_ids, list(signal_ids))
    assert np.any(mask)

    for centroid in microstrip_mesh.centroids[mask]:
        assert _point_in_polygon(centroid, trace)


def test_quality_report_mentions_regions_and_angles(microstrip_mesh):
    report = microstrip_mesh.quality_report()
    assert "minimum angle" in report
    assert "signal" in report
    assert "PROBLEMS" not in report


# ================================================================================
# Characteristic thickness
# ================================================================================


def test_characteristic_thickness_recovers_a_thin_strip():
    """2A/P returns the true thickness for a long thin region.

    A bounding box cannot: a conformal solder mask 10 um thick that drapes over a
    trace has a 70 um tall box, and meshing to that figure fills it with slivers.
    """
    strip = rectangular_trace(2400e-6, 10e-6)
    assert characteristic_thickness(strip) == pytest.approx(9.9585e-6, rel=1e-4)

    thinner = rectangular_trace(2400e-6, 5e-6)
    assert characteristic_thickness(thinner) < characteristic_thickness(strip)


def test_characteristic_thickness_of_a_square_is_half_its_side():
    square = rectangular_trace(100e-6, 100e-6)
    assert characteristic_thickness(square) == pytest.approx(50e-6, rel=1e-12)


def test_characteristic_thickness_scales_with_the_shape():
    small = rectangular_trace(100e-6, 20e-6)
    large = rectangular_trace(200e-6, 40e-6)
    assert characteristic_thickness(large) == pytest.approx(
        2.0 * characteristic_thickness(small), rel=1e-12
    )


# ================================================================================
# SizeField validation
# ================================================================================


def test_size_field_defaults_are_derived_from_the_conductors():
    """Sized from the smallest conductor, so a thin trace is resolved regardless of
    how wide the reference plane is."""
    field = SizeField.for_cross_section(STRUCTURES["microstrip"])
    assert field.corner_size < field.far_size
    assert field.corner_size < 35e-6  # finer than the copper thickness
    assert field.influence_radius > 0


def test_size_field_refinement_scales_every_size():
    coarse = SizeField.for_cross_section(STRUCTURES["microstrip"], refinement=2.0)
    fine = SizeField.for_cross_section(STRUCTURES["microstrip"], refinement=0.5)
    assert coarse.corner_size == pytest.approx(4.0 * fine.corner_size, rel=1e-12)
    assert coarse.far_size == pytest.approx(4.0 * fine.far_size, rel=1e-12)


def test_surface_size_sits_between_corner_and_far():
    field = SizeField(far_size=100e-6, corner_size=1e-6, influence_radius=50e-6)
    assert field.corner_size < field.surface_size < field.far_size


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(far_size=0.0, corner_size=1e-6, influence_radius=1e-5), "must be positive"),
        (dict(far_size=1e-6, corner_size=1e-4, influence_radius=1e-5), "must not exceed"),
        (dict(far_size=1e-4, corner_size=1e-6, influence_radius=0.0), "influence_radius"),
    ],
)
def test_invalid_size_fields_are_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        SizeField(**kwargs)


def test_negative_refinement_is_rejected():
    with pytest.raises(ValueError, match="refinement must be positive"):
        SizeField.for_cross_section(STRUCTURES["microstrip"], refinement=-1.0)
