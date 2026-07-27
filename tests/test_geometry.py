"""Tests for cross-section geometry and the standard structure presets.

Two things get the most attention here:

- **Etch factor direction and magnitude.** An inverted convention would narrow the
  wrong face and shift impedance by several percent while looking entirely
  plausible, so the trapezoid is checked against independently computed areas and
  centroids rather than against itself.
- **Polygon orientation normalisation.** Downstream code -- outward normals, panel
  orientation in the boundary-element solver, area signs -- relies on
  counter-clockwise ordering, so it is verified for inputs given in either order.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from fieldsolver.materials.dielectric import DjordjevicSarkar
from fieldsolver.materials.anisotropy import UniaxialDielectric
from fieldsolver.materials.roughness import Huray
from fieldsolver.stackup.geometry import (
    ConductorRegion,
    CrossSection,
    DielectricRegion,
    Polygon,
    etch_factor_to_undercut,
    plate_trace,
    rectangular_trace,
    sidewall_angle_to_etch_factor,
    trace_from_etch_factor,
    trapezoidal_trace,
)
from fieldsolver.stackup.model import DielectricLayer, LayerKind, MetalLayer, Stackup
from fieldsolver.stackup.presets import (
    coplanar_waveguide,
    differential_pair,
    microstrip,
    stripline,
)
from fieldsolver.units import mil

FR4 = UniaxialDielectric.isotropic(DjordjevicSarkar.from_dk_df(4.3, 0.02, 1e9))
MASK = UniaxialDielectric.isotropic(DjordjevicSarkar.from_dk_df(3.5, 0.025, 1e9))


def four_layer_stackup() -> Stackup:
    """A conventional 4-layer 1.6 mm board, top-first."""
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


# ================================================================================
# Polygon primitive
# ================================================================================


def test_polygon_area_matches_the_trapezoid_formula():
    """Area of a trapezoid is (a + b)/2 * h -- computed independently of the shoelace."""
    polygon = trapezoidal_trace(100e-6, 60e-6, 35e-6)
    expected = (100e-6 + 60e-6) / 2.0 * 35e-6
    assert polygon.area == pytest.approx(expected, rel=1e-12)


def test_polygon_centroid_matches_the_analytic_trapezoid_centroid():
    """y_c = h/3 * (2a + b)/(a + b) with a the top width and b the bottom.

    The vertex mean would give h/2 here and be wrong, which is why the area centroid
    is computed properly.
    """
    bottom, top, thickness = 100e-6, 60e-6, 35e-6
    polygon = trapezoidal_trace(bottom, top, thickness)
    expected = thickness / 3.0 * (2 * top + bottom) / (top + bottom)

    assert polygon.centroid[1] == pytest.approx(expected, rel=1e-12)
    assert polygon.centroid[0] == pytest.approx(0.0, abs=1e-18)
    assert polygon.centroid[1] != pytest.approx(thickness / 2.0, rel=1e-3)


def test_orientation_is_normalised_to_counter_clockwise():
    """Downstream normals and panel orientations depend on this invariant."""
    clockwise = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
    counter = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])

    from fieldsolver.stackup.geometry import _signed_area

    assert _signed_area(Polygon(clockwise).vertices) > 0.0
    assert _signed_area(Polygon(counter).vertices) > 0.0
    assert Polygon(clockwise).area == pytest.approx(Polygon(counter).area)


def test_duplicate_closing_vertex_is_dropped():
    closed = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
    polygon = Polygon(closed)
    assert len(polygon) == 4
    assert polygon.area == pytest.approx(1.0)


def test_polygon_transforms():
    polygon = rectangular_trace(100e-6, 35e-6, x_centre=0.0, y_bottom=0.0)

    moved = polygon.translated(dx=50e-6, dy=10e-6)
    assert moved.centroid[0] == pytest.approx(50e-6, rel=1e-12)
    assert moved.area == pytest.approx(polygon.area, rel=1e-15)

    mirrored = trapezoidal_trace(100e-6, 60e-6, 35e-6, x_centre=200e-6).mirrored_x()
    assert mirrored.centroid[0] == pytest.approx(-200e-6, rel=1e-12)

    flipped = polygon.flipped_y()
    assert flipped.bounds[1] == pytest.approx(-35e-6, rel=1e-12)


def test_perimeter_of_a_rectangle():
    polygon = rectangular_trace(100e-6, 35e-6)
    assert polygon.perimeter == pytest.approx(2 * (100e-6 + 35e-6), rel=1e-12)


@pytest.mark.parametrize(
    "vertices,match",
    [
        (np.array([[0.0, 0.0], [1.0, 1.0]]), "at least 3 vertices"),
        (np.array([0.0, 1.0, 2.0]), r"shape \(N, 2\)"),
    ],
)
def test_degenerate_polygons_rejected(vertices, match):
    with pytest.raises(ValueError, match=match):
        Polygon(vertices)


# ================================================================================
# Etch factor
# ================================================================================


def test_undercut_follows_the_ipc_definition():
    """EF = thickness / undercut per side, so undercut = thickness / EF."""
    assert etch_factor_to_undercut(35e-6, 2.5) == pytest.approx(14e-6, rel=1e-12)
    assert etch_factor_to_undercut(35e-6, 1.0) == pytest.approx(35e-6, rel=1e-12)


def test_larger_etch_factor_means_straighter_sidewalls():
    """The direction of the convention -- inverting it would be a silent error."""
    thickness = 35e-6
    undercuts = [etch_factor_to_undercut(thickness, ef) for ef in (2.0, 3.0, 4.0)]
    assert undercuts[0] > undercuts[1] > undercuts[2]


def test_sidewall_angle_and_etch_factor_are_mutually_consistent():
    """undercut must equal thickness * tan(angle) for the converted etch factor."""
    thickness = 35e-6
    for angle in (5.0, 10.0, 21.8, 45.0):
        etch_factor = sidewall_angle_to_etch_factor(angle)
        undercut = etch_factor_to_undercut(thickness, etch_factor)
        assert undercut == pytest.approx(thickness * math.tan(math.radians(angle)), rel=1e-9)


def test_vertical_sidewall_gives_infinite_etch_factor():
    assert sidewall_angle_to_etch_factor(0.0) == math.inf
    assert sidewall_angle_to_etch_factor(45.0) == pytest.approx(1.0, rel=1e-12)


def test_forty_five_degree_walls_give_etch_factor_one():
    assert sidewall_angle_to_etch_factor(45.0) == pytest.approx(1.0, rel=1e-12)


# ================================================================================
# Trace shapes
# ================================================================================


def test_etched_trace_is_narrower_at_the_top():
    """The physical direction: the top of the sidewall is exposed to etchant longest.

    Getting this backwards would be invisible in a summary but wrong in the solve.
    """
    trace = trace_from_etch_factor(mil(5), 35e-6, etch_factor=2.5)
    _, y_min, _, y_max = trace.bounds

    bottom_width = np.ptp(trace.vertices[np.isclose(trace.vertices[:, 1], y_min)][:, 0])
    top_width = np.ptp(trace.vertices[np.isclose(trace.vertices[:, 1], y_max)][:, 0])

    assert bottom_width > top_width
    assert bottom_width == pytest.approx(mil(5), rel=1e-12)
    assert top_width == pytest.approx(mil(5) - 2 * 14e-6, rel=1e-9)


def test_etch_factor_removes_a_significant_fraction_of_the_conductor():
    """At EF = 2.5 a 5 mil / 1 oz trace loses ~11% of its area.

    Quantified because it is the whole justification for modelling the trapezoid:
    an effect this size is not a second-order correction.
    """
    rectangular = rectangular_trace(mil(5), 35e-6).area
    trapezoid = trace_from_etch_factor(mil(5), 35e-6, etch_factor=2.5).area
    assert trapezoid / rectangular == pytest.approx(0.89, abs=0.01)


def test_infinite_etch_factor_reproduces_the_rectangle():
    trace = trace_from_etch_factor(mil(5), 35e-6, etch_factor=math.inf)
    assert trace.area == pytest.approx(rectangular_trace(mil(5), 35e-6).area, rel=1e-15)


@pytest.mark.parametrize("reference", ["bottom", "top", "middle"])
def test_width_reference_shifts_which_face_carries_the_nominal_width(reference):
    trace = trace_from_etch_factor(mil(5), 35e-6, 2.5, width_reference=reference)
    _, y_min, _, y_max = trace.bounds
    bottom = np.ptp(trace.vertices[np.isclose(trace.vertices[:, 1], y_min)][:, 0])
    top = np.ptp(trace.vertices[np.isclose(trace.vertices[:, 1], y_max)][:, 0])

    if reference == "bottom":
        assert bottom == pytest.approx(mil(5), rel=1e-12)
    elif reference == "top":
        assert top == pytest.approx(mil(5), rel=1e-12)
    else:
        assert (bottom + top) / 2.0 == pytest.approx(mil(5), rel=1e-9)


def test_impossible_etch_is_rejected_with_an_explanatory_message():
    """A thick conductor with a poor etch factor can genuinely vanish.

    Returning a zero-width trace would be far worse than failing.
    """
    with pytest.raises(ValueError, match="consumes the whole"):
        trace_from_etch_factor(50e-6, 70e-6, etch_factor=0.5)


def test_plating_grows_top_and_sides_but_not_the_bottom():
    """Plated copper cannot reach the face already bonded to the dielectric."""
    base = trace_from_etch_factor(mil(5), 35e-6, 2.5)
    plated = plate_trace(base, 25e-6)

    assert plated.bounds[1] == pytest.approx(base.bounds[1], abs=1e-15)  # bottom fixed
    assert plated.height == pytest.approx(base.height + 25e-6, rel=1e-12)
    assert plated.width == pytest.approx(base.width + 50e-6, rel=1e-12)


def test_plating_roughly_doubles_a_one_ounce_outer_conductor():
    """Which is why "1 oz outer" boards finish nearer 2 oz."""
    base = trace_from_etch_factor(mil(5), 35e-6, 2.5)
    assert plate_trace(base, 25e-6).area / base.area > 2.0


def test_zero_plating_is_the_identity():
    base = trace_from_etch_factor(mil(5), 35e-6, 2.5)
    assert plate_trace(base, 0.0) is base


# ================================================================================
# CrossSection
# ================================================================================


def test_signal_and_reference_conductors_are_partitioned():
    """Matrix order is set by signal conductors alone, not the total count."""
    section = CrossSection(
        conductors=(
            ConductorRegion(rectangular_trace(1e-4, 3.5e-5), "signal"),
            ConductorRegion(rectangular_trace(1e-3, 3.5e-5, y_bottom=-2e-4), "gnd", is_reference=True),
        )
    )
    assert section.n_signals == 1
    assert len(section.reference_conductors) == 1


def test_duplicate_conductor_names_are_rejected():
    """Names label the RLGC matrix rows, so collisions would corrupt the result."""
    with pytest.raises(ValueError, match="must be unique"):
        CrossSection(
            conductors=(
                ConductorRegion(rectangular_trace(1e-4, 3.5e-5), "signal"),
                ConductorRegion(rectangular_trace(1e-4, 3.5e-5, x_centre=1e-3), "signal"),
            )
        )


def test_empty_cross_section_is_rejected():
    with pytest.raises(ValueError, match="at least one conductor"):
        CrossSection(conductors=())


def test_overlapping_conductors_are_detectable():
    section = CrossSection(
        conductors=(
            ConductorRegion(rectangular_trace(1e-4, 3.5e-5), "a"),
            ConductorRegion(rectangular_trace(1e-4, 3.5e-5), "b"),
        )
    )
    assert ("a", "b") in section.overlapping_conductor_pairs()


def test_dielectric_region_requires_a_uniaxial_material():
    with pytest.raises(TypeError, match="needs a UniaxialDielectric"):
        DielectricRegion(rectangular_trace(1e-3, 1e-4), DjordjevicSarkar.from_dk_df(4.3, 0.02, 1e9))


# ================================================================================
# Presets
# ================================================================================


def test_microstrip_has_one_signal_and_one_reference():
    section = microstrip(four_layer_stackup(), "F.Cu", mil(5))
    assert section.n_signals == 1
    assert [region.name for region in section.reference_conductors] == ["In1.Cu"]


def test_microstrip_places_the_trace_directly_on_the_dielectric():
    stackup = four_layer_stackup()
    section = microstrip(stackup, "F.Cu", mil(5))
    y_bottom = stackup.bounds_of("F.Cu")[0]
    assert section.signal_conductors[0].polygon.bounds[1] == pytest.approx(y_bottom, rel=1e-12)


def test_microstrip_includes_solder_mask_and_stripline_does_not():
    """Mask loads a microstrip's fringing field; a stripline has none to load."""
    stackup = four_layer_stackup()
    coated = microstrip(stackup, "F.Cu", mil(5), solder_mask=True)
    bare = microstrip(stackup, "F.Cu", mil(5), solder_mask=False)
    inner = stripline(stackup, "In1.Cu", mil(5))

    assert any("Mask" in region.name for region in coated.dielectrics)
    assert not any("Mask" in region.name for region in bare.dielectrics)
    assert not any("Mask" in region.name for region in inner.dielectrics)


def test_conformal_mask_covers_the_trace_and_the_substrate():
    """The mask outline must rise above the trace, not merely sit beside it."""
    stackup = four_layer_stackup()
    section = microstrip(stackup, "F.Cu", mil(5))
    mask = next(region for region in section.dielectrics if "Mask" in region.name)

    trace_top = section.signal_conductors[0].polygon.bounds[3]
    assert mask.polygon.bounds[3] > trace_top, "mask must cover the trace top"
    assert mask.polygon.area > 0.0


def test_stripline_has_references_above_and_below():
    section = stripline(four_layer_stackup(), "In1.Cu", mil(5))
    names = {region.name for region in section.reference_conductors}
    assert names == {"F.Cu", "In2.Cu"}


def test_stripline_on_an_outer_layer_is_refused_with_a_pointer_to_microstrip():
    with pytest.raises(ValueError, match="Use microstrip"):
        stripline(four_layer_stackup(), "F.Cu", mil(5))


def test_microstrip_without_a_plane_below_is_refused():
    stackup = Stackup(
        layers=(MetalLayer("F.Cu", 35e-6), DielectricLayer("core", 1e-3, FR4, LayerKind.CORE))
    )
    with pytest.raises(ValueError, match="no reference plane below"):
        microstrip(stackup, "F.Cu", mil(5))


def test_differential_pair_spacing_is_edge_to_edge_at_the_widest_face():
    stackup = four_layer_stackup()
    width, spacing = mil(5), mil(6)
    section = differential_pair(stackup, "In1.Cu", width, spacing, etch_factor=2.5)

    left, right = sorted(section.signal_conductors, key=lambda r: r.polygon.bounds[0])
    gap = right.polygon.bounds[0] - left.polygon.bounds[2]
    assert gap == pytest.approx(spacing, rel=1e-9)
    assert section.n_signals == 2


def test_differential_pair_is_symmetric_about_the_origin():
    section = differential_pair(four_layer_stackup(), "In1.Cu", mil(5), mil(5))
    centres = sorted(region.polygon.centroid[0] for region in section.signal_conductors)
    assert centres[0] == pytest.approx(-centres[1], rel=1e-12)


def test_differential_pair_on_outer_layer_becomes_coupled_microstrip():
    """One reference below, none above -- decided by the stackup, not a flag."""
    section = differential_pair(four_layer_stackup(), "F.Cu", mil(5), mil(5))
    assert len(section.reference_conductors) == 1


def test_coplanar_waveguide_adds_side_grounds_at_the_requested_gap():
    stackup = four_layer_stackup()
    width, gap = mil(8), mil(6)
    section = coplanar_waveguide(stackup, "F.Cu", width, gap)

    signal = section.signal_conductors[0].polygon
    right_ground = next(r for r in section.reference_conductors if r.name == "coplanar_right")
    assert right_ground.polygon.bounds[0] - signal.bounds[2] == pytest.approx(gap, rel=1e-9)


def test_ungrounded_cpw_omits_the_plane_below():
    stackup = four_layer_stackup()
    grounded = coplanar_waveguide(stackup, "F.Cu", mil(8), mil(6), grounded=True)
    floating = coplanar_waveguide(stackup, "F.Cu", mil(8), mil(6), grounded=False)

    assert any(r.name == "In1.Cu" for r in grounded.reference_conductors)
    assert not any(r.name == "In1.Cu" for r in floating.reference_conductors)


def test_presets_carry_the_roughness_model_onto_the_signal_conductor():
    model = Huray.cannonball(0.5e-6)
    section = microstrip(four_layer_stackup(), "F.Cu", mil(5), roughness=model)
    assert section.signal_conductors[0].roughness is model


def test_etch_factor_and_plating_reach_the_generated_trace():
    """The preset must actually apply them, not silently accept and drop them."""
    stackup = four_layer_stackup()
    plain = microstrip(stackup, "F.Cu", mil(5))
    shaped = microstrip(stackup, "F.Cu", mil(5), etch_factor=2.5, plating_thickness=25e-6)

    assert shaped.signal_conductors[0].polygon.height > plain.signal_conductors[0].polygon.height
    assert shaped.signal_conductors[0].polygon.area > plain.signal_conductors[0].polygon.area


def test_domain_width_defaults_to_many_substrate_heights():
    """Truncation must start far enough out that fringing fields have decayed."""
    stackup = four_layer_stackup()
    section = microstrip(stackup, "F.Cu", mil(5))
    separation = stackup.separation("In1.Cu", "F.Cu")

    x_min, _, x_max, _ = section.bounds
    assert (x_max - x_min) >= 10.0 * separation


def test_domain_narrower_than_the_conductors_is_refused():
    with pytest.raises(ValueError, match="does not enclose"):
        microstrip(four_layer_stackup(), "F.Cu", mil(5), domain_width=10e-6)


def test_unknown_signal_layer_lists_the_metal_layers():
    with pytest.raises(KeyError, match="F.Cu"):
        microstrip(four_layer_stackup(), "In9.Cu", mil(5))


def test_naming_a_dielectric_as_the_signal_layer_is_refused():
    with pytest.raises((ValueError, KeyError), match="core|metal"):
        microstrip(four_layer_stackup(), "core", mil(5))
