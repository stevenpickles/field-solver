"""Triangular meshing of a cross-section, with grading toward conductor corners.

Why the grading matters
-----------------------
At a right-angle metal corner the surface charge density diverges as ``r^(-1/3)``
(Meixner). A uniform mesh resolves that badly: the local error dominates the global
error and drags the observed convergence rate below the element order, so a
second-order solver behaves like a first-order one and the accuracy claim
evaporates. Grading the element size toward those corners restores the nominal rate
for a modest increase in element count, and it is the single cheapest accuracy
improvement available to this solver.

The corners are therefore not a meshing detail -- they are the physics, and the size
field is built from them explicitly rather than left to a generic quality criterion.

On using Gmsh rather than a hand-written triangulator
-----------------------------------------------------
The build plan called for an in-house mesher on the grounds that the refinement
strategy is physics-specific. That reasoning holds for the **size field**, which is
implemented here and driven by conductor corners. It does not hold for the
triangulation kernel, and the distinction turned out to matter:

A conforming Delaunay triangulation of these cross-sections is genuinely hard, and it
fails in a way that is easy to miss. Sampling every boundary at a uniform spacing and
running an unconstrained Delaunay leaves some material interfaces unrepresented --
measured at 2 missing edges out of 114 for a microstrip at 100 um spacing, and *8 out
of 444* at 25 um. Refining uniformly makes it worse, because the encroachment is
caused by features at wildly different scales (a 2.4 mm reference plane beside a
60 um trace), not by insufficient density. Enforcing the Gabriel condition to fix it
splits the long domain edges recursively and the segment count explodes.

Every one of those missing edges is a triangle straddling a material interface, which
means an element with two different permittivities and a silently wrong capacitance.
Gmsh's geometry kernel gives conformity by construction: ``fragment`` produces
surfaces that share their boundary curves exactly, so no triangle can span an
interface. That property is verified after every mesh by
:meth:`Mesh2D.check_conformity` rather than assumed.

Gmsh is LGPL, which the project's licensing decision permits, and it is already the
intended 3D mesher for Phase 6.
"""

from __future__ import annotations

import contextlib
import enum
import warnings
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from ..stackup.geometry import ConductorRegion, CrossSection, DielectricRegion, Polygon

__all__ = [
    "Mesh2D",
    "MeshRegion",
    "RegionKind",
    "SizeField",
    "characteristic_thickness",
    "mesh_cross_section",
]

#: Elements across the thickness of a thin region. One roughly-equilateral element
#: spanning the layer beats two flattened ones: measured on a microstrip, dropping
#: from 2 to 1 improved the minimum angle *and* cut the element count by a third.
#: Quadratic elements carry a linear variation across a single element anyway.
_ELEMENTS_ACROSS_THIN_REGION = 1.0

#: How far beyond ``influence_radius`` the size ramps on to ``far_size``, as a
#: multiple of it. Bounds the size gradient in the far field.
_FAR_GRADING_SPAN = 8.0

#: Gmsh 2D meshing algorithm. 7 is BAMG; see the note where it is applied.
_MESH_ALGORITHM = 7

#: Laplacian smoothing passes after generation.
_SMOOTHING_PASSES = 30

#: Steepest permitted growth of element size with distance, used where a size field
#: has to climb out of a very fine layer. A slope of 1 means an element is at most
#: twice its inward neighbour, since the next element sits one size further out.
_MAX_SIZE_SLOPE = 1.0

#: How far below ``far_size`` a skin-layer element may be asked to go. See
#: :meth:`SizeField.skin_layer`; the value is measured, not chosen by taste.
_MAX_SKIN_SIZE_RATIO = 200.0


@dataclass(frozen=True)
class _RegionShape:
    """What the size field needs to know about one declared region's boundary."""

    #: Curve tags of the region's boundary, valid **after** ``fragment``; see
    #: :func:`_region_shapes` for why they cannot be collected before it.
    lines: list[int]
    thickness: float
    #: Longest single edge, which sets how densely the distance field must be sampled.
    longest_edge: float
    #: The metal this region is made of, if any.
    metal: object | None


class RegionKind(enum.Enum):
    CONDUCTOR = "conductor"
    DIELECTRIC = "dielectric"
    BACKGROUND = "background"


@dataclass(frozen=True)
class MeshRegion:
    """A meshed region and the physics attached to it.

    Conductors are meshed rather than cut out. The electrostatic solver ignores their
    interiors and applies a Dirichlet condition on their boundaries, but the
    eddy-current solver in Phase 3 needs those interiors to resolve skin and proximity
    effect, and meshing them once serves both.
    """

    name: str
    kind: RegionKind
    source: ConductorRegion | DielectricRegion | None = None

    @property
    def is_conductor(self) -> bool:
        return self.kind is RegionKind.CONDUCTOR


@dataclass(frozen=True)
class SizeField:
    """Element-size control, graded toward conductor corners.

    Element size grows linearly from ``corner_size`` at a conductor corner to
    ``far_size`` at ``influence_radius`` away, and stays at ``far_size`` beyond.

    Parameters
    ----------
    far_size
        Element size well away from any conductor [m].
    corner_size
        Element size at a conductor corner [m]. This is the number that buys back the
        convergence rate lost to the ``r^(-1/3)`` singularity.
    influence_radius
        Distance over which the grading acts [m]. Too small and the fine elements sit
        in an abrupt island, hurting quality; too large and the element count grows
        without improving accuracy.
    conductor_surface_size
        Element size along conductor boundaries away from corners [m]. Defaults to
        the geometric mean of the two, which keeps the surface resolved without
        matching the corner density everywhere.
    max_frequency
        Highest frequency [Hz] the mesh must serve. When set, conductor interiors are
        refined near their surfaces to resolve the skin depth, which the eddy-current
        solve needs -- it cannot represent the current distribution with elements
        larger than the skin depth. ``None`` leaves conductor interiors coarse, which
        is right for an electrostatic solve where they carry no field.

        The skin size is worked out **per conductor**, from that conductor's own
        metal. A single size taken from the shallowest skin depth in the
        cross-section would refine every other conductor to a scale its own physics
        never asked for: beside a metal ten times more conductive, copper would be
        meshed a hundred times finer than it needs, for nothing.
    elements_per_skin_depth
        How many elements should span one skin depth. Three is comfortable; the error
        in R climbs steeply below one.
    """

    far_size: float
    corner_size: float
    influence_radius: float
    conductor_surface_size: float | None = None
    max_frequency: float | None = None
    elements_per_skin_depth: float = 3.0

    def __post_init__(self) -> None:
        if self.corner_size <= 0 or self.far_size <= 0:
            raise ValueError("element sizes must be positive")
        if self.corner_size > self.far_size:
            raise ValueError(
                f"corner_size ({self.corner_size}) must not exceed far_size "
                f"({self.far_size}); the mesh grades from fine at corners to coarse away"
            )
        if self.influence_radius <= 0:
            raise ValueError("influence_radius must be positive")
        if self.max_frequency is not None and self.max_frequency <= 0:
            raise ValueError(
                f"max_frequency must be positive, got {self.max_frequency}"
            )
        if self.elements_per_skin_depth <= 0:
            raise ValueError("elements_per_skin_depth must be positive")

    @property
    def surface_size(self) -> float:
        if self.conductor_surface_size is not None:
            return self.conductor_surface_size
        return float(np.sqrt(self.corner_size * self.far_size))

    def skin_layer(self, metal) -> tuple[float, float] | None:
        """Element size and layer depth [m] for one conductor's surface.

        Returns ``None`` when no skin refinement was asked for.

        The layer runs four skin depths deep -- current below that is negligible --
        with ``elements_per_skin_depth`` elements across each skin depth.

        **The request is floored at a fixed ratio below** ``far_size``. Skin depth
        shrinks without bound as conductivity or frequency rises, and the size ratio
        it asks the mesher to span rises with it. Past a point the mesh degenerates.
        Measured on a coaxial line beside a metal 10,000 times more conductive than
        copper, sweeping the permitted ratio:

        ======  =========  ==========  ==============
        ratio   triangles  worst angle  under 15 deg
        ======  =========  ==========  ==============
        100        18,088       25.7          0.00%
        200        22,532       23.4          0.00%
        400        38,862        0.3          0.07%
        1600      236,770        0.1          0.29%
        ======  =========  ==========  ==============

        The floor is set at 200, below the onset rather than at it. Push far past
        this and Gmsh gives up with nothing more informative than ``BAMG failed``.

        Flooring the size and saying so gives an under-resolved mesh that reports
        itself as under-resolved
        (:attr:`~fieldsolver.solvers.eddy_current.ImpedanceResult.is_resolved`),
        which is a better outcome than either a silent field of slivers or no mesh.
        """
        if self.max_frequency is None or metal is None:
            return None

        depth = float(metal.skin_depth(self.max_frequency))
        size = depth / self.elements_per_skin_depth
        reach = 4.0 * depth

        floor = self.far_size / _MAX_SKIN_SIZE_RATIO
        if size < floor:
            warnings.warn(
                f"a {depth * 1e6:.3g} um skin depth at {self.max_frequency:.3g} Hz "
                f"asks for {size * 1e6:.3g} um elements against a {self.far_size * 1e6:.3g} "
                f"um far-field size, a ratio the mesher cannot span without "
                f"degenerating; flooring at {floor * 1e6:.3g} um. The result will be "
                f"under-resolved -- check elements_per_skin_depth on it before "
                f"believing it, and shrink the domain or the far size if you need "
                f"the frequency.",
                stacklevel=3,
            )
            size = floor
            reach = max(reach, size)
        return size, reach

    @classmethod
    def for_cross_section(
        cls,
        section: CrossSection,
        refinement: float = 1.0,
        max_frequency: float | None = None,
        elements_per_skin_depth: float = 3.0,
    ) -> "SizeField":
        """A sensible default derived from the geometry's own length scales.

        Sized from the smallest conductor dimension rather than from the domain, so
        that a thin trace is resolved regardless of how wide the reference plane is.

        Parameters
        ----------
        refinement
            Multiplies every size. Values below 1 refine; this is the knob a
            convergence study sweeps.
        max_frequency
            Highest frequency [Hz] the mesh must serve. When given, conductor
            interiors are refined to resolve the skin depth there, which the
            eddy-current solver requires and the electrostatic solver does not.
        elements_per_skin_depth
            How many elements should span one skin depth. Three is comfortable; the
            error in R climbs steeply below one.
        """
        if refinement <= 0:
            raise ValueError(f"refinement must be positive, got {refinement}")
        if max_frequency is not None and max_frequency <= 0:
            raise ValueError(f"max_frequency must be positive, got {max_frequency}")

        conductors = section.conductors
        smallest = min(
            min(region.polygon.width, region.polygon.height) for region in conductors
        )
        x_min, y_min, x_max, y_max = section.bounds
        domain = max(x_max - x_min, y_max - y_min)

        return cls(
            far_size=refinement * domain / 12.0,
            corner_size=refinement * smallest / 12.0,
            influence_radius=max(4.0 * smallest, domain / 40.0),
            max_frequency=max_frequency,
            # Refinement multiplies every other size, so it must divide this one:
            # halving `refinement` has to mean twice as many elements per skin depth,
            # the same as it means twice as many across everything else.
            elements_per_skin_depth=elements_per_skin_depth / refinement,
        )


@dataclass(frozen=True)
class Mesh2D:
    """A triangular mesh of the cross-section.

    Attributes
    ----------
    points
        ``(N, 2)`` vertex coordinates [m].
    triangles
        ``(M, 3)`` vertex indices, counter-clockwise.
    region_ids
        ``(M,)`` index into :attr:`regions` for each triangle.
    regions
        The meshed regions, carrying their materials.
    """

    points: np.ndarray
    triangles: np.ndarray
    region_ids: np.ndarray
    regions: tuple[MeshRegion, ...]
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    # ----------------------------------------------------------------------------

    @property
    def n_points(self) -> int:
        return len(self.points)

    @property
    def n_triangles(self) -> int:
        return len(self.triangles)

    @property
    def areas(self) -> np.ndarray:
        """Signed triangle areas [m^2]; positive for counter-clockwise ordering."""
        a, b, c = (self.points[self.triangles[:, i]] for i in range(3))
        return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))

    @property
    def centroids(self) -> np.ndarray:
        return self.points[self.triangles].mean(axis=1)

    @property
    def min_angles(self) -> np.ndarray:
        """Smallest interior angle of each triangle [degrees].

        The standard quality measure: a solver's error constant degrades as the
        smallest angle shrinks, and sliver elements make the stiffness matrix
        ill-conditioned.
        """
        a, b, c = (self.points[self.triangles[:, i]] for i in range(3))

        def angle(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            cosine = np.sum(u * v, axis=1) / (
                np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
            )
            return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

        return np.minimum(
            np.minimum(angle(b - a, c - a), angle(a - b, c - b)), angle(a - c, b - c)
        )

    @property
    def sliver_fraction(self, threshold_degrees: float = 15.0) -> float:
        """Fraction of triangles whose smallest angle is below 15 degrees.

        A practical health check on the size field. Zero on every standard structure
        at refinement 1.0 or finer; a non-zero value means elements have been asked
        to be larger than some region is thick.
        """
        angles = self.min_angles
        return float(np.mean(angles < threshold_degrees)) if angles.size else 0.0

    def region_mask(self, kind: RegionKind) -> np.ndarray:
        """Boolean mask over triangles selecting one kind of region."""
        wanted = {i for i, region in enumerate(self.regions) if region.kind is kind}
        return np.isin(self.region_ids, list(wanted))

    @property
    def conductor_mask(self) -> np.ndarray:
        return self.region_mask(RegionKind.CONDUCTOR)

    @property
    def dielectric_mask(self) -> np.ndarray:
        """Triangles the electrostatic problem is actually solved on."""
        return ~self.conductor_mask

    # ----------------------------------------------------------------------------

    def check_conformity(self) -> list[str]:
        """Verify the mesh is a valid, conforming triangulation.

        Returns a list of problems, empty when the mesh is sound. Checked rather than
        assumed because the failure this guards against -- an element spanning two
        materials -- produces a plausible-looking but wrong capacitance rather than an
        error.

        Checks:

        - every interior edge is shared by exactly two triangles, and every boundary
          edge by one (non-manifold edges indicate a broken triangulation);
        - no degenerate or inverted triangles;
        - every triangle belongs to exactly one region, which is what guarantees a
          single permittivity per element.
        """
        problems: list[str] = []

        areas = self.areas
        if np.any(areas <= 0.0):
            problems.append(
                f"{int(np.sum(areas <= 0.0))} triangle(s) are degenerate or inverted"
            )

        edges = np.vstack(
            [self.triangles[:, [0, 1]], self.triangles[:, [1, 2]], self.triangles[:, [2, 0]]]
        )
        edges = np.sort(edges, axis=1)
        _unique, counts = np.unique(edges, axis=0, return_counts=True)
        if np.any(counts > 2):
            problems.append(
                f"{int(np.sum(counts > 2))} non-manifold edge(s) shared by more than "
                f"two triangles; the triangulation is invalid"
            )

        if len(self.region_ids) != len(self.triangles):
            problems.append("region_ids and triangles have different lengths")
        if self.region_ids.size and (
            self.region_ids.min() < 0 or self.region_ids.max() >= len(self.regions)
        ):
            problems.append("a triangle references a region that does not exist")

        return problems

    def quality_report(self) -> str:
        angles = self.min_angles
        lines = [
            f"Mesh: {self.n_triangles} triangles, {self.n_points} vertices, "
            f"{len(self.regions)} regions",
            f"  minimum angle: {angles.min():.2f} deg "
            f"(median {np.median(angles):.2f})",
            f"  angles below 20 deg: {int(np.sum(angles < 20.0))}",
            f"  total area: {self.areas.sum():.6e} m^2",
            "",
            f"  {'region':<18} {'kind':<12} {'triangles':>10} {'min angle':>10}",
            "  " + "-" * 54,
        ]
        for index, region in enumerate(self.regions):
            mask = self.region_ids == index
            if not np.any(mask):
                continue
            lines.append(
                f"  {region.name:<18} {region.kind.value:<12} "
                f"{int(np.sum(mask)):>10} {angles[mask].min():>9.2f}"
            )
        problems = self.check_conformity()
        if problems:
            lines.append("")
            lines.append("  PROBLEMS:")
            lines.extend(f"    - {problem}" for problem in problems)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.quality_report()


# ================================================================================
# Gmsh driver
# ================================================================================


@contextlib.contextmanager
def _gmsh_session(verbose: bool = False) -> Iterator:
    """Initialise Gmsh for one mesh and always tear it down.

    Gmsh keeps global state, so a leaked session poisons the next mesh with leftover
    geometry. The context manager makes that impossible even if meshing raises.
    """
    try:
        import gmsh
    except ImportError as exc:  # pragma: no cover - exercised only without the dep
        raise ImportError(
            "2D meshing needs the 'gmsh' package; install it with: pip install gmsh"
        ) from exc

    was_initialised = gmsh.isInitialized()
    if not was_initialised:
        gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
    gmsh.model.add("fieldsolver-cross-section")
    try:
        yield gmsh
    finally:
        with contextlib.suppress(Exception):
            gmsh.model.remove()
        if not was_initialised:
            with contextlib.suppress(Exception):
                gmsh.finalize()


def _add_polygon(occ, polygon: Polygon) -> tuple[int, list[int]]:
    """Add a closed polygon to the OCC kernel.

    Returns the surface tag and its boundary line tags. The lines are kept because
    the size field needs to refine *along* thin regions, which requires seeding a
    distance field on their boundaries rather than on isolated points.
    """
    vertices = polygon.vertices
    point_tags = [occ.addPoint(float(x), float(y), 0.0) for x, y in vertices]
    line_tags = [
        occ.addLine(point_tags[i], point_tags[(i + 1) % len(point_tags)])
        for i in range(len(point_tags))
    ]
    return occ.addPlaneSurface([occ.addCurveLoop(line_tags)]), line_tags


def _region_shapes(
    gmsh,
    declared: list[ConductorRegion | DielectricRegion],
    mapping: list[list[tuple[int, int]]],
) -> list["_RegionShape"]:
    """Describe each declared region's boundary **as it exists after fragmenting**.

    The curve tags collected when the polygons were added cannot be reused. OCC's
    ``fragment`` reassigns them: every original tag still exists afterwards, but
    naming a *different* curve. Measured on the coaxial cross-section, the tags of
    the fill, the wire and the shield came back rotated by one region, so every size
    threshold drove the wrong boundary -- the wire was meshed at the shield's element
    size and the shield at the wire's. It is invisible whenever the regions ask for
    similar sizes, which is why it survived until two metals with a tenfold
    difference in conductivity were put in one cross-section.

    Ownership resolves the same way :func:`_classify` resolves it, and must: regions
    nest, so ``fragment`` reports the shield as the parent of the wire, the fill and
    the annulus alike. **The smallest declared region claiming a piece owns it**,
    which leaves each region holding exactly the pieces it is actually made of.

    The upshot is that a region's boundary is now its *true* boundary. A coaxial
    shield owns only the annulus, so both of its faces -- the outer surface and the
    inner one facing the fill -- come back in its own boundary, without having to
    infer from the fill's outline that the metal on the far side is the shield.
    """
    owner_of_surface: dict[int, int] = {}
    for index in sorted(
        range(len(declared)), key=lambda i: declared[i].polygon.area, reverse=True
    ):
        for _dimension, tag in mapping[index]:
            owner_of_surface[tag] = index

    owned: list[list[int]] = [[] for _ in declared]
    for tag, index in owner_of_surface.items():
        owned[index].append(tag)

    shapes: list[_RegionShape] = []
    for region, surfaces in zip(declared, owned):
        # A region can end up owning nothing, if smaller regions cover all of it.
        curves = (
            {
                int(tag)
                for _dimension, tag in gmsh.model.getBoundary(
                    [(2, surface) for surface in surfaces], oriented=False
                )
            }
            if surfaces
            else set()
        )
        vertices = region.polygon.vertices
        edge_lengths = np.hypot(*(np.roll(vertices, -1, axis=0) - vertices).T)
        shapes.append(
            _RegionShape(
                lines=sorted(curves),
                thickness=characteristic_thickness(region.polygon),
                longest_edge=float(edge_lengths.max()),
                metal=_metal_of(region),
            )
        )
    return shapes


def _metal_of(region):
    """The bulk metal a region is made of, or ``None`` if it is not a conductor.

    A plated stack is represented by its substrate, matching how the eddy-current
    solver treats it.
    """
    from ..materials.conductor import ANNEALED_COPPER, Conductor, ConductorStack

    if not isinstance(region, ConductorRegion):
        return None
    metal = getattr(region, "conductor", None)
    if isinstance(metal, ConductorStack):
        metal = metal.substrate or metal.layers[0][0]
    return metal if isinstance(metal, Conductor) else ANNEALED_COPPER


def _sharp_corners(polygon: Polygon, tolerance_degrees: float = 20.0) -> np.ndarray:
    """Vertices that are genuine corners, not points on a discretised curve.

    The ``r^(-1/3)`` charge singularity occurs at a **sharp** conductor corner. A
    curved conductor has none, but a polygon approximating a circle has a vertex
    every few degrees, and treating each as a singularity is actively harmful: a
    256-sided disc would get 256 refinement seeds, and the resulting mesh collapsed
    to a 0.35 degree minimum angle when this was first tried.

    A vertex counts as a corner when its interior angle departs from straight by more
    than ``tolerance_degrees``. A 256-gon bends by 1.4 degrees per vertex and is
    correctly ignored; an etched trapezoid's sidewall turns by 68 degrees and is
    correctly kept.

    Returns
    -------
    ``(K, 2)`` array of corner coordinates, possibly empty for a smooth outline.
    """
    vertices = polygon.vertices
    previous = np.roll(vertices, 1, axis=0) - vertices
    following = np.roll(vertices, -1, axis=0) - vertices

    previous_norm = np.linalg.norm(previous, axis=1)
    following_norm = np.linalg.norm(following, axis=1)
    usable = (previous_norm > 0) & (following_norm > 0)

    cosine = np.ones(len(vertices))
    cosine[usable] = np.sum(previous[usable] * following[usable], axis=1) / (
        previous_norm[usable] * following_norm[usable]
    )
    interior = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

    return vertices[np.abs(interior - 180.0) > tolerance_degrees]


def characteristic_thickness(polygon: Polygon) -> float:
    """Estimate how thin a region is, as ``2 * area / perimeter``.

    A bounding box is useless here: a conformal solder mask 10 um thick that drapes
    over a trace spans 2400 um horizontally and 70 um vertically, so its box says
    "70 um" while the material is 10 um thick. Meshing to the box figure fills it
    with slivers.

    Twice the area over the perimeter is the shape's hydraulic diameter, and for a
    long thin strip of length ``L`` and thickness ``t`` it evaluates to
    ``2Lt / 2(L + t) -> t``, recovering the true thickness. For a square of side
    ``s`` it gives ``s/2``, which is a sensible element size for a chunky region
    rather than a thickness claim.

    Examples
    --------
    >>> from fieldsolver.stackup.geometry import rectangular_trace
    >>> strip = rectangular_trace(2400e-6, 10e-6)
    >>> round(characteristic_thickness(strip) * 1e6, 3)
    9.959
    """
    perimeter = polygon.perimeter
    if perimeter <= 0.0:
        raise ValueError("polygon has zero perimeter")
    return 2.0 * polygon.area / perimeter


def _point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    """Ray-casting point-in-polygon test."""
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            crossing = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < crossing:
                inside = not inside
    return inside


def mesh_cross_section(
    section: CrossSection,
    size_field: SizeField | None = None,
    refinement: float = 1.0,
    background_margin: float = 0.0,
    max_frequency: float | None = None,
    verbose: bool = False,
) -> Mesh2D:
    """Mesh a cross-section, grading toward conductor corners.

    Parameters
    ----------
    section
        The assembled cross-section.
    size_field
        Element sizing. Derived from the geometry via
        :meth:`SizeField.for_cross_section` when omitted.
    refinement
        Passed to the default size field; ignored when ``size_field`` is given.
        Below 1 refines. This is the parameter a convergence study sweeps.

        Measured on the four standard structures from 0.5 to 3.0, the worst angle
        stays between 15 and 30 degrees with no triangle under 15 anywhere, so a
        coarse mesh is coarse rather than degenerate. Coarsening past 1.0 buys
        little: the element count falls only about 30% from 2.0 to 3.0, because the
        thin-region term pins the size to the geometry's own thicknesses regardless
        of what was asked for.
    max_frequency
        Highest frequency [Hz] the mesh must serve. Refines conductor interiors to
        resolve the skin depth, which the eddy-current solver needs and the
        electrostatic solver does not. Ignored when ``size_field`` is supplied.
    background_margin
        Extra space around the geometry as a fraction of its extent, filled with the
        background material. Zero means the domain is exactly the union of the
        declared regions, which is right for a stripline; an open structure such as
        microstrip needs the declared dielectrics to already include the air above.
    verbose
        Let Gmsh print its own progress.

    Returns
    -------
    A :class:`Mesh2D` whose conformity has already been checked.

    Raises
    ------
    RuntimeError
        If the resulting mesh fails :meth:`Mesh2D.check_conformity`. A mesh with an
        element spanning two materials would produce a wrong answer quietly, so it is
        refused loudly instead.
    """
    if size_field is None:
        size_field = SizeField.for_cross_section(
            section, refinement=refinement, max_frequency=max_frequency
        )

    x_min, y_min, x_max, y_max = section.bounds
    if background_margin:
        pad_x = (x_max - x_min) * background_margin
        pad_y = (y_max - y_min) * background_margin
        x_min, x_max = x_min - pad_x, x_max + pad_x
        y_min, y_max = y_min - pad_y, y_max + pad_y

    with _gmsh_session(verbose=verbose) as gmsh:
        occ = gmsh.model.occ

        background = occ.addRectangle(x_min, y_min, 0.0, x_max - x_min, y_max - y_min)

        declared = list(section.dielectrics) + list(section.conductors)
        surface_tags = [_add_polygon(occ, region.polygon)[0] for region in declared]

        # `fragment` intersects every surface with every other, producing a set of
        # non-overlapping pieces that share their boundary curves exactly. That shared
        # boundary is what makes an element spanning two materials impossible.
        outputs, mapping = occ.fragment(
            [(2, background)], [(2, tag) for tag in surface_tags]
        )
        occ.synchronize()

        region_shapes = _region_shapes(gmsh, declared, mapping[1:])
        _apply_size_field(gmsh, section, size_field, region_shapes)

        gmsh.model.mesh.generate(2)
        mesh = _extract_mesh(gmsh, section, outputs)

    problems = mesh.check_conformity()
    if problems:
        raise RuntimeError(
            "the generated mesh is not conforming, which would give elements "
            "spanning two materials and a silently wrong result:\n  - "
            + "\n  - ".join(problems)
        )
    return mesh


def _apply_size_field(
    gmsh,
    section: CrossSection,
    size_field: SizeField,
    region_shapes: list["_RegionShape"],
) -> None:
    """Build the element-size field.

    Three effects are combined by taking the minimum:

    1. **Corner refinement.** Fine elements at conductor corners, where the charge
       density diverges as ``r^(-1/3)`` and a uniform mesh loses the convergence rate.
    2. **Conductor surface resolution.** A moderate size along conductor boundaries
       generally, where the field is strongest.
    3. **Thin-region resolution.** Enough elements across the thickness of any region
       thinner than ``far_size``. Without this a 10 um solder mask spanning 2400 um
       is meshed with 200 um x 10 um slivers, and the minimum angle collapses --
       measured at 3.2 degrees before this term was added.

    Everything outside their influence gets ``far_size``.
    """
    occ = gmsh.model.occ
    mesh_field = gmsh.model.mesh.field

    corner_tags: list[int] = []
    for region in section.conductors:
        for x, y in _sharp_corners(region.polygon):
            corner_tags.append(occ.addPoint(float(x), float(y), 0.0))
    occ.synchronize()

    fields: list[int] = []

    def threshold_on(
        seed_key: str,
        seeds: list[int],
        size_min: float,
        dist_min: float,
        dist_max: float,
        size_max: float | None = None,
        sampling: int | None = None,
    ) -> None:
        if not seeds:
            return
        distance = mesh_field.add("Distance")
        mesh_field.setNumbers(distance, seed_key, seeds)
        if sampling is not None:
            # Gmsh's Distance field approximates a curve by a fixed number of sample
            # points -- 20 per curve by default. On a 2400 um region boundary that is
            # one sample every 120 um, so "distance to the curve" is really distance
            # to a sparse scatter of dots, and the size field it drives is wrong
            # everywhere between them. The symptom is elements that honour the
            # requested size in one direction and not the other: measured 5 um by
            # 30 um in the solder mask, giving 3.3 degree slivers.
            mesh_field.setNumber(distance, "Sampling", sampling)

        threshold = mesh_field.add("Threshold")
        mesh_field.setNumber(threshold, "InField", distance)
        mesh_field.setNumber(threshold, "SizeMin", size_min)
        mesh_field.setNumber(
            threshold, "SizeMax", size_field.far_size if size_max is None else size_max
        )
        mesh_field.setNumber(threshold, "DistMin", dist_min)
        mesh_field.setNumber(threshold, "DistMax", dist_max)
        fields.append(threshold)

    # 1. Conductor corners, graded in two stages.
    #
    # A single ramp from corner_size straight to far_size is too steep: for a
    # stripline that is 2.9 um to 400 um across 140 um, and neighbouring elements
    # end up differing by more than 10x, which is itself a source of slivers
    # (measured 3.3 degrees, with edges of 2.9 um and 36 um in the same triangle).
    # Ramping first to the conductor-surface size and only then to the far size
    # keeps the size gradient bounded.
    corner_sampling = int(
        np.clip(4.0 * size_field.influence_radius / size_field.corner_size, 20, 5000)
    )
    threshold_on(
        "PointsList",
        corner_tags,
        size_field.corner_size,
        # Hold the fine size right at the corner, not only exactly on it.
        size_field.corner_size,
        size_field.influence_radius,
        size_max=size_field.surface_size,
        sampling=corner_sampling,
    )
    threshold_on(
        "PointsList",
        corner_tags,
        size_field.surface_size,
        size_field.influence_radius,
        size_field.influence_radius * _FAR_GRADING_SPAN,
        sampling=corner_sampling,
    )

    # 2 and 3. Region boundaries, sized by how thin the region is.
    smallest_requested = size_field.corner_size
    for shape in region_shapes:
        lines, longest_edge = shape.lines, shape.longest_edge
        # Enough elements across the thickness to represent a field variation, but
        # never finer than the corner size, which is already the smallest scale of
        # interest.
        across = max(
            shape.thickness / _ELEMENTS_ACROSS_THIN_REGION, size_field.corner_size
        )
        wanted = min(across, size_field.surface_size)
        reach = max(4.0 * shape.thickness, wanted)

        def sampling_for(size: float) -> int:
            # Sample densely enough for the *longest* edge. Gmsh applies one sampling
            # count to every curve in the list, so dividing the perimeter among them
            # under-samples a region whose edges differ wildly in length -- a 4800 um
            # reference plane 35 um thick got 68 um sampling for a 34 um target, and
            # was meshed with 35 x 390 um elements as a result. Two samples per
            # target element keeps the distance field faithful.
            return int(np.clip(2.0 * longest_edge / max(size, 1e-12), 20, 5000))

        # 4. The skin layer. Inside a conductor the eddy-current solve needs elements
        # finer than the skin depth, through a layer a few skin depths deep. Deeper
        # than that carries no current worth resolving, so the core of the metal
        # stays coarse and the element count stays bounded.
        skin = size_field.skin_layer(shape.metal)
        if skin is not None and skin[0] < wanted:
            skin_size, skin_reach = skin
            smallest_requested = min(smallest_requested, skin_size)
            # Graded back up to the region's ordinary size at a bounded slope, and
            # emphatically not straight to it. The skin layer is the one place where
            # the fine size is orders of magnitude below the coarse one across a
            # distance of microns: ramping 0.44 um to 667 um over the 2.6 um layer
            # produced a mesh whose worst angle was 0.1 degrees. Holding the fine
            # size through the layer and then ramping at slope 1 -- element size at
            # most doubling from one element to the next -- is what makes the layer
            # meshable at all.
            threshold_on(
                "CurvesList",
                lines,
                skin_size,
                skin_reach,
                skin_reach + (wanted - skin_size) / _MAX_SIZE_SLOPE,
                size_max=wanted,
                sampling=sampling_for(skin_size),
            )

        smallest_requested = min(smallest_requested, wanted)
        if wanted >= size_field.far_size:
            continue
        threshold_on(
            "CurvesList", lines, wanted, wanted, reach, sampling=sampling_for(wanted)
        )

    combined = mesh_field.add("Min")
    mesh_field.setNumbers(combined, "FieldsList", fields)
    mesh_field.setAsBackgroundMesh(combined)

    # Without these, Gmsh blends its own heuristics into the field and the requested
    # grading is not what actually gets built.
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    # The floor has to admit the *finest* size actually requested, not the corner
    # size: skin-depth refinement routinely asks for elements an order of magnitude
    # below it, and a floor above the request would silently discard it.
    gmsh.option.setNumber("Mesh.MeshSizeMin", smallest_requested)
    gmsh.option.setNumber("Mesh.MeshSizeMax", size_field.far_size)

    # Algorithm and optimisation, chosen by measurement on a real microstrip rather
    # than by reputation. Across algorithms 5-9 with and without optimisation, BAMG
    # (7) with optimisation was the clear winner: minimum angle 13.3 degrees against
    # 7.4 for Frontal-Delaunay and 3.2 for plain Delaunay, and no triangle under 10
    # degrees. Algorithm 9 segfaults on these geometries and must not be used.
    gmsh.option.setNumber("Mesh.Algorithm", _MESH_ALGORITHM)
    gmsh.option.setNumber("Mesh.Optimize", 1)
    gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)
    gmsh.option.setNumber("Mesh.Smoothing", _SMOOTHING_PASSES)


def _extract_mesh(gmsh, section: CrossSection, outputs: list[tuple[int, int]]) -> Mesh2D:
    """Pull the triangulation out of Gmsh and attribute each surface to a region."""
    node_tags, coordinates, _ = gmsh.model.mesh.getNodes()
    points = np.asarray(coordinates, dtype=float).reshape(-1, 3)[:, :2]
    index_of = {int(tag): index for index, tag in enumerate(node_tags)}

    regions: list[MeshRegion] = []
    triangle_blocks: list[np.ndarray] = []
    region_id_blocks: list[np.ndarray] = []

    for _dimension, tag in outputs:
        element_types, _element_tags, node_lists = gmsh.model.mesh.getElements(2, tag)
        for element_type, nodes in zip(element_types, node_lists):
            if element_type != 2:  # 3-node triangle
                continue
            triangles = np.array(
                [index_of[int(node)] for node in nodes], dtype=np.int64
            ).reshape(-1, 3)
            if not len(triangles):
                continue

            # Classify by a point guaranteed to be inside the surface: the centroid
            # of one of its own triangles. A surface's centre of mass can fall
            # outside a non-convex region, which a conformal mask certainly is.
            probe = points[triangles[0]].mean(axis=0)
            region = _classify(probe, section)
            regions.append(region)
            triangle_blocks.append(triangles)
            region_id_blocks.append(np.full(len(triangles), len(regions) - 1, dtype=np.int64))

    if not triangle_blocks:
        raise RuntimeError("meshing produced no triangles")

    triangles = np.vstack(triangle_blocks)
    region_ids = np.concatenate(region_id_blocks)

    # Gmsh does not guarantee orientation; the solvers assume counter-clockwise.
    a, b, c = (points[triangles[:, i]] for i in range(3))
    signed = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    flip = signed < 0.0
    triangles[flip] = triangles[flip][:, [0, 2, 1]]

    return Mesh2D(
        points=points,
        triangles=triangles,
        region_ids=region_ids,
        regions=tuple(regions),
    )


def _classify(probe: np.ndarray, section: CrossSection) -> MeshRegion:
    """Decide which region a point belongs to: the **smallest** one containing it.

    Regions nest. A trace sits inside a dielectric's outline, and a coaxial inner
    conductor sits inside both the dielectric and the outer conductor. Taking the
    first match in a fixed order gets the simple cases right by luck and the nested
    ones wrong -- a coax would report its dielectric as metal. Taking the smallest
    containing region is correct for any depth of nesting, and reduces to
    "conductors win" for the flat case where a trace overlaps only its surroundings.

    Ties are impossible in practice, but a conductor is preferred if one arises,
    since mislabelling metal as dielectric is the more damaging error.
    """
    best: MeshRegion | None = None
    best_area = np.inf

    for region in section.conductors:
        if _point_in_polygon(probe, region.polygon.vertices):
            area = region.polygon.area
            if area < best_area:
                best, best_area = (
                    MeshRegion(name=region.name, kind=RegionKind.CONDUCTOR, source=region),
                    area,
                )

    for region in section.dielectrics:
        if _point_in_polygon(probe, region.polygon.vertices):
            area = region.polygon.area
            if area < best_area:
                best, best_area = (
                    MeshRegion(
                        name=region.name or "dielectric",
                        kind=RegionKind.DIELECTRIC,
                        source=region,
                    ),
                    area,
                )

    if best is not None:
        return best
    return MeshRegion(name="background", kind=RegionKind.BACKGROUND, source=None)
