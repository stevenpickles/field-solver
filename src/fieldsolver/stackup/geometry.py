"""Cross-section geometry: polygons for traces, planes and dielectric regions.

This module turns a stackup plus a trace specification into the closed polygons the
mesher consumes. It is where the geometric fidelity that justifies a field solver
actually enters -- a solver fed rectangular traces in a uniform dielectric is just an
expensive way to evaluate a closed-form formula.

Coordinate frame
----------------
``x`` runs across the trace width, ``y`` runs up through the stackup, and ``z`` is
the propagation direction out of the page. Consistent with
:mod:`fieldsolver.stackup.model`, ``y`` increases upward.

Why traces are trapezoids
-------------------------
Subtractive etching does not produce rectangles. Photoresist sits on top of the foil
and the etchant works downward, so the top of a trace sidewall is exposed to etchant
from the very start while the bottom is exposed only as the trench bottoms out. The
top therefore recedes further, and the finished conductor is a trapezoid **wider at
the bottom**, against the dielectric.

The severity is set by the *etch factor*, defined by IPC as

    ``EF = copper thickness / lateral undercut per side``

so a larger etch factor means straighter sidewalls. Values around 2.5 are typical.
The effect is not subtle: at ``EF = 2.5`` a 5 mil trace in 1 oz copper loses about
28 um of top width, a fifth of its nominal width, which moves impedance by several
percent. Modelling it is the difference between a solver and a calculator.

Pattern-plated outer layers can invert the taper -- plated copper mushrooms over the
resist and ends up wider at the top -- so :func:`trapezoidal_trace` accepts any pair
of widths rather than assuming the usual direction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..materials.anisotropy import UniaxialDielectric
from ..materials.conductor import ANNEALED_COPPER, Conductor, ConductorStack
from ..materials.roughness import RoughnessModel, SmoothConductor

__all__ = [
    "ConductorRegion",
    "CrossSection",
    "DielectricRegion",
    "Polygon",
    "etch_factor_to_undercut",
    "plate_trace",
    "rectangular_trace",
    "sidewall_angle_to_etch_factor",
    "trapezoidal_trace",
]


# ================================================================================
# Polygon primitive
# ================================================================================


@dataclass(frozen=True)
class Polygon:
    """A simple closed polygon in the cross-section plane.

    Vertices are stored without repeating the first point at the end; the closing
    edge is implicit. Orientation is normalised to counter-clockwise on
    construction, so downstream code -- outward normals, panel orientation in the
    boundary-element solver, area signs -- can rely on it rather than re-deriving it.

    Parameters
    ----------
    vertices
        ``(N, 2)`` array of ``(x, y)`` coordinates in metres.
    """

    vertices: np.ndarray

    def __post_init__(self) -> None:
        points = np.asarray(self.vertices, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(
                f"vertices must have shape (N, 2), got {points.shape}"
            )
        if len(points) < 3:
            raise ValueError(f"a polygon needs at least 3 vertices, got {len(points)}")

        # Drop a duplicated closing vertex if the caller supplied one.
        if np.allclose(points[0], points[-1]):
            points = points[:-1]
            if len(points) < 3:
                raise ValueError("polygon degenerates to fewer than 3 distinct vertices")

        if _signed_area(points) < 0.0:
            points = points[::-1]

        object.__setattr__(self, "vertices", np.ascontiguousarray(points))

    # ----------------------------------------------------------------------------

    @property
    def area(self) -> float:
        """Enclosed area [m^2]. Always positive, orientation being normalised."""
        return abs(_signed_area(self.vertices))

    @property
    def centroid(self) -> np.ndarray:
        """Area centroid ``(x, y)`` [m].

        Uses the standard polygon centroid formula, not the mean of the vertices --
        those differ for any polygon whose vertices are unevenly spaced, which
        includes every trapezoid.
        """
        points = self.vertices
        rolled = np.roll(points, -1, axis=0)
        cross = points[:, 0] * rolled[:, 1] - rolled[:, 0] * points[:, 1]
        area = cross.sum() / 2.0
        if abs(area) < 1e-300:
            return points.mean(axis=0)
        cx = ((points[:, 0] + rolled[:, 0]) * cross).sum() / (6.0 * area)
        cy = ((points[:, 1] + rolled[:, 1]) * cross).sum() / (6.0 * area)
        return np.array([cx, cy])

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """``(x_min, y_min, x_max, y_max)`` [m]."""
        low = self.vertices.min(axis=0)
        high = self.vertices.max(axis=0)
        return (float(low[0]), float(low[1]), float(high[0]), float(high[1]))

    @property
    def width(self) -> float:
        x_min, _, x_max, _ = self.bounds
        return x_max - x_min

    @property
    def height(self) -> float:
        _, y_min, _, y_max = self.bounds
        return y_max - y_min

    @property
    def perimeter(self) -> float:
        """Total edge length [m], which sets the conductor's surface area."""
        rolled = np.roll(self.vertices, -1, axis=0)
        return float(np.hypot(*(rolled - self.vertices).T).sum())

    # ----------------------------------------------------------------------------

    def translated(self, dx: float = 0.0, dy: float = 0.0) -> "Polygon":
        return Polygon(self.vertices + np.array([dx, dy]))

    def mirrored_x(self, axis: float = 0.0) -> "Polygon":
        """Reflect about a vertical line, for building symmetric structures."""
        mirrored = self.vertices.copy()
        mirrored[:, 0] = 2.0 * axis - mirrored[:, 0]
        return Polygon(mirrored)

    def flipped_y(self, axis: float = 0.0) -> "Polygon":
        """Reflect about a horizontal line, e.g. to place a trace on the bottom side."""
        flipped = self.vertices.copy()
        flipped[:, 1] = 2.0 * axis - flipped[:, 1]
        return Polygon(flipped)

    def overlaps_bounds(self, other: "Polygon") -> bool:
        """Cheap bounding-box overlap test, used for validation rather than geometry."""
        ax0, ay0, ax1, ay1 = self.bounds
        bx0, by0, bx1, by1 = other.bounds
        return not (ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0)

    def __len__(self) -> int:
        return len(self.vertices)


def _signed_area(points: np.ndarray) -> float:
    """Shoelace signed area; positive for counter-clockwise ordering."""
    rolled = np.roll(points, -1, axis=0)
    return float((points[:, 0] * rolled[:, 1] - rolled[:, 0] * points[:, 1]).sum() / 2.0)


# ================================================================================
# Etch factor conversions
# ================================================================================


def etch_factor_to_undercut(thickness: float, etch_factor: float) -> float:
    """Lateral undercut per side [m] from the IPC etch factor.

    ``undercut = thickness / etch_factor``

    Parameters
    ----------
    thickness
        Conductor thickness [m].
    etch_factor
        IPC etch factor: vertical etch depth divided by lateral undercut per side.
        Larger means straighter sidewalls. Typical process values are 2-4, with
        inner layers around 2.5. Use ``math.inf`` for a perfectly vertical sidewall.

    Examples
    --------
    >>> round(etch_factor_to_undercut(35e-6, 2.5) * 1e6, 2)
    14.0
    """
    if thickness <= 0.0:
        raise ValueError(f"thickness must be positive, got {thickness}")
    if etch_factor <= 0.0:
        raise ValueError(
            f"etch factor must be positive, got {etch_factor}; use math.inf for a "
            f"perfectly vertical sidewall"
        )
    return thickness / etch_factor


def sidewall_angle_to_etch_factor(angle_deg: float) -> float:
    """Convert a sidewall angle measured from vertical into an IPC etch factor.

    ``EF = 1 / tan(angle)``, since the undercut is the horizontal run over a
    vertical rise of one conductor thickness. Zero degrees -- a perfectly vertical
    wall -- gives an infinite etch factor.

    Examples
    --------
    >>> round(sidewall_angle_to_etch_factor(45.0), 6)
    1.0
    >>> sidewall_angle_to_etch_factor(0.0)
    inf
    """
    if not 0.0 <= angle_deg < 90.0:
        raise ValueError(
            f"sidewall angle must lie in [0, 90) degrees from vertical, got {angle_deg}"
        )
    if angle_deg == 0.0:
        return math.inf
    return 1.0 / math.tan(math.radians(angle_deg))


# ================================================================================
# Trace shapes
# ================================================================================


def rectangular_trace(
    width: float, thickness: float, x_centre: float = 0.0, y_bottom: float = 0.0
) -> Polygon:
    """An idealised rectangular conductor cross-section.

    Provided for comparison against closed-form formulas, which universally assume
    it. Real etched conductors are trapezoidal -- see :func:`trapezoidal_trace`.
    """
    if width <= 0.0:
        raise ValueError(f"width must be positive, got {width}")
    if thickness <= 0.0:
        raise ValueError(f"thickness must be positive, got {thickness}")

    half = width / 2.0
    return Polygon(
        np.array(
            [
                [x_centre - half, y_bottom],
                [x_centre + half, y_bottom],
                [x_centre + half, y_bottom + thickness],
                [x_centre - half, y_bottom + thickness],
            ]
        )
    )


def trapezoidal_trace(
    bottom_width: float,
    top_width: float,
    thickness: float,
    x_centre: float = 0.0,
    y_bottom: float = 0.0,
) -> Polygon:
    """A trapezoidal conductor, specified by both widths directly.

    No ordering is imposed on the two widths. Etched traces are wider at the bottom,
    but pattern-plated outer-layer copper can mushroom over the resist and finish
    wider at the top, and both are representable.

    Parameters
    ----------
    bottom_width
        Width at the dielectric interface [m].
    top_width
        Width at the upper surface [m].
    thickness
        Conductor thickness [m].
    x_centre
        Horizontal centre [m]; the trapezoid is symmetric about it.
    y_bottom
        Vertical position of the lower face [m].
    """
    if bottom_width <= 0.0 or top_width <= 0.0:
        raise ValueError(
            f"both widths must be positive, got bottom={bottom_width}, top={top_width}"
        )
    if thickness <= 0.0:
        raise ValueError(f"thickness must be positive, got {thickness}")

    half_bottom = bottom_width / 2.0
    half_top = top_width / 2.0
    return Polygon(
        np.array(
            [
                [x_centre - half_bottom, y_bottom],
                [x_centre + half_bottom, y_bottom],
                [x_centre + half_top, y_bottom + thickness],
                [x_centre - half_top, y_bottom + thickness],
            ]
        )
    )


def trace_from_etch_factor(
    width: float,
    thickness: float,
    etch_factor: float = math.inf,
    x_centre: float = 0.0,
    y_bottom: float = 0.0,
    width_reference: str = "bottom",
) -> Polygon:
    """A trapezoidal conductor derived from a nominal width and an etch factor.

    The everyday entry point: fabricators quote an etch factor, and designers work
    in a single nominal width.

    Parameters
    ----------
    width
        Nominal width [m].
    thickness
        Conductor thickness [m].
    etch_factor
        IPC etch factor. Defaults to infinity, giving a rectangle.
    x_centre, y_bottom
        Placement [m].
    width_reference
        Which edge ``width`` describes:

        - ``"bottom"`` (default): the nominal width is at the dielectric interface
          and the top is narrower by twice the undercut. This matches how
          impedance-controlled stackups are usually specified.
        - ``"top"``: the nominal width is the narrow upper surface, and the bottom
          comes out wider.
        - ``"middle"``: the nominal width is the mean, so the trapezoid straddles
          it. Use when the drawn width is understood as the average.

    Raises
    ------
    ValueError
        If the undercut consumes the whole width -- a thick conductor with a poor
        etch factor can genuinely etch away to nothing, and silently returning a
        zero-width trace would be worse than failing.
    """
    if width <= 0.0:
        raise ValueError(f"width must be positive, got {width}")

    if math.isinf(etch_factor):
        undercut = 0.0
    else:
        undercut = etch_factor_to_undercut(thickness, etch_factor)

    if width_reference == "bottom":
        bottom_width, top_width = width, width - 2.0 * undercut
    elif width_reference == "top":
        bottom_width, top_width = width + 2.0 * undercut, width
    elif width_reference == "middle":
        bottom_width, top_width = width + undercut, width - undercut
    else:
        raise ValueError(
            f"width_reference must be 'bottom', 'top' or 'middle', got {width_reference!r}"
        )

    if top_width <= 0.0:
        raise ValueError(
            f"an etch factor of {etch_factor:g} undercuts {undercut * 1e6:.2f} um per "
            f"side, which consumes the whole {width * 1e6:.2f} um width of a "
            f"{thickness * 1e6:.2f} um thick conductor. Either the etch factor or the "
            f"copper weight is unrealistic for this trace width."
        )

    return trapezoidal_trace(bottom_width, top_width, thickness, x_centre, y_bottom)


def plate_trace(trace: Polygon, plating_thickness: float) -> Polygon:
    """Grow a trace by a conformal plating layer on its top and sides.

    Outer-layer copper is electroplated during through-hole metallisation, which
    adds metal everywhere except the face already bonded to the dielectric. A board
    specified as "1 oz outer" commonly finishes near 2 oz once plating is included,
    so ignoring this understates conductor cross-section substantially.

    The model grows the top face upward by ``plating_thickness`` and both sidewalls
    outward by the same amount, leaving the bottom face fixed. Corner rounding is
    not represented; the error it introduces is far below the effect of the plating
    itself.

    Parameters
    ----------
    trace
        The unplated conductor, assumed to be a four-sided trapezoid with its lower
        face horizontal.
    plating_thickness
        Plated copper thickness [m].
    """
    if plating_thickness < 0.0:
        raise ValueError(f"plating thickness must be non-negative, got {plating_thickness}")
    if plating_thickness == 0.0:
        return trace
    if len(trace) != 4:
        raise ValueError(
            f"plating expects a four-sided trace cross-section, got {len(trace)} vertices"
        )

    x_min, y_min, x_max, y_max = trace.bounds
    centre = 0.5 * (x_min + x_max)

    # Recover the two widths from the vertices at the lower and upper faces.
    at_bottom = trace.vertices[np.isclose(trace.vertices[:, 1], y_min)]
    at_top = trace.vertices[np.isclose(trace.vertices[:, 1], y_max)]
    if len(at_bottom) != 2 or len(at_top) != 2:
        raise ValueError(
            "plating expects a trapezoid with horizontal top and bottom faces"
        )

    bottom_width = float(np.ptp(at_bottom[:, 0])) + 2.0 * plating_thickness
    top_width = float(np.ptp(at_top[:, 0])) + 2.0 * plating_thickness
    thickness = (y_max - y_min) + plating_thickness

    return trapezoidal_trace(bottom_width, top_width, thickness, centre, y_min)


# ================================================================================
# Regions and the assembled cross-section
# ================================================================================


@dataclass(frozen=True)
class ConductorRegion:
    """A conductor in the cross-section.

    Parameters
    ----------
    polygon
        Its cross-sectional outline.
    name
        Identifier used in RLGC matrix labelling and in reports.
    conductor
        Bulk metal, or a plated stack.
    roughness
        Surface roughness model applied to this conductor's boundary.
    is_reference
        True for reference planes and shields -- conductors held at the reference
        potential rather than carrying an independent signal. The distinction
        determines the size of the extracted RLGC matrices: an N-signal, M-reference
        cross-section yields N x N matrices, not (N+M) x (N+M).
    """

    polygon: Polygon
    name: str
    conductor: Conductor | ConductorStack = ANNEALED_COPPER
    roughness: RoughnessModel = field(default_factory=SmoothConductor)
    is_reference: bool = False


@dataclass(frozen=True)
class DielectricRegion:
    """A dielectric region of the cross-section."""

    polygon: Polygon
    material: UniaxialDielectric
    name: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.material, UniaxialDielectric):
            raise TypeError(
                f"dielectric region {self.name!r} needs a UniaxialDielectric; wrap an "
                f"isotropic model with UniaxialDielectric.isotropic(model)"
            )


@dataclass(frozen=True)
class CrossSection:
    """A complete 2D cross-section ready for meshing.

    Parameters
    ----------
    conductors
        Signal conductors and reference planes.
    dielectrics
        Dielectric regions. Expected to tile the solid part of the domain without
        overlapping; anything not covered is treated as ``background``.
    background
        Material filling the space outside every dielectric region -- air above a
        microstrip, for instance.
    name
        Identifier for reports.
    """

    conductors: tuple[ConductorRegion, ...]
    dielectrics: tuple[DielectricRegion, ...] = ()
    background: UniaxialDielectric | None = None
    name: str = ""

    def __post_init__(self) -> None:
        if not self.conductors:
            raise ValueError("a cross-section needs at least one conductor")

        names = [region.name for region in self.conductors]
        duplicates = {name for name in names if names.count(name) > 1}
        if duplicates:
            raise ValueError(
                f"conductor names must be unique for RLGC labelling, but "
                f"{sorted(duplicates)} appear more than once"
            )

    # ----------------------------------------------------------------------------

    @property
    def signal_conductors(self) -> tuple[ConductorRegion, ...]:
        """Conductors carrying independent signals; these set the RLGC matrix size."""
        return tuple(region for region in self.conductors if not region.is_reference)

    @property
    def reference_conductors(self) -> tuple[ConductorRegion, ...]:
        return tuple(region for region in self.conductors if region.is_reference)

    @property
    def n_signals(self) -> int:
        """Order of the extracted RLGC matrices."""
        return len(self.signal_conductors)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """``(x_min, y_min, x_max, y_max)`` enclosing every region [m]."""
        polygons = [region.polygon for region in self.conductors]
        polygons += [region.polygon for region in self.dielectrics]
        lows = np.array([polygon.bounds[:2] for polygon in polygons])
        highs = np.array([polygon.bounds[2:] for polygon in polygons])
        return (
            float(lows[:, 0].min()),
            float(lows[:, 1].min()),
            float(highs[:, 0].max()),
            float(highs[:, 1].max()),
        )

    def overlapping_conductor_pairs(self) -> list[tuple[str, str]]:
        """Conductor pairs whose bounding boxes overlap.

        A bounding-box test, so it over-reports: two trapezoids can have
        intersecting boxes without touching. It is a cheap screen for the specific
        blunder of placing two traces at the same coordinates, not a geometry
        engine.
        """
        overlapping: list[tuple[str, str]] = []
        for index, first in enumerate(self.conductors):
            for second in self.conductors[index + 1 :]:
                if first.polygon.overlaps_bounds(second.polygon):
                    overlapping.append((first.name, second.name))
        return overlapping

    def summary(self) -> str:
        x_min, y_min, x_max, y_max = self.bounds
        lines = [
            f"CrossSection {self.name!r}: {self.n_signals} signal conductor(s), "
            f"{len(self.reference_conductors)} reference, "
            f"{len(self.dielectrics)} dielectric region(s)",
            f"  extent: x {x_min * 1e3:.4f} to {x_max * 1e3:.4f} mm, "
            f"y {y_min * 1e3:.4f} to {y_max * 1e3:.4f} mm",
            "",
            f"  {'conductor':<16} {'role':<10} {'width':>10} {'height':>10} {'area':>12}",
            "  " + "-" * 62,
        ]
        for region in self.conductors:
            role = "reference" if region.is_reference else "signal"
            lines.append(
                f"  {region.name:<16} {role:<10} "
                f"{region.polygon.width * 1e6:>8.2f} um "
                f"{region.polygon.height * 1e6:>8.2f} um "
                f"{region.polygon.area * 1e12:>9.2f} um2"
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()
