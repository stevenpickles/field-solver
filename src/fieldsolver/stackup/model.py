"""Layer stackup: the vertical description of a board.

A :class:`Stackup` is an ordered list of metal and dielectric layers running from the
top of the board to the bottom. Its job is to turn that list into **absolute vertical
coordinates**, which is what the cross-section geometry and the mesher need.

Coordinate convention
---------------------
``y`` increases **upward**, with ``y = 0`` at the bottom face of the lowest layer.
This matches the solver's cross-section frame, in which ``x`` runs across the trace
width, ``y`` runs through the stackup, and ``z`` is the propagation direction along
the trace. See :mod:`fieldsolver.materials.anisotropy` for why the board normal being
``y`` rather than ``z`` matters when permittivity is a tensor.

Layers are stored top-first because that is the order every CAD tool and every
fabrication drawing presents them in, and reversing it during import would make the
imported data harder to check against the source. The coordinate computation handles
the flip.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

from ..materials.anisotropy import UniaxialDielectric
from ..materials.conductor import ANNEALED_COPPER, Conductor, ConductorStack
from ..materials.roughness import RoughnessModel, SmoothConductor

__all__ = [
    "DielectricLayer",
    "Layer",
    "LayerKind",
    "MetalLayer",
    "Stackup",
]


class LayerKind(enum.Enum):
    """What a dielectric layer physically is.

    The distinction is not cosmetic. Core is cured before lamination and holds its
    thickness; prepreg flows during pressing, so its final thickness and resin
    content depend on the copper distribution around it. Solder mask sits on the
    outside and loads only the fringing field of an outer-layer trace.
    """

    CORE = "core"
    PREPREG = "prepreg"
    SOLDER_MASK = "soldermask"
    COVERLAY = "coverlay"
    OTHER = "other"


@dataclass(frozen=True)
class MetalLayer:
    """A copper layer.

    Parameters
    ----------
    name
        Layer name, e.g. ``"F.Cu"``. Preserved from the source file so imported
        stackups can be checked against the original.
    thickness
        Finished copper thickness [m]. For outer layers this should include plating,
        not just base foil -- see :attr:`plating` for the surface finish, which is a
        separate thing.
    conductor
        Bulk conductor, or a :class:`~fieldsolver.materials.conductor.ConductorStack`
        when a surface finish such as ENIG is present.
    roughness_top, roughness_bottom
        Roughness models for the two faces. They differ in reality: the drum side of
        rolled foil is comparatively smooth while the matte side is deliberately
        roughened for adhesion, and the difference in loss is measurable.
    """

    name: str
    thickness: float
    conductor: Conductor | ConductorStack = ANNEALED_COPPER
    roughness_top: RoughnessModel = field(default_factory=SmoothConductor)
    roughness_bottom: RoughnessModel = field(default_factory=SmoothConductor)

    is_metal = True

    def __post_init__(self) -> None:
        if self.thickness <= 0.0:
            raise ValueError(
                f"metal layer {self.name!r} must have positive thickness, "
                f"got {self.thickness}"
            )


@dataclass(frozen=True)
class DielectricLayer:
    """A dielectric layer: core, prepreg, solder mask or coverlay.

    Parameters
    ----------
    name
        Layer name from the source file.
    thickness
        Thickness [m].
    material
        Permittivity model. Always a
        :class:`~fieldsolver.materials.anisotropy.UniaxialDielectric` so that
        anisotropic and isotropic materials share one code path; wrap an isotropic
        model with :meth:`UniaxialDielectric.isotropic`.
    kind
        What the layer is; see :class:`LayerKind`.
    """

    name: str
    thickness: float
    material: UniaxialDielectric
    kind: LayerKind = LayerKind.OTHER

    is_metal = False

    def __post_init__(self) -> None:
        if self.thickness <= 0.0:
            raise ValueError(
                f"dielectric layer {self.name!r} must have positive thickness, "
                f"got {self.thickness}"
            )
        if not isinstance(self.material, UniaxialDielectric):
            raise TypeError(
                f"dielectric layer {self.name!r} needs a UniaxialDielectric; wrap an "
                f"isotropic model with UniaxialDielectric.isotropic(model)"
            )


Layer = MetalLayer | DielectricLayer


@dataclass(frozen=True)
class Stackup:
    """An ordered board stackup, top layer first.

    Parameters
    ----------
    layers
        Metal and dielectric layers, **top first**.
    name
        Identifier for reports.
    notes
        Free-text remarks accumulated during import -- missing loss tangents,
        assumed defaults, and anything else a user should know before trusting the
        result. Import populates this rather than emitting warnings that get lost.
    """

    layers: tuple[Layer, ...]
    name: str = ""
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.layers:
            raise ValueError("a stackup needs at least one layer")

        # Layer names key the coordinate lookup, so duplicates would silently make
        # two layers share one position. That is not hypothetical: a board with
        # solder resist on both faces naturally wants to call both of them
        # "Solder Resist", and the second would inherit the first's coordinates.
        names = [layer.name for layer in self.layers]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(
                f"layer names must be unique, because they index vertical position, "
                f"but {duplicates} appear more than once. Distinguish them, for "
                f"example as 'Top Solder Resist' and 'Bottom Solder Resist'."
            )

    # ----------------------------------------------------------------------------

    @property
    def total_thickness(self) -> float:
        """Overall board thickness [m], including solder mask."""
        return sum(layer.thickness for layer in self.layers)

    @property
    def metal_layers(self) -> tuple[MetalLayer, ...]:
        return tuple(layer for layer in self.layers if layer.is_metal)

    @property
    def dielectric_layers(self) -> tuple[DielectricLayer, ...]:
        return tuple(layer for layer in self.layers if not layer.is_metal)

    @property
    def copper_count(self) -> int:
        """Number of copper layers -- the "N" in "N-layer board"."""
        return len(self.metal_layers)

    # ----------------------------------------------------------------------------

    def layer_bounds(self) -> dict[str, tuple[float, float]]:
        """Absolute ``(y_bottom, y_top)`` for every layer, keyed by name.

        ``y`` increases upward from zero at the bottom face of the lowest layer, so
        the topmost layer's ``y_top`` equals :attr:`total_thickness`.
        """
        bounds: dict[str, tuple[float, float]] = {}
        # Walk bottom-up so the running coordinate increases, then the dictionary
        # still reads top-first because insertion order is restored below.
        y = 0.0
        for layer in reversed(self.layers):
            bounds[layer.name] = (y, y + layer.thickness)
            y += layer.thickness
        return {layer.name: bounds[layer.name] for layer in self.layers}

    def layer_by_name(self, name: str) -> Layer:
        for layer in self.layers:
            if layer.name == name:
                return layer
        available = ", ".join(layer.name for layer in self.layers)
        raise KeyError(f"no layer named {name!r}; stackup has: {available}")

    def bounds_of(self, name: str) -> tuple[float, float]:
        """``(y_bottom, y_top)`` of one layer [m]."""
        try:
            return self.layer_bounds()[name]
        except KeyError:
            self.layer_by_name(name)  # raises with a helpful message
            raise

    def centre_of(self, name: str) -> float:
        """Vertical centre [m] of a layer."""
        low, high = self.bounds_of(name)
        return 0.5 * (low + high)

    # ----------------------------------------------------------------------------

    def dielectric_between(self, lower_metal: str, upper_metal: str) -> tuple[DielectricLayer, ...]:
        """Dielectric layers lying between two metal layers.

        Used to work out what a stripline actually sits in when the gap is made of
        several plies with different materials.
        """
        names = [layer.name for layer in self.layers]
        try:
            first, second = names.index(upper_metal), names.index(lower_metal)
        except ValueError as exc:
            raise KeyError(str(exc)) from None
        if first > second:
            first, second = second, first
        return tuple(
            layer
            for layer in self.layers[first + 1 : second]
            if not layer.is_metal
        )

    def separation(self, lower_metal: str, upper_metal: str) -> float:
        """Dielectric thickness [m] between two metal layers, facing surface to surface."""
        return sum(layer.thickness for layer in self.dielectric_between(lower_metal, upper_metal))

    # ----------------------------------------------------------------------------

    def summary(self) -> str:
        """Fixed-width rendering of the stackup, top first, with absolute positions."""
        bounds = self.layer_bounds()
        header = (
            f"Stackup {self.name!r}: {self.copper_count} copper layers, "
            f"{self.total_thickness * 1e3:.4f} mm total"
        )
        lines = [
            header,
            "",
            f"  {'layer':<16} {'kind':<10} {'thickness':>11} {'y_bottom':>10} {'y_top':>10}",
            "  " + "-" * 61,
        ]
        for layer in self.layers:
            low, high = bounds[layer.name]
            kind = "copper" if layer.is_metal else layer.kind.value
            lines.append(
                f"  {layer.name:<16} {kind:<10} "
                f"{layer.thickness * 1e3:>9.4f} mm "
                f"{low * 1e3:>8.4f} mm {high * 1e3:>8.4f} mm"
            )
        if self.notes:
            lines.append("")
            lines.append("  Notes:")
            lines.extend(f"    - {note}" for note in self.notes)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()
