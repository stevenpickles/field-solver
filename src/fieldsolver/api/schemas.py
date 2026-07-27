"""Pydantic schemas for the visualizer API.

**Everything is SI.** Lengths in metres, frequencies in hertz. The browser formats for
display; it never converts on the way in. Unit conversion at a serialisation boundary
is how a solver silently becomes wrong by a factor of 25.4.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

__all__ = [
    "CrossSectionRequest",
    "CrossSectionResponse",
    "ConductorOut",
    "DielectricOut",
    "DispersionResponse",
    "LaminateOut",
    "LayerOut",
    "PolygonOut",
    "StackupRequest",
    "StackupResponse",
]


class PolygonOut(BaseModel):
    """A closed polygon, counter-clockwise, first vertex not repeated."""

    vertices: list[tuple[float, float]] = Field(description="(x, y) pairs in metres")
    area: float = Field(description="Enclosed area [m^2]")
    centroid: tuple[float, float]


class ConductorOut(BaseModel):
    name: str
    role: Literal["signal", "reference"]
    polygon: PolygonOut
    conductor: str = Field(description="Metal or plating stack, human readable")
    roughness: str = Field(description="Roughness model, human readable")
    is_causal_roughness: bool
    top_width: float = Field(description="Width at the upper face [m]")
    bottom_width: float = Field(description="Width at the lower face [m]")
    thickness: float


class DielectricOut(BaseModel):
    name: str
    polygon: PolygonOut
    dk: float = Field(description="Through-thickness Dk at the reference frequency")
    df: float = Field(description="Through-thickness Df at the reference frequency")
    dk_in_plane: float
    anisotropy_ratio: float


class LayerOut(BaseModel):
    name: str
    kind: str = Field(description="'copper', 'core', 'prepreg', 'soldermask', ...")
    is_metal: bool
    thickness: float
    y_bottom: float
    y_top: float
    dk: float | None = None
    df: float | None = None
    material: str | None = None


class StackupResponse(BaseModel):
    name: str
    total_thickness: float
    copper_count: int
    layers: list[LayerOut]
    notes: list[str] = Field(
        description=(
            "What the source file could not supply -- missing loss tangents, assumed "
            "anisotropy, smooth copper. Rendered prominently, not logged: these are "
            "the reasons a result may be wrong."
        )
    )


class StackupRequest(BaseModel):
    path: str = Field(description="Path to a .kicad_pcb or Altium .PcbDoc file")


class CrossSectionRequest(BaseModel):
    """Everything needed to assemble a cross-section from a stackup."""

    path: str = Field(description="Path to a .kicad_pcb or Altium .PcbDoc file")
    structure: Literal["microstrip", "stripline", "differential_pair", "coplanar_waveguide"]
    signal_layer: str
    width: float = Field(gt=0.0, description="Trace width [m], at the wider face")
    spacing: float | None = Field(
        default=None, gt=0.0, description="Edge-to-edge gap [m], differential pair only"
    )
    gap: float | None = Field(
        default=None, gt=0.0, description="Trace-to-coplanar-ground gap [m], CPWG only"
    )
    etch_factor: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "IPC etch factor: thickness / undercut per side. Larger means straighter "
            "sidewalls; ~2.5 is typical. Omit for a rectangular trace."
        ),
    )
    plating_thickness: float = Field(
        default=0.0, ge=0.0, description="Plated copper on top and sides [m]"
    )
    roughness_sphere_radius: float | None = Field(
        default=None,
        gt=0.0,
        description="Cannonball-Huray sphere radius [m]. Omit for smooth copper.",
    )
    solder_mask: bool = True
    domain_width: float | None = Field(default=None, gt=0.0)
    frequency: float = Field(
        default=1e9, gt=0.0, description="Frequency [Hz] at which material values are reported"
    )


class CrossSectionResponse(BaseModel):
    name: str
    structure: str
    frequency: float
    n_signals: int
    bounds: tuple[float, float, float, float] = Field(
        description="(x_min, y_min, x_max, y_max) in metres"
    )
    conductors: list[ConductorOut]
    dielectrics: list[DielectricOut]
    stackup: StackupResponse
    warnings: list[str] = Field(default_factory=list)


class LaminateOut(BaseModel):
    key: str
    name: str
    dk: float
    df: float
    f_hz: float
    anisotropy_ratio: float
    note: str


class DispersionResponse(BaseModel):
    """Dk and Df versus frequency, for the material inspector.

    Exists so the visualizer can *show* that the models are dispersive rather than
    asserting it -- a constant-Dk tool would draw two flat lines here.
    """

    name: str
    frequencies: list[float]
    dk: list[float]
    df: list[float]
    dk_in_plane: list[float]
    is_causal: bool
