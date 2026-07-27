"""Layer stackup description, cross-section geometry, and CAD import."""

from .geometry import (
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
from .importers.kicad import import_kicad_stackup
from .model import (
    DielectricLayer,
    Layer,
    LayerKind,
    MetalLayer,
    Stackup,
)
from .presets import (
    coplanar_waveguide,
    differential_pair,
    microstrip,
    stripline,
)

__all__ = [
    # model
    "DielectricLayer",
    "Layer",
    "LayerKind",
    "MetalLayer",
    "Stackup",
    # geometry
    "ConductorRegion",
    "CrossSection",
    "DielectricRegion",
    "Polygon",
    "etch_factor_to_undercut",
    "plate_trace",
    "rectangular_trace",
    "sidewall_angle_to_etch_factor",
    "trace_from_etch_factor",
    "trapezoidal_trace",
    # presets
    "coplanar_waveguide",
    "differential_pair",
    "microstrip",
    "stripline",
    # import
    "import_altium_stackup",
    "import_kicad_stackup",
]


def __getattr__(name: str):
    """Defer the Altium importer so ``olefile`` stays optional."""
    if name == "import_altium_stackup":
        from .importers.altium import import_altium_stackup

        return import_altium_stackup
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
