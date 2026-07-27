"""FastAPI application serving the field solver to the web visualizer.

Endpoints
---------

===================================  ==================================================
``GET  /api/health``                 Liveness plus the solver version.
``GET  /api/laminates``              The laminate library, with its caveats.
``GET  /api/dispersion``             Dk/Df versus frequency for one laminate.
``POST /api/stackup``                Import a stackup from a CAD file.
``POST /api/cross-section``          Assemble a cross-section and return polygons.
===================================  ==================================================

Run it with::

    uvicorn fieldsolver.api.server:app --reload

Design notes
------------
**Errors carry their explanation through.** The importers and geometry builders raise
``ValueError`` with messages written to be read by a person -- why an etch factor
consumed a trace, what layers a stackup actually has. Those messages are forwarded as
the HTTP detail rather than replaced with a generic failure, because the browser is
where a user will read them.

**Importer notes are payload, not logging.** A stackup imported from KiCad has no
roughness and no anisotropy, and one from Altium has no loss tangent at all. Those
facts travel with the geometry so the UI can put them in front of the user.
"""

from __future__ import annotations

import pathlib

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..materials.conductor import ANNEALED_COPPER, Conductor, ConductorStack
from ..materials.library import LAMINATES, laminate
from ..materials.roughness import Huray, SmoothConductor
from ..stackup.geometry import ConductorRegion, CrossSection, DielectricRegion, Polygon
from ..stackup.model import DielectricLayer, Stackup
from ..stackup.presets import (
    coplanar_waveguide,
    differential_pair,
    microstrip,
    stripline,
)
from .schemas import (
    ConductorOut,
    CrossSectionRequest,
    CrossSectionResponse,
    DielectricOut,
    DispersionResponse,
    LaminateOut,
    LayerOut,
    PolygonOut,
    StackupRequest,
    StackupResponse,
)

__all__ = ["app", "create_app"]

_STRUCTURES = {
    "microstrip": microstrip,
    "stripline": stripline,
    "differential_pair": differential_pair,
    "coplanar_waveguide": coplanar_waveguide,
}


# ================================================================================
# Serialisation helpers
# ================================================================================


def _polygon_out(polygon: Polygon) -> PolygonOut:
    centroid = polygon.centroid
    return PolygonOut(
        vertices=[(float(x), float(y)) for x, y in polygon.vertices],
        area=polygon.area,
        centroid=(float(centroid[0]), float(centroid[1])),
    )


def _face_widths(polygon: Polygon) -> tuple[float, float]:
    """``(bottom_width, top_width)`` of a trace, measured at its extreme faces.

    Reported separately so the visualizer can annotate the etch taper, which is the
    whole point of modelling a trapezoid.
    """
    vertices = polygon.vertices
    _, y_min, _, y_max = polygon.bounds
    at_bottom = vertices[np.isclose(vertices[:, 1], y_min)]
    at_top = vertices[np.isclose(vertices[:, 1], y_max)]
    bottom = float(np.ptp(at_bottom[:, 0])) if len(at_bottom) > 1 else 0.0
    top = float(np.ptp(at_top[:, 0])) if len(at_top) > 1 else 0.0
    return bottom, top


def _describe_conductor(conductor: Conductor | ConductorStack) -> str:
    if isinstance(conductor, ConductorStack):
        return conductor.summary()
    return conductor.name


def _conductor_out(region: ConductorRegion) -> ConductorOut:
    bottom, top = _face_widths(region.polygon)
    return ConductorOut(
        name=region.name,
        role="reference" if region.is_reference else "signal",
        polygon=_polygon_out(region.polygon),
        conductor=_describe_conductor(region.conductor),
        roughness=type(region.roughness).__name__,
        is_causal_roughness=bool(region.roughness.is_causal),
        bottom_width=bottom,
        top_width=top,
        thickness=region.polygon.height,
    )


def _dielectric_out(region: DielectricRegion, f_hz: float) -> DielectricOut:
    material = region.material
    return DielectricOut(
        name=region.name,
        polygon=_polygon_out(region.polygon),
        dk=float(material.through_thickness.dk(f_hz)),
        df=float(material.through_thickness.df(f_hz)),
        dk_in_plane=float(material.in_plane.dk(f_hz)),
        anisotropy_ratio=float(material.anisotropy_ratio(f_hz)),
    )


def _stackup_out(stackup: Stackup, f_hz: float) -> StackupResponse:
    bounds = stackup.layer_bounds()
    layers: list[LayerOut] = []
    for layer in stackup.layers:
        low, high = bounds[layer.name]
        if layer.is_metal:
            layers.append(
                LayerOut(
                    name=layer.name,
                    kind="copper",
                    is_metal=True,
                    thickness=layer.thickness,
                    y_bottom=low,
                    y_top=high,
                    material=_describe_conductor(layer.conductor),
                )
            )
        else:
            assert isinstance(layer, DielectricLayer)
            layers.append(
                LayerOut(
                    name=layer.name,
                    kind=layer.kind.value,
                    is_metal=False,
                    thickness=layer.thickness,
                    y_bottom=low,
                    y_top=high,
                    dk=float(layer.material.through_thickness.dk(f_hz)),
                    df=float(layer.material.through_thickness.df(f_hz)),
                )
            )

    return StackupResponse(
        name=stackup.name,
        total_thickness=stackup.total_thickness,
        copper_count=stackup.copper_count,
        layers=layers,
        notes=list(stackup.notes),
    )


def _load_stackup(path_text: str) -> Stackup:
    """Import a stackup, choosing the reader by file extension."""
    path = pathlib.Path(path_text)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"no such file: {path}")

    suffix = path.suffix.lower()
    try:
        if suffix == ".kicad_pcb":
            from ..stackup.importers.kicad import import_kicad_stackup

            return import_kicad_stackup(path)
        if suffix == ".pcbdoc":
            from ..stackup.importers.altium import import_altium_stackup

            return import_altium_stackup(path)
    except ImportError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except ValueError as exc:
        # These messages are written for a person to read; pass them through.
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    raise HTTPException(
        status_code=415,
        detail=(
            f"unsupported file type {suffix!r}; expected .kicad_pcb or .PcbDoc"
        ),
    )


# ================================================================================
# Application
# ================================================================================


def create_app(serve_frontend: bool = True) -> FastAPI:
    """Build the FastAPI application.

    Parameters
    ----------
    serve_frontend
        Mount the built SPA from ``web/dist`` at ``/`` when it exists. During
        frontend development the Vite dev server handles that instead, reaching the
        API across CORS.
    """
    app = FastAPI(
        title="fieldsolver",
        version=__version__,
        summary="First-principles PCB controlled-impedance field solver",
    )

    # The Vite dev server runs on a different origin during development.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    # ---------------------------------------------------------------------------

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/laminates", response_model=list[LaminateOut])
    def laminates() -> list[LaminateOut]:
        """The laminate library.

        Each entry carries its note, because every value is nominal for a mid-range
        construction and Dk varies by 5-10% with resin content.
        """
        return [
            LaminateOut(
                key=key,
                name=spec.name,
                dk=spec.dk,
                df=spec.df,
                f_hz=spec.f_hz,
                anisotropy_ratio=spec.anisotropy_ratio,
                note=spec.note,
            )
            for key, spec in sorted(LAMINATES.items())
        ]

    @app.get("/api/dispersion", response_model=DispersionResponse)
    def dispersion(
        key: str,
        f_min: float = 1e6,
        f_max: float = 1e11,
        points: int = 120,
    ) -> DispersionResponse:
        """Dk and Df versus frequency for one laminate.

        Feeds the material inspector, whose purpose is to make dispersion visible:
        a constant-Dk model would render as two flat lines.
        """
        if f_min <= 0 or f_max <= f_min:
            raise HTTPException(
                status_code=422, detail=f"need 0 < f_min < f_max, got {f_min} and {f_max}"
            )
        if not 2 <= points <= 2000:
            raise HTTPException(status_code=422, detail="points must lie in [2, 2000]")

        try:
            material = laminate(key)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc).strip('"')) from exc

        frequencies = np.logspace(np.log10(f_min), np.log10(f_max), points)
        return DispersionResponse(
            name=LAMINATES[
                next(k for k in LAMINATES if k.lower() == key.lower())
            ].name
            if any(k.lower() == key.lower() for k in LAMINATES)
            else key,
            frequencies=[float(f) for f in frequencies],
            dk=[float(v) for v in material.through_thickness.dk(frequencies)],
            df=[float(v) for v in material.through_thickness.df(frequencies)],
            dk_in_plane=[float(v) for v in material.in_plane.dk(frequencies)],
            is_causal=bool(material.through_thickness.is_causal),
        )

    @app.post("/api/stackup", response_model=StackupResponse)
    def read_stackup(request: StackupRequest) -> StackupResponse:
        """Import a stackup from a KiCad or Altium file."""
        return _stackup_out(_load_stackup(request.path), f_hz=1e9)

    @app.post("/api/cross-section", response_model=CrossSectionResponse)
    def build_cross_section(request: CrossSectionRequest) -> CrossSectionResponse:
        """Assemble a cross-section and return its geometry as polygons."""
        stackup = _load_stackup(request.path)
        builder = _STRUCTURES[request.structure]

        kwargs: dict[str, object] = {
            "signal_layer": request.signal_layer,
            "width": request.width,
            "etch_factor": request.etch_factor
            if request.etch_factor is not None
            else float("inf"),
            "roughness": Huray.cannonball(request.roughness_sphere_radius)
            if request.roughness_sphere_radius is not None
            else SmoothConductor(),
            "domain_width": request.domain_width,
        }

        if request.structure != "stripline":
            kwargs["plating_thickness"] = request.plating_thickness
            kwargs["solder_mask"] = request.solder_mask

        if request.structure == "differential_pair":
            if request.spacing is None:
                raise HTTPException(
                    status_code=422, detail="differential_pair requires 'spacing'"
                )
            kwargs["spacing"] = request.spacing

        if request.structure == "coplanar_waveguide":
            if request.gap is None:
                raise HTTPException(
                    status_code=422, detail="coplanar_waveguide requires 'gap'"
                )
            kwargs["gap"] = request.gap

        try:
            section: CrossSection = builder(stackup, **kwargs)  # type: ignore[arg-type]
        except KeyError as exc:
            raise HTTPException(status_code=422, detail=str(exc).strip('"')) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        warnings: list[str] = []
        if request.etch_factor is None:
            warnings.append(
                "No etch factor given, so the trace is rectangular. Real etched "
                "copper is trapezoidal; at an etch factor of 2.5 a 5 mil / 1 oz "
                "trace loses about 11% of its cross-section."
            )
        if request.roughness_sphere_radius is None:
            warnings.append(
                "Copper modelled as smooth. Roughness dominates conductor loss "
                "above roughly 5 GHz."
            )
        overlapping = section.overlapping_conductor_pairs()
        signal_names = {region.name for region in section.signal_conductors}
        signal_overlaps = [
            pair for pair in overlapping if pair[0] in signal_names and pair[1] in signal_names
        ]
        if signal_overlaps:
            warnings.append(
                f"signal conductors overlap in x and y: {signal_overlaps}"
            )

        return CrossSectionResponse(
            name=section.name,
            structure=request.structure,
            frequency=request.frequency,
            n_signals=section.n_signals,
            bounds=section.bounds,
            conductors=[_conductor_out(region) for region in section.conductors],
            dielectrics=[
                _dielectric_out(region, request.frequency) for region in section.dielectrics
            ],
            stackup=_stackup_out(stackup, request.frequency),
            warnings=warnings,
        )

    # ---------------------------------------------------------------------------

    if serve_frontend:
        dist = pathlib.Path(__file__).resolve().parents[3] / "web" / "dist"
        if dist.is_dir():
            app.mount("/", StaticFiles(directory=str(dist), html=True), name="frontend")

    return app


app = create_app()
