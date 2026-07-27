"""Standard controlled-impedance structures built from a :class:`Stackup`.

These assemble the cross-sections that account for essentially all controlled-
impedance work: microstrip (bare or solder-mask coated), stripline (symmetric or
asymmetric), edge-coupled differential pairs of either, and coplanar waveguide with
a ground below.

Each returns a :class:`~fieldsolver.stackup.geometry.CrossSection` with real
geometry -- trapezoidal traces from the etch factor, conformal solder mask, the
actual dielectric layers from the stackup rather than one averaged Dk.

Domain truncation
-----------------
An open structure such as microstrip has no natural outer boundary. Two separate
truncations are therefore made, and **both** are measured rather than assumed:

``domain_width``
    Lateral extent of the reference plane and the dielectric slabs. See
    :data:`DEFAULT_DOMAIN_FACTOR`.

``air_height``
    How far the air above the structure is carried before the finite-element
    solver's natural boundary closes the domain. See :data:`DEFAULT_AIR_FACTOR`.

Both defaults were chosen from the sweeps in ``tests/convergence/test_truncation.py``,
which re-run on every commit and fail if either knob is no longer far enough out.

The boundary-element solver avoids the issue entirely for the open region, which is
precisely why the project carries two independent electrostatic engines.
"""

from __future__ import annotations

import math

import numpy as np

from ..materials.anisotropy import UniaxialDielectric
from ..materials.dielectric import ConstantDielectric
from ..materials.roughness import RoughnessModel, SmoothConductor
from .geometry import (
    ConductorRegion,
    CrossSection,
    DielectricRegion,
    Polygon,
    plate_trace,
    trace_from_etch_factor,
)
from .model import DielectricLayer, LayerKind, MetalLayer, Stackup

__all__ = [
    "AIR",
    "DEFAULT_AIR_FACTOR",
    "DEFAULT_DOMAIN_FACTOR",
    "coplanar_waveguide",
    "differential_pair",
    "microstrip",
    "stripline",
]

#: Domain half-width defaults to this multiple of the signal-to-reference spacing.
#: Fringing fields of a microstrip are negligible by roughly ten substrate heights;
#: twenty gives comfortable margin without an extravagant mesh. Measured on a 5 mil
#: microstrip over 200 um of FR-4: widening from 20 to 40 heights moves C by 0.16%,
#: and from 40 to 80 by less than the 0.1% mesh noise of the sweep itself.
DEFAULT_DOMAIN_FACTOR = 20.0

#: Air above an open structure, as a multiple of the signal-to-reference spacing.
#:
#: This one is not a comfort margin -- it is load-bearing. The finite-element domain
#: ends in a natural (Neumann) boundary, which behaves as a magnetic wall: it mirrors
#: the structure and suppresses the upward fringing field. Put it too close and the
#: extracted capacitance is badly, silently low. Measured on a 5 mil microstrip over
#: 200 um of FR-4, against a converged 76.43 pF/m:
#:
#: ============  ============  ==========
#: air / height  C [pF/m]      error
#: ============  ============  ==========
#: 0 (none)      68.64         **-10.2%**
#: 1             74.51         -2.5%
#: 2             75.69         -0.97%
#: 4             76.24         -0.25%
#: 8             76.39         -0.06%
#: 16            76.41         -0.02%
#: ============  ============  ==========
#:
#: Eight is where the error drops below the sweep's own mesh noise of about 0.1%, at
#: three and a half times the element count of no air at all. Sixteen buys nothing
#: measurable for twice as many elements again. A grounded CPW converges sooner still
#: -- 0.008% between 8 and 16 -- because its coplanar grounds capture the field that
#: a bare microstrip throws upward.
#:
#: The table above is the *filled* solve. The vacuum solve behind ``L = mu0 eps0
#: C0^-1`` is three to four times more sensitive, because setting every permittivity
#: to 1 removes the substrate that was holding the field down and more of it reaches
#: the lid. Going from four heights of air to eight moves C by 0.19% and C0 by 0.69%.
#: Eight satisfies both; anything less has to be justified against C0, not C, or it
#: biases L high and takes Z0 and eps_eff with it.
DEFAULT_AIR_FACTOR = 8.0

#: Free space above an open structure. Declared as a real region rather than left to
#: the mesher's background so that its extent is an explicit, sweepable number.
AIR = UniaxialDielectric.isotropic(ConstantDielectric(1.0, 0.0))


# ================================================================================
# Shared construction
# ================================================================================


def _metal_names(stackup: Stackup) -> list[str]:
    return [layer.name for layer in stackup.layers if layer.is_metal]


def _adjacent_reference_layers(
    stackup: Stackup, signal_layer: str
) -> tuple[str | None, str | None]:
    """Nearest metal layers below and above the signal layer, by name."""
    metals = _metal_names(stackup)
    if signal_layer not in metals:
        raise KeyError(
            f"{signal_layer!r} is not a metal layer; this stackup has: {', '.join(metals)}"
        )
    index = metals.index(signal_layer)
    # Layers run top-first, so the *next* entry is physically below.
    above = metals[index - 1] if index > 0 else None
    below = metals[index + 1] if index + 1 < len(metals) else None
    return below, above


def _reference_spacing(stackup: Stackup, signal_layer: str, fallback: float) -> float:
    """Dielectric thickness [m] to the furthest adjacent reference plane.

    The scale that sets how far the field reaches, and therefore the yardstick for
    both truncations. ``fallback`` covers a signal layer with no reference at all.
    """
    below, above = _adjacent_reference_layers(stackup, signal_layer)
    spacings = [
        stackup.separation(reference, signal_layer)
        for reference in (below, above)
        if reference is not None
    ]
    return max(spacings) if spacings else fallback


def _default_domain_width(stackup: Stackup, signal_layer: str, trace_span: float) -> float:
    height = _reference_spacing(stackup, signal_layer, trace_span)
    return max(DEFAULT_DOMAIN_FACTOR * height, 4.0 * trace_span)


def _plane(layer: MetalLayer, y_bottom: float, domain_width: float, name: str) -> ConductorRegion:
    """A reference plane as a wide rectangle spanning the domain."""
    half = domain_width / 2.0
    polygon = Polygon(
        np.array(
            [
                [-half, y_bottom],
                [half, y_bottom],
                [half, y_bottom + layer.thickness],
                [-half, y_bottom + layer.thickness],
            ]
        )
    )
    return ConductorRegion(
        polygon=polygon, name=name, conductor=layer.conductor, is_reference=True
    )


def _layer_fill_material(stackup: Stackup, metal_layer: str) -> DielectricLayer | None:
    """The dielectric that fills the etched gaps on a metal layer.

    Prepreg is preferred over core, because that is what physically happens: core is
    already cured and rigid when the stack is pressed, while prepreg is the ply that
    melts and flows into the spaces where copper has been etched away. When a metal
    layer has prepreg on one side and core on the other, the prepreg is what fills it.
    """
    names = [layer.name for layer in stackup.layers]
    try:
        index = names.index(metal_layer)
    except ValueError:
        return None

    neighbours = [
        stackup.layers[position]
        for position in (index - 1, index + 1)
        if 0 <= position < len(stackup.layers) and not stackup.layers[position].is_metal
    ]
    candidates = [
        layer for layer in neighbours if layer.kind is not LayerKind.SOLDER_MASK
    ]
    if not candidates:
        return None

    for layer in candidates:
        if layer.kind is LayerKind.PREPREG:
            return layer
    return candidates[0]


def _dielectric_slab(
    layer: DielectricLayer, y_bottom: float, domain_width: float
) -> DielectricRegion:
    half = domain_width / 2.0
    polygon = Polygon(
        np.array(
            [
                [-half, y_bottom],
                [half, y_bottom],
                [half, y_bottom + layer.thickness],
                [-half, y_bottom + layer.thickness],
            ]
        )
    )
    return DielectricRegion(polygon=polygon, material=layer.material, name=layer.name)


def _conformal_mask(
    traces: list[Polygon],
    substrate_top: float,
    mask_over_substrate: float,
    mask_over_trace: float,
    domain_width: float,
) -> Polygon:
    """Outline of solder mask coating the substrate and conformally covering traces.

    Liquid photoimageable mask does not lie flat over a trace -- it drapes, thinning
    over the peak and pooling beside it. The usual parameterisation, and the one used
    here, gives its thickness over the bare substrate and over the trace top
    separately, since fabricators quote and control those independently.

    The outline is constructed explicitly rather than by polygon boolean operations:
    it runs left to right along the substrate and over each trace profile, then back
    right to left along the offset outer surface. That keeps the module free of a
    geometry kernel, at the cost of assuming the traces are separated by at least
    twice the mask thickness -- which is checked.
    """
    half = domain_width / 2.0
    ordered = sorted(traces, key=lambda polygon: polygon.bounds[0])

    lower: list[list[float]] = [[-half, substrate_top]]
    upper: list[list[float]] = []

    for trace in ordered:
        x_min, y_min, x_max, y_max = trace.bounds
        at_bottom = trace.vertices[np.isclose(trace.vertices[:, 1], y_min)]
        at_top = trace.vertices[np.isclose(trace.vertices[:, 1], y_max)]
        left_bottom, right_bottom = float(at_bottom[:, 0].min()), float(at_bottom[:, 0].max())
        left_top, right_top = float(at_top[:, 0].min()), float(at_top[:, 0].max())

        # Inner boundary: up one sidewall, across the top, down the other.
        lower.extend(
            [
                [left_bottom, substrate_top],
                [left_top, y_max],
                [right_top, y_max],
                [right_bottom, substrate_top],
            ]
        )
        # Outer boundary, built left to right and reversed at the end.
        upper.extend(
            [
                [left_bottom - mask_over_trace, substrate_top + mask_over_substrate],
                [left_top - mask_over_trace, y_max + mask_over_trace],
                [right_top + mask_over_trace, y_max + mask_over_trace],
                [right_bottom + mask_over_trace, substrate_top + mask_over_substrate],
            ]
        )

    lower.append([half, substrate_top])
    upper = [[-half, substrate_top + mask_over_substrate]] + upper
    upper.append([half, substrate_top + mask_over_substrate])

    # Guard the assumption that neighbouring coatings do not intersect.
    outer_x = [point[0] for point in upper]
    if any(second < first for first, second in zip(outer_x, outer_x[1:])):
        raise ValueError(
            "solder-mask coatings of adjacent traces overlap: the gap between traces "
            "is smaller than twice the mask thickness. Reduce mask_over_trace or "
            "model the gap as filled."
        )

    return Polygon(np.array(lower + upper[::-1]))


def _assemble(
    stackup: Stackup,
    signal_layer: str,
    trace_specs: list[tuple[float, float]],
    reference_below: str | None,
    reference_above: str | None,
    etch_factor: float,
    plating_thickness: float,
    roughness: RoughnessModel,
    domain_width: float | None,
    air_height: float | None,
    solder_mask: bool,
    coplanar_gap: float | None,
    name: str,
) -> CrossSection:
    """Build a cross-section from a stackup and a list of ``(x_centre, width)`` traces."""
    signal = stackup.layer_by_name(signal_layer)
    if not signal.is_metal:
        raise ValueError(f"{signal_layer!r} is a dielectric layer, not a metal layer")

    bounds = stackup.layer_bounds()
    y_signal = bounds[signal_layer][0]

    span = max(abs(x) + width for x, width in trace_specs) * 2.0
    if domain_width is None:
        domain_width = _default_domain_width(stackup, signal_layer, span)
    if domain_width <= span:
        raise ValueError(
            f"domain_width {domain_width * 1e3:.4f} mm does not enclose the "
            f"{span * 1e3:.4f} mm of conductors"
        )

    conductors: list[ConductorRegion] = []
    dielectrics: list[DielectricRegion] = []
    traces: list[Polygon] = []

    for index, (x_centre, width) in enumerate(trace_specs):
        trace = trace_from_etch_factor(
            width=width,
            thickness=signal.thickness,
            etch_factor=etch_factor,
            x_centre=x_centre,
            y_bottom=y_signal,
        )
        if plating_thickness:
            trace = plate_trace(trace, plating_thickness)
        traces.append(trace)
        conductors.append(
            ConductorRegion(
                polygon=trace,
                name=f"signal{index + 1}" if len(trace_specs) > 1 else "signal",
                conductor=signal.conductor,
                roughness=roughness,
            )
        )

    # Coplanar grounds on the same layer, if requested.
    if coplanar_gap is not None:
        outer = max(trace.bounds[2] for trace in traces)
        half = domain_width / 2.0
        for sign, label in ((-1.0, "coplanar_left"), (1.0, "coplanar_right")):
            inner_edge = sign * (outer + coplanar_gap)
            outer_edge = sign * half
            x0, x1 = sorted((inner_edge, outer_edge))
            polygon = Polygon(
                np.array(
                    [
                        [x0, y_signal],
                        [x1, y_signal],
                        [x1, y_signal + signal.thickness],
                        [x0, y_signal + signal.thickness],
                    ]
                )
            )
            conductors.append(
                ConductorRegion(
                    polygon=polygon,
                    name=label,
                    conductor=signal.conductor,
                    roughness=roughness,
                    is_reference=True,
                )
            )

    # Reference planes.
    for reference in (reference_below, reference_above):
        if reference is None:
            continue
        layer = stackup.layer_by_name(reference)
        conductors.append(
            _plane(layer, bounds[reference][0], domain_width, reference)
        )

    # Dielectric layers spanning the vertical extent of interest.
    lowest = bounds[reference_below][0] if reference_below else y_signal
    highest = (
        bounds[reference_above][1]
        if reference_above
        else bounds[signal_layer][1]
    )
    for layer in stackup.layers:
        if layer.is_metal:
            continue
        low, high = bounds[layer.name]
        if layer.kind is LayerKind.SOLDER_MASK:
            continue
        if high <= lowest or low >= highest:
            continue
        dielectrics.append(_dielectric_slab(layer, low, domain_width))

    # Fill the signal layer's own band with dielectric, everywhere the copper is not.
    #
    # Etching removes copper; it does not leave a void. During lamination the prepreg
    # flows into the gaps, so the space beside a trace on a *buried* layer is resin,
    # not air. Modelling it as air is a large error and one that hides well: on an
    # 8-layer board it left 6.3% of the cross-section as air, sitting exactly where
    # the field is strongest, and dropped the extracted eps_eff of a stripline from
    # 4.26 to 3.78 -- an 11% impedance error in the optimistic direction.
    #
    # An outer layer is the opposite case and gets no resin: nothing is pressed
    # against it from above, so the space beside the trace is solder mask as far as
    # the mask drapes and free space above that. Filling it with prepreg would be the
    # same error with the sign reversed.
    #
    # The slab spans the whole width; the conductors on this layer are cut out of it
    # by the mesher's geometry kernel, and region classification takes the smallest
    # containing region, so the copper stays copper.
    is_open_above = reference_above is None
    fill = None if is_open_above else _layer_fill_material(stackup, signal_layer)
    if fill is not None:
        low, high = bounds[signal_layer]
        half = domain_width / 2.0
        polygon = Polygon(
            np.array([[-half, low], [half, low], [half, high], [-half, high]])
        )
        dielectrics.append(
            DielectricRegion(polygon=polygon, material=fill.material, name=f"{fill.name} (fill)")
        )

    # Conformal solder mask over an outer-layer structure.
    if solder_mask and is_open_above:
        mask_layers = [
            layer
            for layer in stackup.dielectric_layers
            if layer.kind is LayerKind.SOLDER_MASK
        ]
        if mask_layers:
            mask = mask_layers[0]
            outline = _conformal_mask(
                traces=traces,
                substrate_top=y_signal,
                mask_over_substrate=mask.thickness,
                mask_over_trace=mask.thickness,
                domain_width=domain_width,
            )
            dielectrics.append(
                DielectricRegion(polygon=outline, material=mask.material, name=mask.name)
            )

    # Free space above an open structure.
    #
    # Declared explicitly rather than left to the mesher's background, for two
    # reasons. It fixes the domain height at a stated number instead of whatever the
    # bounding box happened to be -- and that number matters: the natural boundary is
    # a magnetic wall, so a lid sitting on the solder mask suppresses the upward
    # fringing field and takes 9.6% off the extracted capacitance. It also carries
    # the right material into the etched gaps beside an outer-layer trace, which the
    # resin fill above deliberately leaves alone.
    if is_open_above:
        if air_height is None:
            air_height = DEFAULT_AIR_FACTOR * _reference_spacing(
                stackup, signal_layer, signal.thickness
            )
        if air_height <= 0.0:
            raise ValueError(
                f"air_height must be positive for an open structure, got {air_height}. "
                f"Truncating the air at the top of the copper turns the natural "
                f"boundary into a lid a few tens of microns above the trace."
            )
        half = domain_width / 2.0
        top = max(region.polygon.bounds[3] for region in conductors + dielectrics)
        base = bounds[signal_layer][0]
        dielectrics.append(
            DielectricRegion(
                polygon=Polygon(
                    np.array(
                        [
                            [-half, base],
                            [half, base],
                            [half, top + air_height],
                            [-half, top + air_height],
                        ]
                    )
                ),
                material=AIR,
                name="air",
            )
        )

    return CrossSection(
        conductors=tuple(conductors),
        dielectrics=tuple(dielectrics),
        name=name,
    )


# ================================================================================
# Public presets
# ================================================================================


def microstrip(
    stackup: Stackup,
    signal_layer: str,
    width: float,
    reference_layer: str | None = None,
    etch_factor: float = math.inf,
    plating_thickness: float = 0.0,
    roughness: RoughnessModel | None = None,
    domain_width: float | None = None,
    air_height: float | None = None,
    solder_mask: bool = True,
    name: str = "microstrip",
) -> CrossSection:
    """A single trace on an outer layer over one reference plane.

    Parameters
    ----------
    stackup
        The board stackup.
    signal_layer
        Metal layer carrying the trace, normally ``"F.Cu"`` or ``"B.Cu"``.
    width
        Trace width [m], taken at the dielectric interface (the wider face).
    reference_layer
        Reference plane. Defaults to the nearest metal layer below.
    etch_factor
        IPC etch factor; defaults to infinity, giving a rectangular trace. Supply a
        realistic value -- around 2.5 -- to model the actual trapezoid.
    plating_thickness
        Electroplated copper added to the top and sides [m]. Outer layers commonly
        gain 25-45 um, which nearly doubles a 1 oz conductor.
    roughness
        Roughness model for the trace surfaces; smooth if omitted.
    domain_width
        Truncation width [m]. Chosen automatically if omitted; see the module note.
    air_height
        Height of free space carried above the structure [m]. Chosen automatically
        from :data:`DEFAULT_AIR_FACTOR` if omitted. Do not shrink it without
        re-running the truncation sweep -- an under-tall air region is the one
        truncation error here that is large enough to matter and quiet enough to miss.
    solder_mask
        Include a conformal solder-mask coating if the stackup defines one. Mask
        loads the fringing field and typically lowers Z0 by a couple of ohms, so
        leaving it out is not conservative.
    """
    below, _above = _adjacent_reference_layers(stackup, signal_layer)
    reference = reference_layer if reference_layer is not None else below
    if reference is None:
        raise ValueError(
            f"no reference plane below {signal_layer!r}; a microstrip needs one. "
            f"Pass reference_layer explicitly if the stackup ordering is unusual."
        )

    return _assemble(
        stackup=stackup,
        signal_layer=signal_layer,
        trace_specs=[(0.0, width)],
        reference_below=reference,
        reference_above=None,
        etch_factor=etch_factor,
        plating_thickness=plating_thickness,
        roughness=roughness or SmoothConductor(),
        domain_width=domain_width,
        air_height=air_height,
        solder_mask=solder_mask,
        coplanar_gap=None,
        name=name,
    )


def stripline(
    stackup: Stackup,
    signal_layer: str,
    width: float,
    etch_factor: float = math.inf,
    roughness: RoughnessModel | None = None,
    domain_width: float | None = None,
    name: str = "stripline",
) -> CrossSection:
    """A single inner-layer trace between two reference planes.

    Both adjacent metal layers become references. Asymmetric striplines -- unequal
    spacing above and below -- need no special handling: the stackup already
    describes the asymmetry and it is carried through.
    """
    below, above = _adjacent_reference_layers(stackup, signal_layer)
    if below is None or above is None:
        raise ValueError(
            f"a stripline needs reference planes both above and below "
            f"{signal_layer!r}, but found above={above!r}, below={below!r}. "
            f"Use microstrip() for an outer layer."
        )

    return _assemble(
        stackup=stackup,
        signal_layer=signal_layer,
        trace_specs=[(0.0, width)],
        reference_below=below,
        reference_above=above,
        etch_factor=etch_factor,
        plating_thickness=0.0,  # inner layers are not plated
        roughness=roughness or SmoothConductor(),
        domain_width=domain_width,
        air_height=None,  # enclosed by its reference planes
        solder_mask=False,
        coplanar_gap=None,
        name=name,
    )


def differential_pair(
    stackup: Stackup,
    signal_layer: str,
    width: float,
    spacing: float,
    etch_factor: float = math.inf,
    plating_thickness: float = 0.0,
    roughness: RoughnessModel | None = None,
    domain_width: float | None = None,
    air_height: float | None = None,
    solder_mask: bool = True,
    name: str = "differential pair",
) -> CrossSection:
    """An edge-coupled differential pair, on an outer or inner layer.

    Whether the result is a coupled microstrip or a coupled stripline is decided by
    the stackup: if metal exists both above and below, both become references.

    Parameters
    ----------
    spacing
        Edge-to-edge gap between the traces [m], measured at the dielectric
        interface where the trapezoids are widest -- the same place ``width`` is
        measured, and the narrowest point of the gap.
    air_height
        Free space above the pair [m], for the coupled-microstrip case. Ignored on an
        inner layer, where the reference planes close the domain themselves.
    """
    if spacing <= 0.0:
        raise ValueError(f"spacing must be positive, got {spacing}")

    below, above = _adjacent_reference_layers(stackup, signal_layer)
    if below is None and above is None:
        raise ValueError(f"no reference plane adjacent to {signal_layer!r}")

    offset = (width + spacing) / 2.0
    return _assemble(
        stackup=stackup,
        signal_layer=signal_layer,
        trace_specs=[(-offset, width), (offset, width)],
        reference_below=below,
        reference_above=above,
        etch_factor=etch_factor,
        plating_thickness=plating_thickness if above is None else 0.0,
        roughness=roughness or SmoothConductor(),
        domain_width=domain_width,
        air_height=air_height,
        solder_mask=solder_mask,
        coplanar_gap=None,
        name=name,
    )


def coplanar_waveguide(
    stackup: Stackup,
    signal_layer: str,
    width: float,
    gap: float,
    etch_factor: float = math.inf,
    plating_thickness: float = 0.0,
    roughness: RoughnessModel | None = None,
    domain_width: float | None = None,
    air_height: float | None = None,
    solder_mask: bool = True,
    grounded: bool = True,
    name: str = "coplanar waveguide",
) -> CrossSection:
    """A trace flanked by coplanar ground, optionally over a reference plane.

    Parameters
    ----------
    gap
        Edge-to-edge distance from the trace to the coplanar ground [m].
    air_height
        Free space above the structure [m]; see :data:`DEFAULT_AIR_FACTOR`. The
        default is scaled from the substrate height, which is the right yardstick for
        a grounded CPW. For ungrounded CPW the field is set by ``gap`` instead, so
        pass an explicit height if the two differ greatly.
    grounded
        Include the reference plane below, making this grounded CPW (CPWG) -- much
        the more common arrangement on a multilayer board. Set ``False`` for true
        coplanar waveguide with no plane beneath.
    """
    if gap <= 0.0:
        raise ValueError(f"gap must be positive, got {gap}")

    below, _above = _adjacent_reference_layers(stackup, signal_layer)
    return _assemble(
        stackup=stackup,
        signal_layer=signal_layer,
        trace_specs=[(0.0, width)],
        reference_below=below if grounded else None,
        reference_above=None,
        etch_factor=etch_factor,
        plating_thickness=plating_thickness,
        roughness=roughness or SmoothConductor(),
        domain_width=domain_width,
        air_height=air_height,
        solder_mask=solder_mask,
        coplanar_gap=gap,
        name=name,
    )
