"""Idealised cross-sections matching what the published formulas actually describe.

A fit derived for a zero-thickness rectangular strip in a homogeneous, lossless,
isotropic dielectric can only be compared against a solve of *that* problem. Handing
it a trapezoidal trace under conformal solder mask on dispersive laminate and calling
the disagreement an error would be measuring the wrong thing twice.

So these builders deliberately strip out everything the project normally insists on:

- rectangular traces (no etch factor), because the fits have no notion of one;
- no solder mask, for the same reason;
- ``ConstantDielectric`` rather than a causal wideband model, so that "eps_r" in the
  formula and "eps_r" in the solve are the same number at every frequency;
- thin copper, since the fits are zero-thickness with at best an equivalent-width
  correction bolted on.

The gap between these idealisations and a real board is the whole reason the solver
exists. It is quantified in ``tests/published/test_stripline.py``, which compares the
fits against the exact conformal-mapping result on the geometry they were fitted to.
"""

from __future__ import annotations

import numpy as np

from fieldsolver.materials.anisotropy import UniaxialDielectric
from fieldsolver.materials.dielectric import ConstantDielectric
from fieldsolver.stackup.geometry import (
    ConductorRegion,
    CrossSection,
    DielectricRegion,
    Polygon,
)
from fieldsolver.stackup.model import DielectricLayer, LayerKind, MetalLayer, Stackup
from fieldsolver.stackup.presets import microstrip

__all__ = [
    "PLATE_THICKNESS",
    "centred_pair",
    "centred_stripline",
    "ideal_microstrip",
]

#: Reference planes are drawn with a real thickness because a zero-thickness polygon
#: is not a polygon. They are equipotentials, so the value only has to be small
#: against the plate separation and large enough to mesh.
PLATE_THICKNESS = 50e-6


def _isotropic(eps_r: float) -> UniaxialDielectric:
    return UniaxialDielectric.isotropic(ConstantDielectric(eps_r, 0.0))


def _rect(x0: float, y0: float, x1: float, y1: float) -> Polygon:
    return Polygon(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))


def ideal_microstrip(
    w: float, h: float, t: float, eps_r: float, **kwargs
) -> CrossSection:
    """A microstrip stripped down to what a published fit describes.

    Built through the real :func:`~fieldsolver.stackup.presets.microstrip` preset
    rather than by hand, so that the comparison exercises the code path a user
    actually calls -- including the air region and the domain truncation, which are
    where an open structure goes wrong.

    Parameters
    ----------
    w, h, t
        Trace width, substrate height and trace thickness [m].
    eps_r
        Substrate permittivity, constant with frequency.
    **kwargs
        Passed through to the preset, for sweeping ``air_height`` or ``domain_width``.
    """
    stackup = Stackup(
        name="benchmark microstrip",
        layers=(
            MetalLayer("F.Cu", t),
            DielectricLayer("substrate", h, _isotropic(eps_r), LayerKind.CORE),
            MetalLayer("GND", PLATE_THICKNESS),
        ),
    )
    return microstrip(stackup, "F.Cu", w, solder_mask=False, **kwargs)


def _between_plates(
    strips: list[tuple[str, float, float]], b: float, t: float, eps_r: float, span: float
) -> CrossSection:
    """Assemble strips ``(name, x_centre, width)`` centred between two plates."""
    if t >= b:
        raise ValueError(f"a strip {t} thick does not fit between plates {b} apart")
    half = span * b / 2.0
    widest = max(abs(x) + w / 2.0 for _name, x, w in strips)
    if widest >= half:
        raise ValueError(
            f"the strips span {widest * 2e3:.4f} mm, which does not fit inside a "
            f"{span:g}b domain of {half * 2e3:.4f} mm"
        )

    signals = tuple(
        ConductorRegion(_rect(x - w / 2, -t / 2, x + w / 2, t / 2), name)
        for name, x, w in strips
    )
    return CrossSection(
        name="centred stripline",
        conductors=signals
        + (
            ConductorRegion(
                _rect(-half, -b / 2 - PLATE_THICKNESS, half, -b / 2),
                "lower",
                is_reference=True,
            ),
            ConductorRegion(
                _rect(-half, b / 2, half, b / 2 + PLATE_THICKNESS),
                "upper",
                is_reference=True,
            ),
        ),
        dielectrics=(
            DielectricRegion(_rect(-half, -b / 2, half, b / 2), _isotropic(eps_r), "fill"),
        ),
    )


def centred_stripline(
    w: float, b: float, t: float, eps_r: float, span: float = 3.0
) -> CrossSection:
    """A strip of width ``w`` and thickness ``t`` centred between plates ``b`` apart.

    Built directly rather than through the stripline preset, because the exact
    conformal-mapping result requires the strip to be *centred* between the plates
    with a single homogeneous fill. A preset places the trace on a layer boundary and
    fills each side with its own laminate, which is the honest model of a real board
    and the wrong model for this comparison.

    The compactness matters for a second reason. The boundary-element engine spends
    panels uniformly along every surface, so a preset's 20 mm-wide reference planes
    cost thousands of panels carrying almost no charge, and the dense matrix they
    build is what makes a cross-engine comparison unaffordable. Three plate
    separations of lateral extent is ample and costs a few hundred.

    Parameters
    ----------
    span
        Lateral extent as a multiple of ``b``. The field between two plates decays
        exponentially sideways, so three is already far past where it matters; the
        truncation study in ``tests/convergence`` measures this rather than assuming it.
    """
    return _between_plates([("signal", 0.0, w)], b, t, eps_r, span)


def centred_pair(
    w: float, gap: float, b: float, t: float, eps_r: float, span: float = 3.0
) -> CrossSection:
    """An edge-coupled pair of strips centred between plates ``b`` apart.

    The two-conductor case for cross-engine validation: it exercises the off-diagonal
    of the capacitance matrix, which a single-conductor comparison cannot reach and
    which is where a sign or convention error in either engine would hide.
    """
    if gap <= 0.0:
        raise ValueError(f"gap must be positive, got {gap}")
    offset = (w + gap) / 2.0
    return _between_plates(
        [("signal1", -offset, w), ("signal2", offset, w)], b, t, eps_r, span
    )
