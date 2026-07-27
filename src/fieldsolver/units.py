"""Units, physical constants, and boundary conversions.

**Everything inside the solver is strict SI**: metres, hertz, siemens/metre, farads,
henries. Conversion to and from engineering units (mil, mm, oz/ft², dB/inch) happens
only at the user-facing boundary. This module is that boundary.

The rule exists because mixed-unit codebases produce errors that look like physics.
A capacitance that is wrong by 1000x is obvious; one wrong by 2.54 is not.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import constants as _sc

__all__ = [
    "EPS0",
    "MU0",
    "C0",
    "ETA0",
    "NEPER_TO_DB",
    "METRE_PER_INCH",
    "METRE_PER_MIL",
    "m",
    "cm",
    "mm",
    "um",
    "nm",
    "mil",
    "inch",
    "to_mm",
    "to_um",
    "to_mil",
    "to_inch",
    "Hz",
    "kHz",
    "MHz",
    "GHz",
    "to_GHz",
    "copper_weight_to_thickness",
    "thickness_to_copper_weight",
    "np_per_m_to_db_per_m",
    "np_per_m_to_db_per_inch",
    "db_per_inch_to_np_per_m",
    "skin_depth",
    "free_space_wavelength",
]

# --------------------------------------------------------------------------------
# Physical constants
# --------------------------------------------------------------------------------
# Taken from CODATA via scipy rather than hardcoded. Note that since the 2019 SI
# redefinition mu_0 is no longer exactly 4*pi*1e-7 -- it is a measured quantity with
# a relative uncertainty of ~1.5e-10. The difference is far below solver accuracy,
# but there is no reason to introduce it deliberately.

EPS0: float = _sc.epsilon_0
"""Vacuum permittivity [F/m]."""

MU0: float = _sc.mu_0
"""Vacuum permeability [H/m]."""

C0: float = _sc.c
"""Speed of light in vacuum [m/s] (exact by definition)."""

ETA0: float = math.sqrt(MU0 / EPS0)
"""Wave impedance of free space [ohm], ~376.73."""

NEPER_TO_DB: float = 20.0 / math.log(10.0)
"""Nepers to decibels for a *field* quantity: 1 Np = 8.685889... dB."""

# --------------------------------------------------------------------------------
# Length
# --------------------------------------------------------------------------------
# The inch is exact by international agreement (1959): 1 in = 25.4 mm exactly.

METRE_PER_INCH: float = 0.0254
METRE_PER_MIL: float = METRE_PER_INCH * 1e-3


def m(x):
    """Metres to metres. Present for symmetry so call sites can always be explicit."""
    return np.asarray(x, dtype=float) if np.ndim(x) else float(x)


def cm(x):
    """Centimetres to metres."""
    return _scale(x, 1e-2)


def mm(x):
    """Millimetres to metres."""
    return _scale(x, 1e-3)


def um(x):
    """Micrometres to metres."""
    return _scale(x, 1e-6)


def nm(x):
    """Nanometres to metres."""
    return _scale(x, 1e-9)


def mil(x):
    """Thousandths of an inch to metres.

    The dominant unit in PCB fabrication data in North America. 1 mil = 25.4 um.
    """
    return _scale(x, METRE_PER_MIL)


def inch(x):
    """Inches to metres."""
    return _scale(x, METRE_PER_INCH)


def to_mm(x_m):
    """Metres to millimetres."""
    return _scale(x_m, 1e3)


def to_um(x_m):
    """Metres to micrometres."""
    return _scale(x_m, 1e6)


def to_mil(x_m):
    """Metres to thousandths of an inch."""
    return _scale(x_m, 1.0 / METRE_PER_MIL)


def to_inch(x_m):
    """Metres to inches."""
    return _scale(x_m, 1.0 / METRE_PER_INCH)


# --------------------------------------------------------------------------------
# Frequency
# --------------------------------------------------------------------------------


def Hz(x):
    """Hertz to hertz."""
    return _scale(x, 1.0)


def kHz(x):
    """Kilohertz to hertz."""
    return _scale(x, 1e3)


def MHz(x):
    """Megahertz to hertz."""
    return _scale(x, 1e6)


def GHz(x):
    """Gigahertz to hertz."""
    return _scale(x, 1e9)


def to_GHz(f_hz):
    """Hertz to gigahertz."""
    return _scale(f_hz, 1e-9)


# --------------------------------------------------------------------------------
# Copper weight
# --------------------------------------------------------------------------------
# Copper foil is specified by areal mass ("1 oz copper" = 1 oz per square foot), not
# by thickness, so a conversion is always needed.
#
# There are two defensible answers and they differ by about 2%, which is not
# negligible for a solver targeting sub-percent accuracy. Both are provided and the
# caller must choose:
#
#   "density"  -- derived from first principles: t = (mass/area) / rho_Cu.
#                 Gives 34.06 um for 1 oz. This is what the physics says.
#
#   "ipc"      -- the industry nominal of 1.37 mil (34.79 um) per ounce, which is
#                 what appears in IPC-2221-family tables, fabricator datasheets and
#                 CAD stackup defaults. Gives 34.79 um for 1 oz.
#
# The industry figure is the larger one; foil is rolled or electrodeposited to a
# thickness tolerance, not to an exact areal mass, and the nominal has historically
# been quoted generously. Use "ipc" when matching a fabricator's stackup document
# (which is nearly always the right choice for correlating against a real board),
# and "density" when you want the self-consistent physical value.
#
# CRITICAL for outer layers: this converts *base foil* only. Electroplating during
# through-hole metallisation adds roughly 25-45 um of copper to outer layers, so a
# board specified as "1 oz outer" typically finishes near 2 oz equivalent. That
# plating is modelled explicitly in the stackup, not folded in here.

_COPPER_DENSITY: float = 8960.0
"""Density of annealed copper [kg/m^3] at 20 C."""

_OZ_AVOIRDUPOIS_KG: float = 0.028349523125
"""One avoirdupois ounce [kg] (exact: 1/16 lb, 1 lb = 0.45359237 kg exactly)."""

_SQFT_M2: float = METRE_PER_INCH**2 * 144.0
"""One square foot [m^2] (exact)."""

_OZ_PER_SQFT_TO_M_DENSITY: float = _OZ_AVOIRDUPOIS_KG / _SQFT_M2 / _COPPER_DENSITY
"""Metres of copper per oz/ft^2, from density. ~34.06 um."""

_OZ_PER_SQFT_TO_M_IPC: float = 1.37 * METRE_PER_MIL
"""Metres of copper per oz/ft^2, industry nominal of 1.37 mil. ~34.79 um."""

_COPPER_WEIGHT_STANDARDS = {
    "density": _OZ_PER_SQFT_TO_M_DENSITY,
    "ipc": _OZ_PER_SQFT_TO_M_IPC,
}


def copper_weight_to_thickness(oz_per_sqft, standard: str = "ipc"):
    """Convert copper foil weight [oz/ft^2] to base foil thickness [m].

    Parameters
    ----------
    oz_per_sqft
        Foil weight. Common values are 0.5, 1, 2, 3.
    standard
        ``"ipc"`` (default) uses the 1.37 mil/oz industry nominal, matching
        fabricator stackup documents and CAD defaults. ``"density"`` derives the
        thickness from copper density, giving ~2% less. See the module notes.

    Returns
    -------
    Thickness in metres. This is *base foil only* -- plating on outer layers is
    modelled separately in the stackup.

    Examples
    --------
    >>> round(copper_weight_to_thickness(1.0) * 1e6, 2)
    34.8
    >>> round(copper_weight_to_thickness(1.0, "density") * 1e6, 2)
    34.06
    """
    try:
        factor = _COPPER_WEIGHT_STANDARDS[standard]
    except KeyError:
        raise ValueError(
            f"unknown copper weight standard {standard!r}; "
            f"expected one of {sorted(_COPPER_WEIGHT_STANDARDS)}"
        ) from None
    return _scale(oz_per_sqft, factor)


def thickness_to_copper_weight(t_m, standard: str = "ipc"):
    """Convert base foil thickness [m] to copper weight [oz/ft^2].

    Inverse of :func:`copper_weight_to_thickness`; see that function for the meaning
    of ``standard``.
    """
    try:
        factor = _COPPER_WEIGHT_STANDARDS[standard]
    except KeyError:
        raise ValueError(
            f"unknown copper weight standard {standard!r}; "
            f"expected one of {sorted(_COPPER_WEIGHT_STANDARDS)}"
        ) from None
    return _scale(t_m, 1.0 / factor)


# --------------------------------------------------------------------------------
# Attenuation
# --------------------------------------------------------------------------------
# Solvers produce the attenuation constant alpha in nepers per metre, as the real
# part of the propagation constant gamma = alpha + j*beta. Engineers read insertion
# loss in dB/inch. Both directions are needed constantly, so neither is left to a
# magic number at the call site.


def np_per_m_to_db_per_m(alpha_np_per_m):
    """Attenuation constant [Np/m] to [dB/m]."""
    return _scale(alpha_np_per_m, NEPER_TO_DB)


def np_per_m_to_db_per_inch(alpha_np_per_m):
    """Attenuation constant [Np/m] to [dB/inch].

    The customary unit for PCB channel loss budgets.
    """
    return _scale(alpha_np_per_m, NEPER_TO_DB * METRE_PER_INCH)


def db_per_inch_to_np_per_m(alpha_db_per_inch):
    """Attenuation [dB/inch] to [Np/m]."""
    return _scale(alpha_db_per_inch, 1.0 / (NEPER_TO_DB * METRE_PER_INCH))


# --------------------------------------------------------------------------------
# Derived quantities used pervasively enough to belong here
# --------------------------------------------------------------------------------


def skin_depth(f_hz, sigma, mu_r: float = 1.0):
    """Classical skin depth [m] of a good conductor.

    ``delta = sqrt(2 / (omega * mu * sigma))``

    This is the high-frequency asymptotic depth, valid where ``delta`` is small
    compared with the conductor's dimensions. It is used for meshing heuristics and
    for roughness models, which are parameterised by the ratio of surface roughness
    to skin depth. It is *not* used to compute conductor loss -- that comes from the
    eddy-current solve, which is valid at all frequencies including the transition
    region where this asymptote fails.

    Parameters
    ----------
    f_hz
        Frequency [Hz]. Must be positive; the DC limit is infinite.
    sigma
        Conductivity [S/m].
    mu_r
        Relative permeability. 1.0 for copper; ~100-600 for the nickel underlayer
        in an ENIG finish, which is why that layer matters at high frequency.
    """
    f = np.asarray(f_hz, dtype=float)
    if np.any(f <= 0):
        raise ValueError("skin depth is undefined at DC; frequency must be positive")
    omega = 2.0 * np.pi * f
    result = np.sqrt(2.0 / (omega * mu_r * MU0 * sigma))
    return result if np.ndim(f_hz) else float(result)


def free_space_wavelength(f_hz):
    """Free-space wavelength [m] at the given frequency [Hz]."""
    f = np.asarray(f_hz, dtype=float)
    if np.any(f <= 0):
        raise ValueError("wavelength is undefined at DC; frequency must be positive")
    result = C0 / f
    return result if np.ndim(f_hz) else float(result)


# --------------------------------------------------------------------------------


def _scale(x, factor: float):
    """Scale a scalar or array, preserving scalar-ness so call sites stay clean."""
    if np.ndim(x):
        return np.asarray(x, dtype=float) * factor
    return float(x) * factor
