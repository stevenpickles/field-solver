"""Exact closed-form solutions used as ground truth for the field solvers.

**This module must never import from :mod:`fieldsolver`.** It is an independent
oracle. If it shared code with the solvers, agreement between them would prove
nothing. The only permitted dependencies are NumPy and SciPy special functions.

Contents, in rough order of usefulness for validation:

``coax_internal_impedance``
    Exact ``R(f) + j*omega*L_int(f)`` for a coaxial line, from Bessel functions.
    The single most valuable test in the suite: it is exact at *every* frequency,
    including the DC-to-skin-effect transition region where surface-impedance
    approximations break down. Validates the eddy-current solver (Phase 3).

``coax_capacitance`` / ``coax_inductance`` / ``coax_impedance``
    Exact static parameters. Validates the electrostatic solvers (Phase 2).

``stripline_zero_thickness_impedance``
    Exact conformal-mapping solution for a zero-thickness centred stripline.
    The only exact result available for a genuinely PCB-shaped geometry.

``two_wire_*``, ``wire_above_ground_*``, ``parallel_plate_*``
    Further static checks with different topologies (two-conductor open,
    conductor-over-plane, and a fringing-free case for smoke testing).

Time convention throughout is ``exp(+j*omega*t)``, so a lossy propagation constant
is ``gamma = alpha + j*beta`` and passive impedances have positive real part.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ellipk, ellipkm1, ive, kve

# Constants are duplicated here rather than imported from fieldsolver.units, so that
# an error in the solver's constants cannot hide by appearing on both sides of a
# comparison. Values are CODATA 2018 / exact-by-definition.
EPS0 = 8.8541878128e-12
MU0 = 1.25663706212e-06
C0 = 299792458.0
ETA0 = np.sqrt(MU0 / EPS0)

__all__ = [
    "coax_capacitance",
    "coax_inductance",
    "coax_impedance",
    "coax_internal_impedance",
    "solid_wire_internal_impedance",
    "tubular_shield_internal_impedance",
    "two_wire_capacitance",
    "two_wire_impedance",
    "wire_above_ground_capacitance",
    "wire_above_ground_impedance",
    "parallel_plate_capacitance",
    "stripline_zero_thickness_impedance",
    "stripline_zero_thickness_capacitance",
]


# ================================================================================
# Coaxial line -- static parameters
# ================================================================================
#
# Gauss's law on a cylinder gives E_r = Q'/(2*pi*eps*r) between the conductors, so
# V = integral(a..b) E_r dr = Q'/(2*pi*eps) * ln(b/a), hence C' = 2*pi*eps/ln(b/a).
# Ampere's law gives H_phi = I/(2*pi*r), and the flux linked per unit length between
# a and b is (mu*I/2*pi)*ln(b/a), hence L'_ext = (mu/2*pi)*ln(b/a).


def coax_capacitance(a: float, b: float, eps_r: float = 1.0) -> float:
    """Capacitance per unit length [F/m] of a coaxial line.

    ``C = 2*pi*eps / ln(b/a)``

    Parameters
    ----------
    a
        Inner conductor outer radius [m].
    b
        Outer conductor inner radius [m].
    eps_r
        Relative permittivity of the fill.
    """
    _check_radii(a, b)
    return 2.0 * np.pi * eps_r * EPS0 / np.log(b / a)


def coax_inductance(a: float, b: float, mu_r: float = 1.0) -> float:
    """External inductance per unit length [H/m] of a coaxial line.

    ``L_ext = (mu / 2*pi) * ln(b/a)``

    This excludes the internal inductance of the conductors, which is frequency
    dependent -- see :func:`coax_internal_impedance`.
    """
    _check_radii(a, b)
    return mu_r * MU0 * np.log(b / a) / (2.0 * np.pi)


def coax_impedance(a: float, b: float, eps_r: float = 1.0, mu_r: float = 1.0) -> float:
    """Lossless characteristic impedance [ohm] of a coaxial line.

    ``Z0 = sqrt(L/C) = (eta / 2*pi) * ln(b/a)``

    This is the high-frequency limit, where internal inductance has become
    negligible and loss is small.
    """
    _check_radii(a, b)
    eta = ETA0 * np.sqrt(mu_r / eps_r)
    return eta * np.log(b / a) / (2.0 * np.pi)


# ================================================================================
# Coaxial line -- exact frequency-dependent internal impedance
# ================================================================================
#
# This is the reference that matters most, so the derivation is recorded in full.
#
# Inside a conductor, neglecting displacement current, the axial electric field
# obeys the diffusion equation
#
#     laplacian(E_z) = j*omega*mu*sigma * E_z  =  gamma_c^2 * E_z,
#
# with gamma_c = sqrt(j*omega*mu*sigma) = (1 + j)/delta, where delta is the skin
# depth. In cylindrical coordinates with no phi or z dependence this is the modified
# Bessel equation of order zero, so E_z is a combination of I_0(gamma_c*r) and
# K_0(gamma_c*r). From Faraday's law,
#
#     H_phi = (1 / (j*omega*mu)) * dE_z/dr = (sigma/gamma_c) * dE_z/d(gamma_c*r),
#
# using gamma_c^2 = j*omega*mu*sigma.
#
# Both routines below return the impedance per unit length that the conductor adds
# to the loop, i.e. Re() is the AC resistance and Im()/omega is the internal
# inductance. Both are verified in the test suite against their DC and
# high-frequency asymptotes.


def solid_wire_internal_impedance(a: float, sigma: float, f_hz, mu_r: float = 1.0):
    """Exact internal impedance per unit length [ohm/m] of a solid round wire.

    ``Z_int = (gamma_c / (2*pi*a*sigma)) * I_0(gamma_c*a) / I_1(gamma_c*a)``

    Derivation: regularity at r = 0 kills the ``K_0`` term, so
    ``E_z(r) = E_a * I_0(gamma_c*r)/I_0(gamma_c*a)``. Integrating the current
    density over the cross-section, and using ``integral(0..a) I_0(g*r) r dr =
    (a/g) I_1(g*a)``, gives ``I = 2*pi*sigma*E_a*a*I_1(g*a) / (g*I_0(g*a))``.
    The internal impedance is ``Z_int = E_z(a)/I``, which is the expression above.

    Asymptotes, both checked in the tests:

    - DC: ``Z_int -> 1/(sigma*pi*a^2) + j*omega*mu/(8*pi)`` -- the familiar DC
      resistance and the classic ``mu0/(8*pi) = 50 nH/m`` internal inductance of a
      round wire.
    - High frequency: ``Z_int -> (1 + j) / (2*pi*a*sigma*delta)`` -- surface
      impedance spread over the circumference.

    Parameters
    ----------
    a
        Wire radius [m].
    sigma
        Conductivity [S/m].
    f_hz
        Frequency [Hz], scalar or array. Must be > 0.
    mu_r
        Relative permeability of the conductor.

    Returns
    -------
    Complex impedance per unit length, same shape as ``f_hz``.
    """
    if a <= 0:
        raise ValueError(f"wire radius must be positive, got {a}")
    g = _gamma_c(f_hz, sigma, mu_r)

    # I_0/I_1 via exponentially scaled forms: ive(v, z) = iv(v, z) * exp(-|Re z|),
    # so the scaling cancels exactly in the ratio and there is no overflow however
    # many skin depths thick the wire is.
    ratio = ive(0, g * a) / ive(1, g * a)
    return g * ratio / (2.0 * np.pi * a * sigma)


def tubular_shield_internal_impedance(
    b: float, c: float, sigma: float, f_hz, mu_r: float = 1.0
):
    """Exact internal impedance per unit length [ohm/m] of a tubular return conductor.

    For a tube of inner radius ``b`` and outer radius ``c`` carrying the return
    current of a coaxial line, excited from the inside:

    ``Z = (g/(2*pi*b*sigma)) * [K_1(g*c)I_0(g*b) + K_0(g*b)I_1(g*c)]
                             / [K_1(g*b)I_1(g*c) - K_1(g*c)I_1(g*b)]``

    Derivation: in the tube wall ``E_z = A*I_0(g*r) + B*K_0(g*r)``, giving
    ``H_phi = (sigma/g)*[A*I_1(g*r) - B*K_1(g*r)]``. The two boundary conditions are
    ``H_phi(c) = 0`` (all current is enclosed at the outer surface, so there is no
    external field) and ``2*pi*b*H_phi(b) = I`` (the inner conductor's current is
    enclosed at the inner surface). Eliminating A and B and taking ``-E_z(b)/I``
    -- negative because the shield carries ``-I`` -- yields the expression above.

    Asymptotes, both checked in the tests:

    - DC: ``Z -> 1/(sigma*pi*(c^2 - b^2))``, the tube's DC resistance.
    - High frequency: ``Z -> (1 + j)/(2*pi*b*sigma*delta)`` -- current confined to
      the *inner* surface, radius ``b``, as it must be for a return conductor.

    Parameters
    ----------
    b
        Tube inner radius [m].
    c
        Tube outer radius [m].
    sigma
        Conductivity [S/m].
    f_hz
        Frequency [Hz], scalar or array. Must be > 0.
    mu_r
        Relative permeability of the conductor.
    """
    _check_radii(b, c)
    g = _gamma_c(f_hz, sigma, mu_r)
    gb, gc = g * b, g * c

    # Stability: the I-terms grow and the K-terms decay exponentially, and the two
    # products in each bracket carry different exponential factors whose ratio is
    # exp(-2*(c-b)/delta). Factor the larger one out of numerator and denominator
    # alike; what remains is `damp`, which underflows harmlessly to zero once the
    # wall is many skin depths thick -- exactly the physical limit where the far
    # side of the wall stops participating.
    damp = np.exp(-(gc - gb) - np.real(gc - gb))

    num = kve(1, gc) * ive(0, gb) * damp + kve(0, gb) * ive(1, gc)
    den = kve(1, gb) * ive(1, gc) - kve(1, gc) * ive(1, gb) * damp
    return g * num / den / (2.0 * np.pi * b * sigma)


def coax_internal_impedance(
    a: float,
    b: float,
    c: float,
    sigma: float,
    f_hz,
    mu_r: float = 1.0,
):
    """Exact total series internal impedance per unit length [ohm/m] of a coax.

    Sum of the solid inner conductor and the tubular shield contributions. The loop
    series impedance is ``Z_series = Z_int + j*omega*L_ext``, so::

        R(f)      = Z_int.real
        L_int(f)  = Z_int.imag / omega
        L_tot(f)  = L_ext + L_int(f)

    Parameters
    ----------
    a
        Inner conductor radius [m].
    b
        Shield inner radius [m].
    c
        Shield outer radius [m].
    sigma
        Conductivity of both conductors [S/m].
    f_hz
        Frequency [Hz], scalar or array.
    mu_r
        Relative permeability of the conductors.
    """
    return solid_wire_internal_impedance(a, sigma, f_hz, mu_r) + (
        tubular_shield_internal_impedance(b, c, sigma, f_hz, mu_r)
    )


# ================================================================================
# Two-wire line and wire above ground
# ================================================================================
#
# Both follow from the classic image/line-charge construction: two line charges
# +Q' and -Q' produce equipotential cylinders, and matching the cylinder radius to
# the conductor radius gives the capacitance in terms of arccosh.


def two_wire_capacitance(a: float, d: float, eps_r: float = 1.0) -> float:
    """Capacitance per unit length [F/m] between two parallel wires.

    ``C = pi*eps / arccosh(d / 2a)``

    Exact for any ratio, including closely spaced wires where the often-quoted
    ``ln(d/a)`` form (which assumes ``d >> a``) is noticeably wrong.

    Parameters
    ----------
    a
        Wire radius [m].
    d
        Centre-to-centre separation [m]; must exceed ``2a``.
    """
    if a <= 0:
        raise ValueError(f"wire radius must be positive, got {a}")
    if d <= 2.0 * a:
        raise ValueError(f"wires overlap: separation {d} <= 2*radius {2 * a}")
    return np.pi * eps_r * EPS0 / np.arccosh(d / (2.0 * a))


def two_wire_impedance(a: float, d: float, eps_r: float = 1.0) -> float:
    """Lossless characteristic impedance [ohm] of a two-wire line.

    ``Z0 = (eta / pi) * arccosh(d / 2a)``
    """
    if a <= 0:
        raise ValueError(f"wire radius must be positive, got {a}")
    if d <= 2.0 * a:
        raise ValueError(f"wires overlap: separation {d} <= 2*radius {2 * a}")
    return ETA0 / np.sqrt(eps_r) * np.arccosh(d / (2.0 * a)) / np.pi


def wire_above_ground_capacitance(a: float, h: float, eps_r: float = 1.0) -> float:
    """Capacitance per unit length [F/m] of a wire above a ground plane.

    ``C = 2*pi*eps / arccosh(h / a)``

    By images this is the two-wire result at separation ``2h``, doubled.

    Parameters
    ----------
    a
        Wire radius [m].
    h
        Height of the wire centre above the plane [m]; must exceed ``a``.
    """
    if a <= 0:
        raise ValueError(f"wire radius must be positive, got {a}")
    if h <= a:
        raise ValueError(f"wire intersects the ground plane: height {h} <= radius {a}")
    return 2.0 * np.pi * eps_r * EPS0 / np.arccosh(h / a)


def wire_above_ground_impedance(a: float, h: float, eps_r: float = 1.0) -> float:
    """Lossless characteristic impedance [ohm] of a wire above a ground plane.

    ``Z0 = (eta / 2*pi) * arccosh(h / a)``
    """
    if a <= 0:
        raise ValueError(f"wire radius must be positive, got {a}")
    if h <= a:
        raise ValueError(f"wire intersects the ground plane: height {h} <= radius {a}")
    return ETA0 / np.sqrt(eps_r) * np.arccosh(h / a) / (2.0 * np.pi)


# ================================================================================
# Parallel plate
# ================================================================================


def parallel_plate_capacitance(w: float, h: float, eps_r: float = 1.0) -> float:
    """Capacitance per unit length [F/m] of an ideal parallel-plate line, ``eps*w/h``.

    Fringing is *not* included, so this is exact only for a geometry that suppresses
    it -- a strip filling the full width between side walls. Used as a smoke test
    for the electrostatic solvers on a trivially known answer, not as an
    approximation to a real trace.
    """
    if w <= 0 or h <= 0:
        raise ValueError(f"width and height must be positive, got w={w}, h={h}")
    return eps_r * EPS0 * w / h


# ================================================================================
# Zero-thickness centred stripline -- exact conformal mapping
# ================================================================================

_STRIPLINE_CROSSOVER_X: float = float(np.arcsinh(1.0))
"""Value of ``x = pi*w/2b`` at which ``k == k'``; selects the stable branch."""

_STRIPLINE_ASYMPTOTIC_X: float = 350.0
"""Beyond this ``x``, ``cosh(x)`` overflows double precision; use the log asymptote."""


def stripline_zero_thickness_impedance(w: float, b: float, eps_r: float = 1.0) -> float:
    """Exact characteristic impedance [ohm] of a zero-thickness centred stripline.

    ``Z0 = (eta0 / (4*sqrt(eps_r))) * K(k) / K(k')``

    with modulus ``k = sech(pi*w / 2b)`` and complementary modulus
    ``k' = tanh(pi*w / 2b)`` (note ``k^2 + k'^2 = 1``, as required). ``K`` is the
    complete elliptic integral of the first kind.

    This is the single exact result available for a PCB-shaped geometry, obtained by
    Schwarz-Christoffel mapping of the strip-between-plates cross-section. It is
    exact for a strip of *zero* thickness in a homogeneous dielectric -- which is
    precisely the idealisation this solver exists to avoid -- so its role is to
    validate the numerics on a non-trivial geometry, after which finite thickness
    can be trusted to the solver alone.

    Both asymptotic limits are asserted in the tests:

    - Wide strip: ``Z0 -> eta0*b / (4*w*sqrt(eps_r))``, the parallel-plate value --
      the strip sees two gaps of ``b/2`` in parallel.
    - Narrow strip: ``Z0 -> (eta0 / (2*pi*sqrt(eps_r))) * ln(8b / (pi*w))``, from
      ``K(k) -> ln(4/k')`` and ``K(k') -> pi/2``.

    Numerical note
    --------------
    Evaluating this naively fails at both extremes, because ``ellipk`` diverges as
    its parameter approaches 1 and the parameter saturates to exactly 1.0 in double
    precision long before the physics does. For a wide strip ``tanh(x)**2`` rounds
    to 1.0 and ``K(k')`` returns infinity, collapsing Z0 to zero; for a narrow strip
    the same happens to ``sech(x)**2`` and ``K(k)``.

    The fix is to select the evaluation branch by regime so that the *small* modulus
    is always the one actually passed to a routine, using ``ellipkm1(p) = K(1-p)``
    for the near-unity parameter. The crossover is at ``k == k'``, i.e.
    ``sinh(x) = 1``. Beyond ``x ~ 350`` even ``cosh`` overflows, so the logarithmic
    asymptote is used directly. Verified continuous across both switch points.

    Parameters
    ----------
    w
        Strip width [m].
    b
        Plate-to-plate separation [m].
    eps_r
        Relative permittivity of the (homogeneous) fill.
    """
    if w <= 0 or b <= 0:
        raise ValueError(f"width and separation must be positive, got w={w}, b={b}")

    scale = ETA0 / (4.0 * np.sqrt(eps_r))
    x = np.pi * w / (2.0 * b)

    if x > _STRIPLINE_ASYMPTOTIC_X:
        # cosh(x) would overflow. K(k) -> pi/2 and K(k') -> ln(4/k) with
        # k -> 2*exp(-x), so K(k') -> ln(2) + x.
        return scale * (np.pi / 2.0) / (np.log(2.0) + x)

    # scipy's ellipk takes the parameter m = modulus^2, not the modulus.
    k_sq = 1.0 / np.cosh(x) ** 2  # k^2  = sech^2(x)
    kp_sq = np.tanh(x) ** 2  # k'^2 = tanh^2(x)

    if x >= _STRIPLINE_CROSSOVER_X:
        # Wide strip: k is the small modulus, so k_sq is the accurate quantity.
        k_k, k_kp = ellipk(k_sq), ellipkm1(k_sq)
    else:
        # Narrow strip: k' is the small modulus, so kp_sq is the accurate quantity.
        k_k, k_kp = ellipkm1(kp_sq), ellipk(kp_sq)

    return scale * k_k / k_kp


def stripline_zero_thickness_capacitance(w: float, b: float, eps_r: float = 1.0) -> float:
    """Exact capacitance per unit length [F/m] of a zero-thickness centred stripline.

    Obtained from the impedance via ``C = sqrt(eps_r) / (c0 * Z0)``, which holds
    because the medium is homogeneous and the mode is exactly TEM.
    """
    z0 = stripline_zero_thickness_impedance(w, b, eps_r)
    return np.sqrt(eps_r) / (C0 * z0)


# ================================================================================
# Helpers
# ================================================================================


def _gamma_c(f_hz, sigma: float, mu_r: float):
    """Complex propagation constant inside a conductor, ``sqrt(j*omega*mu*sigma)``.

    Equals ``(1 + j)/delta``. The principal square root is taken, which puts
    ``Re(gamma_c) > 0`` -- required for the exponential scaling in the shield
    routine to damp rather than diverge.
    """
    if sigma <= 0:
        raise ValueError(f"conductivity must be positive, got {sigma}")
    f = np.asarray(f_hz, dtype=float)
    if np.any(f <= 0):
        raise ValueError("internal impedance formulas require f > 0; use the DC limit")
    omega = 2.0 * np.pi * f
    return np.sqrt(1j * omega * mu_r * MU0 * sigma)


def _check_radii(inner: float, outer: float) -> None:
    if inner <= 0:
        raise ValueError(f"inner radius must be positive, got {inner}")
    if outer <= inner:
        raise ValueError(f"outer radius {outer} must exceed inner radius {inner}")
