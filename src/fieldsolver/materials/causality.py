"""Causality verification for frequency-dependent material models.

A passive material's response function is analytic in a half plane, which forces its
real and imaginary parts to be Hilbert-transform pairs -- the Kramers-Kronig (KK)
relations. A model that violates them describes a material that responds before it
is excited. In a broadband channel simulation that shows up as pre-cursor ringing
ahead of the edge, and it makes extracted loss and extracted delay mutually
inconsistent: you can tune a non-causal model to match measured insertion loss *or*
measured delay, but not both at once.

The most common way to introduce the fault is entirely innocent-looking:

- quoting a constant Dk with a constant Df across a wide band, and
- applying a roughness correction factor to the *resistive* part of the conductor
  surface impedance while leaving the reactive part alone.

Both add loss without the accompanying phase, and both are caught here.

Two checks are provided, because the two quantities need different treatment:

:func:`kramers_kronig_residual`
    For susceptibility-like responses that decay at high frequency, such as
    relative permittivity. Reconstructs ``eps''`` from ``eps'`` and compares.

:func:`minimum_phase_residual`
    For multiplicative corrections such as a roughness factor, where the physical
    requirement is that the correction be minimum phase: its phase must be the
    Hilbert transform of its log magnitude. Scaling a magnitude without applying
    the corresponding phase is exactly the non-causal roughness mistake.

Accuracy, stated plainly
------------------------
Both routines evaluate the Hilbert transform on a **uniform** frequency grid via
FFT. That is fast and exact for band-limited data, but it cannot simultaneously
resolve structure spanning many decades: a Djordjevic-Sarkar model with poles from
1 kHz to 1 THz has low-frequency structure far below one grid step no matter how
large the grid is made.

The practical consequence, measured on the test suite:

===============================  ==========================
Model                            Typical residual
===============================  ==========================
Single Debye pole                ~3e-5
Cole-Cole                        ~2e-4
Djordjevic-Sarkar (9 decades)    ~1e-2
Constant Dk/Df (non-causal)      ~1.0
Real-only roughness multiplier   ~1.0
===============================  ==========================

The Djordjevic-Sarkar figure is the worst case and is resolution-limited rather
than physics-limited: its poles reach down to 1 kHz, which is roughly 1e-5 of a
grid step when the grid also has to reach 1 THz. Enlarging the grid does not help,
because the constraint is the *ratio* of the extremes, not the point count.

So these functions are **detectors, not precision instruments**. The separation
between a causal and a non-causal model is around two orders of magnitude, which
makes the default tolerance of 5% a comfortable discriminator, but a residual of
0.5% should not be read as "0.5% non-causal" -- it is the noise floor of the method.

Note also that the analytic models in :mod:`fieldsolver.materials.dielectric` are
causal *by construction*, being superpositions of Debye poles. The numerical check
earns its place on fitted models, on user-supplied tabulated data, and above all on
roughness-corrected surface impedance, where causality is easy to break by accident.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.signal import hilbert

__all__ = [
    "CausalityReport",
    "kramers_kronig_residual",
    "minimum_phase_residual",
]

#: Grid points per decade below the assessed band, so the low edge is resolved.
_RESOLUTION_FACTOR = 10.0

#: How far above the assessed band to extend before truncating, as a multiple.
#: Must clear the *model's own* dispersion, not merely the assessed band: a
#: Djordjevic-Sarkar laminate carries poles up to ~1 THz, and truncating below that
#: leaves real dispersion outside the integral and inflates the residual sevenfold.
#: Raising this to 100 costs only a larger FFT and is what makes the default
#: tolerance meaningful. Override via ``f_max`` for models dispersive above it.
_TRUNCATION_FACTOR = 100.0

#: Refuse to allocate beyond this many grid points (~270 MB of float64).
_MAX_POINTS = 2**25


@dataclass(frozen=True)
class CausalityReport:
    """Outcome of a causality check.

    Attributes
    ----------
    frequencies
        Frequencies [Hz] over which the residual was assessed.
    given
        The quantity as the model supplies it.
    reconstructed
        The same quantity rebuilt from its Hilbert-transform partner.
    max_residual, rms_residual
        Max and RMS difference, normalised by the peak magnitude of ``given``
        across the assessed band.
    tolerance
        Threshold applied to ``max_residual``.
    n_points
        Grid size used.
    """

    frequencies: np.ndarray
    given: np.ndarray
    reconstructed: np.ndarray
    max_residual: float
    rms_residual: float
    tolerance: float
    n_points: int

    @property
    def is_causal(self) -> bool:
        return self.max_residual <= self.tolerance

    def __bool__(self) -> bool:
        return self.is_causal

    def __str__(self) -> str:
        verdict = "CAUSAL" if self.is_causal else "NOT CAUSAL"
        return (
            f"{verdict}: max residual {self.max_residual:.3e} "
            f"(rms {self.rms_residual:.3e}) against tolerance {self.tolerance:.3e}, "
            f"assessed over {self.frequencies[0]:.3e}-{self.frequencies[-1]:.3e} Hz "
            f"on {self.n_points} points"
        )


# ================================================================================


def _build_grid(
    f_lo: float, f_hi: float, n_points: int | None, f_max: float | None = None
) -> np.ndarray:
    """Two-sided uniform angular-frequency grid covering the assessed band.

    Sized so that the grid step resolves ``f_lo`` and the band extends well past
    ``f_hi`` before truncation. Both matter: too coarse and the low edge is
    unresolved, too narrow and the truncated tail of the integral biases the result.
    """
    if f_lo <= 0.0:
        raise ValueError(f"lower assessment frequency must be positive, got {f_lo}")
    if f_hi <= f_lo:
        raise ValueError(f"f_hi ({f_hi}) must exceed f_lo ({f_lo})")

    if f_max is None:
        f_max = _TRUNCATION_FACTOR * f_hi
    elif f_max <= f_hi:
        raise ValueError(
            f"f_max ({f_max}) must exceed f_hi ({f_hi}); the grid has to extend "
            f"beyond the assessed band for the integral tail to be captured"
        )

    if n_points is None:
        required = 2.0 * f_max * _RESOLUTION_FACTOR / f_lo
        n_points = 1 << max(8, math.ceil(math.log2(required)))

    if n_points > _MAX_POINTS:
        raise ValueError(
            f"assessing {f_lo:g}-{f_hi:g} Hz needs {n_points} grid points, above the "
            f"{_MAX_POINTS} cap. The uniform grid must resolve the low edge while "
            f"reaching well past the high edge, so the cost grows with the *ratio* "
            f"f_hi/f_lo. Narrow the assessed band -- checking a few decades at a "
            f"time is equally conclusive."
        )

    return np.linspace(-2.0 * np.pi * f_max, 2.0 * np.pi * f_max, n_points)


def _positive_frequencies(omega: np.ndarray) -> np.ndarray:
    """Frequencies [Hz] at which to evaluate, with zero nudged off the singularity."""
    f = np.abs(omega) / (2.0 * np.pi)
    nonzero = f[f > 0.0]
    if nonzero.size:
        f = np.where(f > 0.0, f, nonzero.min() * 1e-6)
    return f


# ================================================================================


def kramers_kronig_residual(
    permittivity: Callable[[np.ndarray], np.ndarray],
    f_lo: float,
    f_hi: float,
    tolerance: float = 0.05,
    n_points: int | None = None,
    f_max: float | None = None,
) -> CausalityReport:
    """Check that a complex permittivity satisfies the Kramers-Kronig relations.

    Reconstructs ``eps''`` from ``eps'`` by Hilbert transform and compares it with
    the ``eps''`` the model actually supplies. The reconstruction direction is chosen
    deliberately: ``eps' - eps_inf`` decays faster at high frequency than ``eps''``
    does, so truncating the grid biases this direction least.

    Parameters
    ----------
    permittivity
        Callable taking an array of frequencies [Hz] and returning complex relative
        permittivity in the ``eps' - j*eps''`` convention. A
        :class:`~fieldsolver.materials.dielectric.DielectricModel` instance's
        ``permittivity`` method fits directly.
    f_lo, f_hi
        Band over which to assess the residual [Hz]. Cost grows with the ratio
        ``f_hi/f_lo``; two or three decades at a time is plenty.
    tolerance
        Threshold on the normalised max residual. The default of 5% sits roughly
        an order of magnitude above the method's noise floor and two below a
        genuine violation. See the module docstring.
    n_points
        Grid size. Chosen automatically when omitted.
    f_max
        Upper truncation frequency [Hz]. Defaults to 100x ``f_hi``, which clears the
        dispersion of every model in this package. Raise it for a material whose
        relaxations extend higher, or the discarded tail will inflate the residual.

    Returns
    -------
    A :class:`CausalityReport`, which is truthy when the model passes.

    Examples
    --------
    >>> from fieldsolver.materials.dielectric import Debye, ConstantDielectric
    >>> bool(kramers_kronig_residual(Debye(3.0, 1.5, 1e-10).permittivity, 1e8, 1e10))
    True
    >>> bool(kramers_kronig_residual(ConstantDielectric(4.3, 0.02).permittivity, 1e8, 1e10))
    False
    """
    if tolerance <= 0.0:
        raise ValueError(f"tolerance must be positive, got {tolerance}")

    omega = _build_grid(f_lo, f_hi, n_points, f_max)
    eps = np.asarray(permittivity(_positive_frequencies(omega)), dtype=complex)

    eps_real = np.real(eps)
    # eps'' is odd in omega; the model is only evaluated at |omega|, so restore the
    # sign explicitly rather than relying on the model to handle negative input.
    eps_imag = -np.imag(eps) * np.sign(omega)

    # Subtracting the high-frequency value costs nothing analytically -- the
    # principal-value integral of a constant vanishes -- but it removes the pedestal
    # that would otherwise dominate the truncation error.
    reconstructed = np.imag(hilbert(eps_real - eps_real[-1]))

    f = np.abs(omega) / (2.0 * np.pi)
    band = (f >= f_lo) & (f <= f_hi) & (omega > 0.0)
    if not np.any(band):
        raise ValueError(
            f"no grid points fell inside {f_lo:g}-{f_hi:g} Hz; the band is too "
            f"narrow for the chosen grid"
        )

    given = eps_imag[band]
    rebuilt = reconstructed[band]
    scale = np.abs(given).max()
    if scale == 0.0:
        # A perfectly lossless material is trivially causal; nothing to compare.
        scale = 1.0

    difference = np.abs(rebuilt - given)
    return CausalityReport(
        frequencies=f[band],
        given=given,
        reconstructed=rebuilt,
        max_residual=float(difference.max() / scale),
        rms_residual=float(np.sqrt(np.mean(difference**2)) / scale),
        tolerance=tolerance,
        n_points=omega.size,
    )


# ================================================================================


def minimum_phase_residual(
    response: Callable[[np.ndarray], np.ndarray],
    f_lo: float,
    f_hi: float,
    tolerance: float = 0.05,
    n_points: int | None = None,
    f_max: float | None = None,
) -> CausalityReport:
    """Check that a multiplicative correction is minimum phase.

    For a causal, stable, minimum-phase response the phase is determined by the
    magnitude: ``arg H(omega) = -Hilbert[ln |H(omega)|]``. This is the right test for
    a *correction factor* rather than a susceptibility, and in particular for the
    conductor roughness factor.

    Why it matters for roughness: the textbook Hammerstad and Huray corrections are
    usually written as a real multiplier on surface resistance. Applied that way they
    add loss with no added phase, which is not causal -- the extra dissipation must be
    accompanied by extra reactance. A correction that passes this check has the
    matching phase, and will reproduce measured loss and measured delay together
    rather than one at the expense of the other.

    Parameters
    ----------
    response
        Callable taking frequencies [Hz] and returning the complex correction. Must
        be non-zero across the grid, since the check works on ``ln|H|``.
    f_lo, f_hi
        Assessment band [Hz].
    tolerance
        Threshold on the normalised max phase residual, in radians relative to the
        peak phase magnitude.
    n_points
        Grid size; chosen automatically when omitted.
    f_max
        Upper truncation frequency [Hz]; defaults to 100x ``f_hi``.

    Returns
    -------
    A :class:`CausalityReport` comparing supplied against reconstructed phase.
    """
    if tolerance <= 0.0:
        raise ValueError(f"tolerance must be positive, got {tolerance}")

    omega = _build_grid(f_lo, f_hi, n_points, f_max)
    values = np.asarray(response(_positive_frequencies(omega)), dtype=complex)

    if np.any(values == 0.0):
        raise ValueError(
            "the response vanishes somewhere on the grid, so ln|H| is undefined; a "
            "minimum-phase check cannot be applied to a response with zeros"
        )

    # |H| is even and arg(H) is odd, so build both from the magnitude at |omega|.
    log_magnitude = np.log(np.abs(values))
    phase_given = np.angle(values) * np.sign(omega)

    phase_rebuilt = -np.imag(hilbert(log_magnitude - log_magnitude[-1]))

    f = np.abs(omega) / (2.0 * np.pi)
    band = (f >= f_lo) & (f <= f_hi) & (omega > 0.0)
    if not np.any(band):
        raise ValueError(
            f"no grid points fell inside {f_lo:g}-{f_hi:g} Hz; the band is too "
            f"narrow for the chosen grid"
        )

    given = phase_given[band]
    rebuilt = phase_rebuilt[band]
    scale = max(float(np.abs(given).max()), float(np.abs(rebuilt).max()))
    if scale == 0.0:
        scale = 1.0  # A constant real correction has no phase to get wrong.

    difference = np.abs(rebuilt - given)
    return CausalityReport(
        frequencies=f[band],
        given=given,
        reconstructed=rebuilt,
        max_residual=float(difference.max() / scale),
        rms_residual=float(np.sqrt(np.mean(difference**2)) / scale),
        tolerance=tolerance,
        n_points=omega.size,
    )
