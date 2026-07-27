"""Published closed-form impedance formulas, transcribed for use as test oracles.

These are the curve-fitted approximations this project exists to replace. They appear
here and nowhere else in the repository: design rule 4 keeps fitted formulas out of
the physics path entirely, so their only job is to catch a solver that has gone
grossly wrong in a way the analytic coax cannot see -- a sign error in the fringing
field, a mask that loads the wrong side, a reference plane at the wrong depth.

What they can and cannot prove
------------------------------
Each formula is a fit to a *zero-thickness rectangular strip in a homogeneous,
lossless, isotropic dielectric*. A real cross-section is none of those things, so a
few percent of disagreement with the solver is the expected result and is not
evidence that either is wrong. What these tests establish is that the solver lands in
the right place, which is a genuinely useful thing to know and is not established
anywhere else in the suite: the coaxial oracle exercises cylindrical geometry with no
free surface, and cannot detect an error that only shows up when a field is allowed
to fringe.

The one comparison here that *is* tight is against
:func:`tests.analytic.exact.stripline_zero_thickness_impedance`, which is not a fit
at all but the exact Schwarz-Christoffel result. That one carries a 1% assertion; the
fits carry looser ones, chosen from their own stated validity rather than from what
the solver happens to produce.

Provenance
----------
Design rule 5 asks for transcription from primary sources with the citation attached.
The citations are below and the forms are the ones universally reproduced from them,
but the printed pages were **not** to hand when this was written. Before treating any
number here as authoritative, check against:

- IPC-2141A, *Controlled Impedance Circuit Boards and High Speed Logic Design*,
  IPC, March 2004 -- the surface-microstrip and symmetric-stripline equations, and
  the validity windows quoted with them.
- E. Hammerstad, "Equations for Microstrip Circuit Design", *Proc. 5th European
  Microwave Conference*, Hamburg, 1975, pp. 268-272 -- the microstrip synthesis
  equations and the effective-permittivity expression.

Each function states its own validity window and refuses input outside it, so a
future geometry change cannot quietly start comparing against an extrapolated fit.
"""

from __future__ import annotations

import math

from fieldsolver.units import ETA0

__all__ = [
    "hammerstad_microstrip",
    "ipc2141_microstrip_impedance",
    "ipc2141_stripline_impedance",
]


def ipc2141_microstrip_impedance(w: float, h: float, t: float, eps_r: float) -> float:
    """IPC-2141A surface microstrip characteristic impedance [ohm].

    ``Z0 = (87 / sqrt(eps_r + 1.41)) * ln(5.98 h / (0.8 w + t))``

    The ``0.8 w + t`` grouping is the whole of its thickness handling: a trace is
    treated as an equivalent wider zero-thickness strip. That is why the formula
    carries no notion of etch factor, plating, or solder mask, all three of which
    move a real trace by more than the formula's own quoted accuracy.

    Parameters
    ----------
    w
        Trace width [m].
    h
        Dielectric thickness from trace to reference plane [m].
    t
        Trace thickness [m].
    eps_r
        Relative permittivity of the substrate.

    Raises
    ------
    ValueError
        Outside the published validity window ``0.1 < w/h < 3.0`` and
        ``1 < eps_r < 15``, where the fit was never claimed to hold.

    Examples
    --------
    A 5 mil trace on 8 mil of FR-4:

    >>> round(ipc2141_microstrip_impedance(127e-6, 203e-6, 35e-6, 4.3), 2)
    79.54
    """
    _require_positive(w=w, h=h, eps_r=eps_r)
    if t < 0.0:
        raise ValueError(f"trace thickness cannot be negative, got {t}")
    _require_range("w/h", w / h, 0.1, 3.0)
    _require_range("eps_r", eps_r, 1.0, 15.0)

    return 87.0 / math.sqrt(eps_r + 1.41) * math.log(5.98 * h / (0.8 * w + t))


def ipc2141_stripline_impedance(w: float, b: float, t: float, eps_r: float) -> float:
    """IPC-2141A symmetric stripline characteristic impedance [ohm].

    ``Z0 = (60 / sqrt(eps_r)) * ln(4 b / (0.67 pi (0.8 w + t)))``

    ``b`` is the full plate-to-plate separation, with the trace centred between them.
    The validity window is narrow -- it is a *narrow-strip* fit, and it degrades
    quickly as the strip widens, which is exactly where controlled-impedance work
    tends to sit.

    Parameters
    ----------
    w
        Trace width [m].
    b
        Plate-to-plate separation [m].
    t
        Trace thickness [m].
    eps_r
        Relative permittivity of the (homogeneous) fill.

    Raises
    ------
    ValueError
        Outside the published window ``w/(b - t) < 0.35`` and ``t/b < 0.25``.

    Examples
    --------
    >>> round(ipc2141_stripline_impedance(127e-6, 1.0e-3, 35e-6, 4.3), 2)
    76.18
    """
    _require_positive(w=w, b=b, eps_r=eps_r)
    if t < 0.0:
        raise ValueError(f"trace thickness cannot be negative, got {t}")
    if t >= b:
        raise ValueError(f"trace thickness {t} does not fit between plates {b} apart")
    _require_range("w/(b - t)", w / (b - t), 0.0, 0.35)
    # t = 0 is the formula's own idealisation, not an extrapolation of it.
    _require_range("t/b", t / b, -1e-15, 0.25)

    return 60.0 / math.sqrt(eps_r) * math.log(4.0 * b / (0.67 * math.pi * (0.8 * w + t)))


def hammerstad_microstrip(w: float, h: float, eps_r: float) -> tuple[float, float]:
    """Hammerstad's microstrip impedance [ohm] and effective permittivity.

    A considerably better fit than IPC-2141 -- it is the basis of most modern
    microstrip synthesis -- and unlike IPC-2141 it reports the effective permittivity,
    which is the more sensitive of the two quantities to compare a solver against.
    Zero-thickness strip:

    ``eps_eff = (eps_r + 1)/2 + (eps_r - 1)/2 * F(u)``, ``u = w/h``

    with ``F(u) = (1 + 12/u)^(-1/2)`` for ``u >= 1``, and the same plus
    ``0.04 (1 - u)^2`` for ``u <= 1``; then

    ``Z0 = (eta0 / (2 pi sqrt(eps_eff))) ln(8/u + u/4)``          for ``u <= 1``
    ``Z0 = (eta0 / sqrt(eps_eff)) / (u + 1.393 + 0.667 ln(u + 1.444))``  for ``u >= 1``

    The two impedance branches disagree by about 0.4% where they meet at ``u = 1``.
    That discontinuity is a real property of the published piecewise fit, not a
    transcription error, and it is asserted in the tests so that nobody later
    "corrects" it.

    Returns
    -------
    ``(Z0, eps_eff)``

    Raises
    ------
    ValueError
        Outside ``0.05 <= w/h <= 20``, beyond which the fit is not claimed to hold.

    Examples
    --------
    >>> z0, eps_eff = hammerstad_microstrip(127e-6, 203e-6, 4.3)
    >>> round(z0, 2), round(eps_eff, 4)
    (88.25, 3.0265)
    """
    _require_positive(w=w, h=h, eps_r=eps_r)
    u = w / h
    _require_range("w/h", u, 0.05, 20.0, inclusive=True)

    eps_eff = (eps_r + 1.0) / 2.0 + (eps_r - 1.0) / 2.0 / math.sqrt(1.0 + 12.0 / u)
    if u <= 1.0:
        eps_eff += (eps_r - 1.0) / 2.0 * 0.04 * (1.0 - u) ** 2
        z0 = ETA0 / (2.0 * math.pi * math.sqrt(eps_eff)) * math.log(8.0 / u + u / 4.0)
    else:
        z0 = (
            ETA0
            / math.sqrt(eps_eff)
            / (u + 1.393 + 0.667 * math.log(u + 1.444))
        )
    return z0, eps_eff


# ================================================================================


def _require_positive(**quantities: float) -> None:
    for name, value in quantities.items():
        if value <= 0.0:
            raise ValueError(f"{name} must be positive, got {value}")


def _require_range(
    name: str, value: float, low: float, high: float, inclusive: bool = False
) -> None:
    """Refuse to evaluate a fit outside the window its authors validated it over.

    Extrapolating a curve fit produces a number with no error bar, which in a test
    oracle is worse than no number at all.
    """
    ok = low <= value <= high if inclusive else low < value < high
    if not ok:
        bracket = "[]" if inclusive else "()"
        raise ValueError(
            f"{name} = {value:.4g} lies outside the published validity window "
            f"{bracket[0]}{low}, {high}{bracket[1]}; this fit was never claimed to "
            f"hold there and extrapolating it would make a meaningless oracle"
        )
