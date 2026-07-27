"""Frequency-dependent complex permittivity models for PCB laminates.

Sign convention: time dependence ``exp(+j*omega*t)``, so

    eps_r(omega) = eps' - j*eps'',     eps'' >= 0 for a passive material
    tan(delta)   = eps'' / eps'

Why this module is not just ``eps_r = 4.3, tan_d = 0.02``
--------------------------------------------------------
A constant Dk with a constant loss tangent is **not causal**. Kramers-Kronig ties
the real and imaginary parts of any physically realisable response together: a
material cannot absorb energy across a band without its permittivity varying across
that band. Feeding a constant-Dk/Df model into a broadband simulation produces a
channel whose step response begins before the step arrives, and forces the fitted
Dk and the fitted loss to disagree with measurement at opposite ends of the band.

The physically sound models here are all built from Debye relaxations, which are
causal by construction: each pole ``1/(1 + j*omega*tau)`` is analytic in the lower
half plane. :class:`ConstantDielectric` is provided only so that the error it
introduces can be *measured* -- it is flagged non-causal and the test suite asserts
that it fails the Kramers-Kronig check that every other model passes.

Choosing a model
----------------

============================  ==================================================
:class:`DjordjevicSarkar`     Default for FR-4-class laminates. Near-flat Df over
                              decades from one (Dk, Df) datasheet point.
:class:`MultipoleDebye`       When several measured (Dk, Df) points must be fitted.
:class:`Debye`                A single physical relaxation; rarely a whole laminate.
:class:`ColeCole`             Broadened relaxation, for PTFE-class materials.
:class:`ConstantDielectric`   Comparison and regression against naive tools only.
============================  ==================================================
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import nnls

__all__ = [
    "ColeCole",
    "ConstantDielectric",
    "Debye",
    "DielectricModel",
    "DjordjevicSarkar",
    "MultipoleDebye",
]


class DielectricModel(abc.ABC):
    """Base class for a complex relative permittivity ``eps_r(f)``.

    Subclasses implement :meth:`permittivity`; everything else derives from it.
    """

    #: False for models known to violate Kramers-Kronig. Checked by the test suite.
    is_causal: bool = True

    @abc.abstractmethod
    def permittivity(self, f_hz):
        """Complex relative permittivity ``eps' - j*eps''`` at the given frequency."""

    # ----------------------------------------------------------------------------

    def dk(self, f_hz):
        """Real relative permittivity ``eps'`` -- the "Dk" of a datasheet."""
        return np.real(self.permittivity(f_hz))

    def loss_tangent(self, f_hz):
        """Loss tangent ``eps''/eps'`` -- the "Df" of a datasheet."""
        eps = self.permittivity(f_hz)
        # Adding zero normalises -0.0 to 0.0. A lossless material otherwise reports
        # its Df as "-0.00000", which reads as a bug rather than as zero loss.
        return -np.imag(eps) / np.real(eps) + 0.0

    def df(self, f_hz):
        """Alias for :meth:`loss_tangent`, matching laminate datasheet terminology."""
        return self.loss_tangent(f_hz)

    def conductivity(self, f_hz):
        """Equivalent dielectric conductivity ``sigma = omega * eps0 * eps''`` [S/m].

        This is what enters the shunt conductance ``G`` of the transmission line.
        """
        from ..units import EPS0

        omega = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
        return omega * EPS0 * (-np.imag(self.permittivity(f_hz)))

    def summary(self, f_hz: float = 1e9) -> str:
        """Human-readable Dk/Df at a reference frequency.

        Deliberately separate from ``__repr__``: the dataclass repr shows the
        constructor parameters and round-trips, which is what a debugger wants,
        whereas nobody reasons in terms of ``eps_inf`` and ``delta_eps``.
        """
        return (
            f"{type(self).__name__}: Dk={self.dk(f_hz):.4f}, Df={self.df(f_hz):.5f} "
            f"@ {f_hz / 1e9:g} GHz"
        )


# ================================================================================


@dataclass(frozen=True)
class ConstantDielectric(DielectricModel):
    """Frequency-independent Dk and Df. **Not causal** -- for comparison only.

    Included so that the error introduced by the naive assumption can be quantified
    against the causal models, and so that results from tools which make this
    assumption can be reproduced deliberately. The test suite asserts that this
    model fails the Kramers-Kronig check.

    Parameters
    ----------
    dk_value
        Real relative permittivity.
    df_value
        Loss tangent.
    """

    dk_value: float
    df_value: float = 0.0

    is_causal = False

    def __post_init__(self) -> None:
        if self.dk_value < 1.0:
            raise ValueError(f"Dk must be at least 1, got {self.dk_value}")
        if self.df_value < 0.0:
            raise ValueError(f"Df must be non-negative for a passive material, got {self.df_value}")

    def permittivity(self, f_hz):
        shape = np.shape(f_hz)
        value = complex(self.dk_value, -self.dk_value * self.df_value)
        return np.full(shape, value, dtype=complex) if shape else value


# ================================================================================


@dataclass(frozen=True)
class Debye(DielectricModel):
    """Single-pole Debye relaxation.

    ``eps_r(omega) = eps_inf + delta_eps / (1 + j*omega*tau)``

    Causal by construction: the pole lies at ``omega = j/tau``, in the upper half
    plane for this sign convention, so the impulse response vanishes for t < 0.

    Parameters
    ----------
    eps_inf
        High-frequency limit of ``eps'``.
    delta_eps
        Relaxation strength ``eps_static - eps_inf``. Must be non-negative for
        passivity.
    tau
        Relaxation time [s]. Loss peaks at ``omega = 1/tau``.
    """

    eps_inf: float
    delta_eps: float
    tau: float

    def __post_init__(self) -> None:
        if self.eps_inf < 1.0:
            raise ValueError(f"eps_inf must be at least 1, got {self.eps_inf}")
        if self.delta_eps < 0.0:
            raise ValueError(
                f"delta_eps must be non-negative for a passive material, "
                f"got {self.delta_eps}"
            )
        if self.tau <= 0.0:
            raise ValueError(f"relaxation time must be positive, got {self.tau}")

    def permittivity(self, f_hz):
        omega = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
        result = self.eps_inf + self.delta_eps / (1.0 + 1j * omega * self.tau)
        return result if np.ndim(f_hz) else complex(result)


# ================================================================================


@dataclass(frozen=True)
class MultipoleDebye(DielectricModel):
    """Sum of Debye relaxations, ``eps_inf + sum_k delta_eps_k/(1 + j*omega*tau_k)``.

    Causal and passive provided every ``delta_eps_k >= 0``, which
    :meth:`fit_to_measurements` guarantees by construction.

    Parameters
    ----------
    eps_inf
        High-frequency limit.
    poles
        Sequence of ``(delta_eps, tau)`` pairs.
    """

    eps_inf: float
    poles: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        if self.eps_inf < 1.0:
            raise ValueError(f"eps_inf must be at least 1, got {self.eps_inf}")
        if not self.poles:
            raise ValueError("at least one Debye pole is required")
        for delta_eps, tau in self.poles:
            if delta_eps < 0.0:
                raise ValueError(
                    f"every delta_eps must be non-negative for passivity, got {delta_eps}"
                )
            if tau <= 0.0:
                raise ValueError(f"every relaxation time must be positive, got {tau}")

    def permittivity(self, f_hz):
        omega = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
        result = np.full(np.shape(omega), self.eps_inf, dtype=complex)
        for delta_eps, tau in self.poles:
            result = result + delta_eps / (1.0 + 1j * omega * tau)
        return result if np.ndim(f_hz) else complex(result)

    # ----------------------------------------------------------------------------

    @classmethod
    def fit_to_measurements(
        cls,
        f_hz,
        dk,
        df,
        n_poles: int = 12,
        decades_margin: float = 1.0,
    ) -> "MultipoleDebye":
        """Fit a causal multipole Debye model to measured (Dk, Df) data.

        The relaxation times are *fixed* on a logarithmic grid spanning the
        measurement band, leaving only ``eps_inf`` and the pole strengths as
        unknowns. The model is then linear in those unknowns, so the fit is a
        non-negative least squares problem rather than a general nonlinear one.

        This matters for robustness and for physics. A nonlinear fit over the
        ``tau_k`` is easy to start outside its basin of attraction and can converge
        to negative strengths, which would produce a model that *generates* energy.
        Constraining ``delta_eps_k >= 0`` via NNLS makes passivity and causality
        structural properties of the result rather than something to check afterwards.

        Parameters
        ----------
        f_hz
            Measurement frequencies [Hz].
        dk
            Measured real permittivity at each frequency.
        df
            Measured loss tangent at each frequency.
        n_poles
            Number of relaxation times. More poles fit better but can overfit
            noisy data; 10-15 across a few decades is usually ample.
        decades_margin
            How far beyond the measurement band, in decades, to place the outermost
            poles. Poles outside the band capture dispersion that is still rolling
            in at the edges; without them the fit distorts near its endpoints.

        Returns
        -------
        A :class:`MultipoleDebye` reproducing the data.
        """
        f = np.atleast_1d(np.asarray(f_hz, dtype=float))
        dk_arr = np.atleast_1d(np.asarray(dk, dtype=float))
        df_arr = np.atleast_1d(np.asarray(df, dtype=float))

        if not (f.shape == dk_arr.shape == df_arr.shape):
            raise ValueError(
                f"f_hz, dk and df must have matching shapes, got "
                f"{f.shape}, {dk_arr.shape}, {df_arr.shape}"
            )
        if np.any(f <= 0):
            raise ValueError("measurement frequencies must be positive")
        if n_poles < 1:
            raise ValueError(f"need at least one pole, got {n_poles}")

        omega = 2.0 * np.pi * f
        eps_real_target = dk_arr
        eps_imag_target = dk_arr * df_arr  # eps'' = Dk * Df, positive

        # Relaxation times spanning the band with margin, in angular frequency.
        lo = np.log10(omega.min()) - decades_margin
        hi = np.log10(omega.max()) + decades_margin
        taus = 1.0 / np.logspace(lo, hi, n_poles)

        # Unknowns x = [eps_inf, delta_eps_0, ... delta_eps_{n-1}], all >= 0.
        # Real part:  eps' = eps_inf + sum_k d_k / (1 + (w tau_k)^2)
        # Imag part:  eps'' =           sum_k d_k * w tau_k / (1 + (w tau_k)^2)
        wt = omega[:, None] * taus[None, :]
        denom = 1.0 + wt**2
        a_real = np.column_stack([np.ones_like(omega), 1.0 / denom])
        a_imag = np.column_stack([np.zeros_like(omega), wt / denom])

        # Balance the two blocks: eps'' is ~100x smaller than eps', so without
        # scaling the fit would optimise Dk and ignore the loss entirely.
        scale_real = 1.0 / max(np.mean(np.abs(eps_real_target)), 1e-30)
        scale_imag = 1.0 / max(np.mean(np.abs(eps_imag_target)), 1e-30)

        a = np.vstack([a_real * scale_real, a_imag * scale_imag])
        b = np.concatenate([eps_real_target * scale_real, eps_imag_target * scale_imag])

        solution, _residual = nnls(a, b)
        eps_inf = float(solution[0])
        strengths = solution[1:]

        # Drop poles the fit did not use, so the model stays compact.
        keep = strengths > strengths.max() * 1e-9 if strengths.max() > 0 else strengths > 0
        poles = tuple(
            (float(d), float(t)) for d, t in zip(strengths[keep], taus[keep])
        )
        if not poles:
            raise ValueError(
                "fit produced no active poles; the data may be lossless, in which "
                "case a constant permittivity is the correct model"
            )

        # eps_inf below 1 is unphysical and can occur if the data is noisy or the
        # band is too narrow to constrain it.
        if eps_inf < 1.0:
            eps_inf = 1.0

        return cls(eps_inf=eps_inf, poles=poles)


# ================================================================================


@dataclass(frozen=True)
class DjordjevicSarkar(DielectricModel):
    """Wideband Debye model -- the workhorse for FR-4-class laminates.

    ``eps_r(omega) = eps_inf + (delta_eps / ln(w2/w1)) * ln((w2 + j*omega)/(w1 + j*omega))``

    This is the continuum limit of infinitely many Debye poles distributed uniformly
    in ``ln(tau)`` between ``1/w2`` and ``1/w1``. That distribution is what produces
    the behaviour real laminates show and a single Debye pole cannot: an almost
    constant loss tangent across many decades, paired with a Dk that falls slowly and
    logarithmically. Inside the band,

        eps''  ->  (delta_eps / ln(w2/w1)) * pi/2      (constant)
        eps'   ->  eps_inf + (delta_eps / ln(w2/w1)) * ln(w2/omega)

    Causal by construction, being a superposition of Debye poles.

    Prefer :meth:`from_dk_df`, which takes the numbers actually printed on a
    laminate datasheet.

    Parameters
    ----------
    eps_inf
        High-frequency limit of the pole continuum.
    delta_eps
        Total relaxation strength spread across the band.
    f1, f2
        Lower and upper band edges [Hz] of the pole distribution. These bound the
        region of near-constant loss and should bracket the frequencies of interest
        generously.
    """

    eps_inf: float
    delta_eps: float
    f1: float = 1e3
    f2: float = 1e12

    def __post_init__(self) -> None:
        if self.eps_inf < 1.0:
            raise ValueError(f"eps_inf must be at least 1, got {self.eps_inf}")
        if self.delta_eps < 0.0:
            raise ValueError(
                f"delta_eps must be non-negative for a passive material, "
                f"got {self.delta_eps}"
            )
        if self.f1 <= 0.0 or self.f2 <= 0.0:
            raise ValueError(f"band edges must be positive, got f1={self.f1}, f2={self.f2}")
        if self.f2 <= self.f1:
            raise ValueError(f"f2 must exceed f1, got f1={self.f1}, f2={self.f2}")

    def permittivity(self, f_hz):
        omega = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
        w1 = 2.0 * np.pi * self.f1
        w2 = 2.0 * np.pi * self.f2
        result = self.eps_inf + (self.delta_eps / np.log(w2 / w1)) * np.log(
            (w2 + 1j * omega) / (w1 + 1j * omega)
        )
        return result if np.ndim(f_hz) else complex(result)

    # ----------------------------------------------------------------------------

    @classmethod
    def from_dk_df(
        cls,
        dk: float,
        df: float,
        f_hz: float,
        f1: float = 1e3,
        f2: float = 1e12,
    ) -> "DjordjevicSarkar":
        """Build the model from a single datasheet (Dk, Df) point.

        This is the everyday entry point: a laminate datasheet quotes Dk and Df at
        one frequency (typically 1 GHz or 10 GHz), and this returns a causal
        broadband model passing exactly through that point.

        The inversion is exact, not fitted. Writing ``A = delta_eps/ln(w2/w1)``, the
        model's parts at ``omega0`` are

            eps'' = A * [atan(w0/w1) - atan(w0/w2)]
            eps'  = eps_inf + (A/2) * ln((w2^2 + w0^2)/(w1^2 + w0^2))

        so ``A`` follows from the required ``eps'' = dk*df``, and ``eps_inf`` from
        the required ``eps' = dk``.

        Parameters
        ----------
        dk
            Real relative permittivity at ``f_hz``.
        df
            Loss tangent at ``f_hz``.
        f_hz
            Frequency at which ``dk`` and ``df`` were specified [Hz].
        f1, f2
            Band edges of the pole distribution [Hz]. The defaults (1 kHz to 1 THz)
            comfortably bracket any PCB application. ``f_hz`` must lie inside.

        Examples
        --------
        >>> m = DjordjevicSarkar.from_dk_df(dk=4.3, df=0.020, f_hz=1e9)
        >>> round(m.dk(1e9), 9), round(m.df(1e9), 9)
        (4.3, 0.02)
        """
        if dk < 1.0:
            raise ValueError(f"Dk must be at least 1, got {dk}")
        if df < 0.0:
            raise ValueError(f"Df must be non-negative for a passive material, got {df}")
        if not (f1 < f_hz < f2):
            raise ValueError(
                f"the specification frequency {f_hz:g} Hz must lie inside the pole "
                f"band ({f1:g}, {f2:g}) Hz, or the model cannot reproduce it"
            )

        w0 = 2.0 * np.pi * f_hz
        w1 = 2.0 * np.pi * f1
        w2 = 2.0 * np.pi * f2

        a = dk * df / (np.arctan(w0 / w1) - np.arctan(w0 / w2))
        delta_eps = float(a * np.log(w2 / w1))
        eps_inf = float(dk - 0.5 * a * np.log((w2**2 + w0**2) / (w1**2 + w0**2)))

        if eps_inf < 1.0:
            raise ValueError(
                f"the requested (Dk={dk}, Df={df}) implies eps_inf={eps_inf:.4f} < 1, "
                f"which is unphysical. The loss is too large to spread over the band "
                f"{f1:g}-{f2:g} Hz; narrow the band or reduce Df."
            )

        return cls(eps_inf=eps_inf, delta_eps=delta_eps, f1=f1, f2=f2)


# ================================================================================


@dataclass(frozen=True)
class ColeCole(DielectricModel):
    """Cole-Cole relaxation: a Debye pole broadened by a distribution of times.

    ``eps_r(omega) = eps_inf + delta_eps / (1 + (j*omega*tau)^(1 - alpha))``

    ``alpha = 0`` recovers a pure Debye relaxation; larger ``alpha`` broadens and
    flattens the loss peak. Useful for PTFE-class and ceramic-filled materials whose
    loss is too broad for a single Debye pole but which do not need the full
    logarithmic continuum of :class:`DjordjevicSarkar`.

    Causal for ``0 <= alpha < 1``.

    Parameters
    ----------
    eps_inf
        High-frequency limit.
    delta_eps
        Relaxation strength.
    tau
        Central relaxation time [s].
    alpha
        Broadening exponent in [0, 1).
    """

    eps_inf: float
    delta_eps: float
    tau: float
    alpha: float = 0.0

    def __post_init__(self) -> None:
        if self.eps_inf < 1.0:
            raise ValueError(f"eps_inf must be at least 1, got {self.eps_inf}")
        if self.delta_eps < 0.0:
            raise ValueError(f"delta_eps must be non-negative, got {self.delta_eps}")
        if self.tau <= 0.0:
            raise ValueError(f"relaxation time must be positive, got {self.tau}")
        if not (0.0 <= self.alpha < 1.0):
            raise ValueError(f"alpha must lie in [0, 1), got {self.alpha}")

    def permittivity(self, f_hz):
        omega = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
        # (j*omega*tau)^(1-alpha) via the principal branch; omega > 0 keeps it on
        # the correct sheet.
        jwt = 1j * omega * self.tau
        result = self.eps_inf + self.delta_eps / (1.0 + jwt ** (1.0 - self.alpha))
        return result if np.ndim(f_hz) else complex(result)
