"""Conductor properties and surface impedance, including plating stacks.

The quantity that matters for loss is the **surface impedance** ``Zs``, the ratio of
tangential E to tangential H at the conductor surface. Its real part sets the AC
resistance and its imaginary part the internal inductance, and the two are not
independent -- they are tied by causality, which is why every routine here returns a
complex value rather than a resistance with the reactance bolted on later.

Three regimes, all handled exactly by :meth:`Conductor.surface_impedance`:

============================  ===========================================
Semi-infinite                 ``Zs = sqrt(j*omega*mu/sigma)``
Finite thickness ``t``        ``Zs = sqrt(j*omega*mu/sigma) * coth(gamma*t)``
Plating stack                 :class:`ConductorStack`, layered recursion
============================  ===========================================

The finite-thickness form is not a refinement of the semi-infinite one -- it is the
general answer, reducing to ``1/(sigma*t)`` (the DC sheet resistance) as ``t -> 0``
and to the semi-infinite form as ``t -> infinity``. Both limits are asserted in the
tests. Using the semi-infinite form on thin foil overestimates resistance badly at
low frequency, where the current has not yet been confined by skin effect.

Plating stacks matter more than they look
-----------------------------------------
An ENIG finish puts a few microns of electroless nickel-phosphorus between the copper
and the gold. Ni-P has resistivity around 70 uOhm*cm -- roughly 40x worse than copper
-- so once the skin depth shrinks to the plating thickness the current is running
mostly through the bad conductor, and insertion loss rises steeply. This is a real,
measurable effect on any ENIG board above a few GHz, and it is invisible to a solver
that models the trace as homogeneous copper.

Phosphorus content decides how bad it gets. High-phosphorus EN (10-12% P) is
essentially **non-magnetic**, whereas low-phosphorus deposits and pure nickel are
ferromagnetic with ``mu_r`` in the hundreds. Since skin depth scales as
``1/sqrt(mu_r)``, a ferromagnetic underlayer concentrates the current into a far
thinner sheet of an already-poor conductor. That is why RF fabrication specifies
high-phosphorus EN, and why ``mu_r`` is an explicit parameter here rather than
assumed to be 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..units import MU0

__all__ = [
    "ALUMINIUM",
    "ANNEALED_COPPER",
    "Conductor",
    "ConductorStack",
    "ELECTRODEPOSITED_COPPER",
    "GOLD",
    "IMMERSION_TIN",
    "NICKEL",
    "NICKEL_PHOSPHORUS_HIGH_P",
    "NICKEL_PHOSPHORUS_LOW_P",
    "SILVER",
    "enig_finish",
]


def _stable_tanh(z):
    """``tanh`` that does not overflow for large real argument.

    ``numpy.tanh`` raises an overflow warning once ``Re(z)`` exceeds a few hundred,
    which happens routinely: a 35 um foil at 40 GHz is well over a hundred skin
    depths thick. Beyond ``Re(z) = 20`` the result is 1 to within 4e-18, far below
    double precision, so it can simply be substituted.
    """
    z = np.asarray(z, dtype=complex)
    result = np.where(np.real(z) >= 0.0, 1.0 + 0.0j, -1.0 + 0.0j)
    small = np.abs(np.real(z)) < 20.0
    if np.any(small):
        result = np.asarray(result, dtype=complex)
        result[small] = np.tanh(z[small])
    return result


@dataclass(frozen=True)
class Conductor:
    """A homogeneous conductor.

    Parameters
    ----------
    name
        Human-readable identifier, used in reports.
    sigma_20c
        Conductivity [S/m] at 20 C.
    mu_r
        Relative permeability. 1.0 for all the non-magnetic metals used in PCB
        fabrication; only nickel-bearing finishes depart from it.
    alpha_per_k
        Temperature coefficient of resistance [1/K] at 20 C, used as
        ``sigma(T) = sigma_20 / (1 + alpha*(T - 20))``. Zero disables the
        correction.
    """

    name: str
    sigma_20c: float
    mu_r: float = 1.0
    alpha_per_k: float = 0.0

    def __post_init__(self) -> None:
        if self.sigma_20c <= 0.0:
            raise ValueError(f"conductivity must be positive, got {self.sigma_20c}")
        if self.mu_r <= 0.0:
            raise ValueError(f"relative permeability must be positive, got {self.mu_r}")

    # ----------------------------------------------------------------------------

    def conductivity(self, temperature_c: float = 20.0) -> float:
        """Conductivity [S/m] at the given temperature.

        Copper loses about 0.39% of its conductivity per kelvin, so a board running
        50 K above ambient has roughly 20% more conductor loss. That is not
        negligible against a link budget.
        """
        denominator = 1.0 + self.alpha_per_k * (temperature_c - 20.0)
        if denominator <= 0.0:
            raise ValueError(
                f"temperature {temperature_c} C drives conductivity negative for "
                f"{self.name}; the linear model is not valid this far from 20 C"
            )
        return self.sigma_20c / denominator

    def skin_depth(self, f_hz, temperature_c: float = 20.0):
        """Classical skin depth [m], ``sqrt(2/(omega*mu*sigma))``."""
        f = np.asarray(f_hz, dtype=float)
        if np.any(f <= 0):
            raise ValueError("skin depth is undefined at DC; frequency must be positive")
        omega = 2.0 * np.pi * f
        result = np.sqrt(
            2.0 / (omega * self.mu_r * MU0 * self.conductivity(temperature_c))
        )
        return result if np.ndim(f_hz) else float(result)

    def propagation_constant(self, f_hz, temperature_c: float = 20.0):
        """``gamma_c = sqrt(j*omega*mu*sigma)`` inside the conductor, ``(1+j)/delta``."""
        omega = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
        return np.sqrt(
            1j * omega * self.mu_r * MU0 * self.conductivity(temperature_c)
        )

    def intrinsic_impedance(self, f_hz, temperature_c: float = 20.0):
        """``eta_c = sqrt(j*omega*mu/sigma)``: surface impedance of a half-space.

        Equals ``(1 + j)/(sigma*delta)``, so resistance and reactance are equal --
        the signature of a good conductor in the strong skin-effect limit.
        """
        omega = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
        return np.sqrt(
            1j * omega * self.mu_r * MU0 / self.conductivity(temperature_c)
        )

    def dc_sheet_resistance(self, thickness: float, temperature_c: float = 20.0) -> float:
        """DC resistance per square [ohm], ``1/(sigma*t)``."""
        if thickness <= 0.0:
            raise ValueError(f"thickness must be positive, got {thickness}")
        return 1.0 / (self.conductivity(temperature_c) * thickness)

    def surface_impedance(
        self,
        f_hz,
        thickness: float | None = None,
        temperature_c: float = 20.0,
    ):
        """Complex surface impedance [ohm per square].

        Parameters
        ----------
        f_hz
            Frequency [Hz], scalar or array.
        thickness
            Conductor thickness [m]. ``None`` treats it as semi-infinite, which is
            accurate once the metal is several skin depths thick. A finite value
            assumes the far side is backed by insulator, so that all the current
            returns within this layer -- the correct condition for a PCB trace or a
            reference plane.
        temperature_c
            Conductor temperature.

        Notes
        -----
        The finite-thickness result is ``eta_c * coth(gamma_c * t)``. Its limits are
        both exact and both tested: ``1/(sigma*t)`` as ``t -> 0`` (pure DC sheet
        resistance, no skin effect) and ``eta_c`` as ``t -> infinity``.
        """
        eta = self.intrinsic_impedance(f_hz, temperature_c)
        if thickness is None:
            return eta
        if thickness <= 0.0:
            raise ValueError(f"thickness must be positive, got {thickness}")

        gamma = self.propagation_constant(f_hz, temperature_c)
        # coth = 1/tanh; the stable tanh keeps thick conductors from overflowing.
        return eta / _stable_tanh(gamma * thickness)

    def summary(self, f_hz: float = 1e9) -> str:
        return (
            f"{self.name}: sigma={self.sigma_20c:.3e} S/m, mu_r={self.mu_r:g}, "
            f"delta={self.skin_depth(f_hz) * 1e6:.3f} um @ {f_hz / 1e9:g} GHz"
        )


# ================================================================================
# Standard materials
# ================================================================================
#
# Conductivities are at 20 C. PCB practice quotes copper as 5.8e7 S/m, which is
# essentially the IACS 100% definition (5.8001e7); pure annealed bulk copper is a
# little higher at ~5.96e7, but foil never achieves that, so the IACS value is the
# realistic default.

ANNEALED_COPPER = Conductor(
    name="annealed copper", sigma_20c=5.80e7, mu_r=1.0, alpha_per_k=0.00393
)
"""Rolled annealed copper foil; the default for PCB conductors (IACS 100%)."""

ELECTRODEPOSITED_COPPER = Conductor(
    name="electrodeposited copper", sigma_20c=5.75e7, mu_r=1.0, alpha_per_k=0.00393
)
"""ED foil. Marginally less conductive than rolled; the difference is far smaller
than the effect of its much rougher matte side, which is handled separately in
:mod:`fieldsolver.materials.roughness`."""

GOLD = Conductor(name="gold", sigma_20c=4.10e7, mu_r=1.0, alpha_per_k=0.0034)
SILVER = Conductor(name="silver", sigma_20c=6.30e7, mu_r=1.0, alpha_per_k=0.0038)
ALUMINIUM = Conductor(name="aluminium", sigma_20c=3.77e7, mu_r=1.0, alpha_per_k=0.0039)
IMMERSION_TIN = Conductor(name="immersion tin", sigma_20c=8.70e6, mu_r=1.0, alpha_per_k=0.0045)

NICKEL = Conductor(name="nickel (electrolytic)", sigma_20c=1.43e7, mu_r=100.0, alpha_per_k=0.006)
"""Pure electrolytic nickel: ferromagnetic, with ``mu_r`` commonly quoted anywhere
from 100 to 600 and strongly dependent on field and processing. Avoid in RF stackups;
:data:`NICKEL_PHOSPHORUS_HIGH_P` is what an ENIG finish actually deposits."""

NICKEL_PHOSPHORUS_HIGH_P = Conductor(
    name="electroless Ni-P (high phosphorus)", sigma_20c=1.43e6, mu_r=1.0, alpha_per_k=0.0
)
"""High-phosphorus (10-12% P) electroless nickel, as used in RF-grade ENIG.

Conductivity corresponds to a resistivity of about 70 uOhm*cm -- some 40x worse than
copper. High-P deposits are amorphous and essentially **non-magnetic**, which is
precisely why RF fabrication specifies them: it keeps ``mu_r`` near 1 so the skin
depth stays as large as this poor conductor allows.
"""

NICKEL_PHOSPHORUS_LOW_P = Conductor(
    name="electroless Ni-P (low phosphorus)", sigma_20c=6.7e6, mu_r=50.0, alpha_per_k=0.0
)
"""Low-phosphorus (2-5% P) electroless nickel: more conductive than high-P but
**ferromagnetic**, which more than cancels the benefit at RF. ``mu_r`` here is a
representative figure and varies widely with deposit chemistry; treat it as a
starting point for a sensitivity study, not a datasheet value."""


def enig_finish(
    gold_thickness: float = 0.1e-6,
    nickel_thickness: float = 5.0e-6,
    nickel: Conductor = NICKEL_PHOSPHORUS_HIGH_P,
    base: Conductor = ANNEALED_COPPER,
) -> "ConductorStack":
    """Build a standard ENIG plating stack: gold over electroless nickel over copper.

    Typical thicknesses are 0.05-0.15 um of immersion gold over 3-6 um of electroless
    nickel. The gold is far thinner than a skin depth at any PCB frequency and
    contributes almost nothing; the nickel is what drives the loss.

    Parameters
    ----------
    gold_thickness, nickel_thickness
        Plating thicknesses [m].
    nickel
        Which electroless nickel to use. Defaults to high-phosphorus.
    base
        The copper underneath, treated as semi-infinite.
    """
    return ConductorStack(
        layers=((GOLD, gold_thickness), (nickel, nickel_thickness)),
        substrate=base,
    )


# ================================================================================


@dataclass(frozen=True)
class ConductorStack:
    """A plated conductor: layers of differing metal, outermost first.

    The surface impedance follows the same recursion as a cascade of transmission
    lines, because the equations are the same -- a wave entering the metal sees each
    layer as a lossy line of characteristic impedance ``eta_k`` and propagation
    constant ``gamma_k``. Working from the substrate outward,

        ``Z <- eta_k * (Z + eta_k*tanh(gamma_k*t_k)) / (eta_k + Z*tanh(gamma_k*t_k))``

    The recursion has the right degenerate behaviour throughout, all of it tested:
    a zero-thickness layer passes ``Z`` through unchanged, a layer matched to what is
    beneath it (``Z = eta_k``) returns ``eta_k``, and a layer many skin depths thick
    returns ``eta_k`` regardless of the substrate -- the far side has stopped
    participating.

    Parameters
    ----------
    layers
        ``(conductor, thickness)`` pairs, **outermost first** -- the order the field
        encounters them.
    substrate
        Semi-infinite backing beneath the layers, normally the base copper. ``None``
        means the stack is backed by insulator, so all current returns within the
        listed layers.
    """

    layers: tuple[tuple[Conductor, float], ...]
    substrate: Conductor | None = None

    def __post_init__(self) -> None:
        if not self.layers:
            raise ValueError("a conductor stack needs at least one layer")
        for conductor, thickness in self.layers:
            if thickness < 0.0:
                raise ValueError(
                    f"layer thickness must be non-negative, got {thickness} for "
                    f"{conductor.name}"
                )

    @property
    def total_thickness(self) -> float:
        """Total plated thickness [m], excluding the semi-infinite substrate."""
        return sum(thickness for _conductor, thickness in self.layers)

    def surface_impedance(self, f_hz, temperature_c: float = 20.0):
        """Complex surface impedance [ohm per square] seen from outside the stack."""
        shape = np.shape(np.asarray(f_hz, dtype=float))

        if self.substrate is not None:
            impedance = self.substrate.intrinsic_impedance(f_hz, temperature_c)
            impedance = np.broadcast_to(
                np.asarray(impedance, dtype=complex), shape
            ).astype(complex)
        else:
            # Insulator backing: no current beyond the stack, so the terminal
            # impedance is infinite. Handled explicitly below rather than with inf,
            # which would produce nan in the recursion.
            impedance = None

        for conductor, thickness in reversed(self.layers):
            eta = np.asarray(
                conductor.intrinsic_impedance(f_hz, temperature_c), dtype=complex
            )
            eta = np.broadcast_to(eta, shape).astype(complex)

            if thickness == 0.0:
                continue

            gamma = conductor.propagation_constant(f_hz, temperature_c)
            tanh_term = _stable_tanh(np.asarray(gamma, dtype=complex) * thickness)

            if impedance is None:
                # coth form: the open-circuit termination.
                impedance = eta / tanh_term
            else:
                impedance = (
                    eta
                    * (impedance + eta * tanh_term)
                    / (eta + impedance * tanh_term)
                )

        if impedance is None:
            raise ValueError("every layer had zero thickness and there is no substrate")

        return impedance if np.ndim(f_hz) else complex(impedance)

    def summary(self, f_hz: float = 1e9) -> str:
        parts = [
            f"{conductor.name} {thickness * 1e6:g} um"
            for conductor, thickness in self.layers
        ]
        if self.substrate is not None:
            parts.append(f"{self.substrate.name} (semi-infinite)")
        return " / ".join(parts)
