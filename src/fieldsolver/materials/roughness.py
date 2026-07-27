"""Conductor surface roughness models.

Copper foil is deliberately roughened so the laminate will bond to it, and above a
few GHz that roughness dominates conductor loss -- it is routinely a larger effect
than the choice of laminate. Modelling it is not optional for any serious channel
prediction.

Causality is the thing to get right
-----------------------------------
Roughness models are almost always published as a **real** multiplier on surface
*resistance*. Applied that way they are not causal: they add dissipation with no
accompanying reactance, and a model that adds loss without phase cannot match
measured insertion loss and measured delay at the same time. Tune it to one and it
misses the other.

The fix is Bracken's causal reformulation of the Huray model, which makes the
correction **complex** so it raises internal inductance alongside resistance. The
remarkable property, verified symbolically in the test suite, is that it costs
nothing in accuracy:

    Re[(1 + j) * K_HB]  ==  K_H     exactly

Since a good conductor has ``Zs = (1 + j)*Rs``, the causal complex correction yields
*precisely* the same loss as the traditional real correction, while additionally
supplying the phase that causality demands. There is no accuracy-versus-causality
tradeoff to make: :class:`Huray` therefore defaults to ``causal=True``, and the real
form is retained only for comparison against tools that use it.

Choosing a model
----------------

============================  =================================================
:class:`Huray`                Default. Physically grounded, causal, and the basis
                              of the roughness handling in commercial solvers.
:class:`HammerstadJensen`     Legacy. Saturates at 2x and is non-causal. Provided
                              to reproduce and quantify the error of older tools.
:class:`SmoothConductor`      No roughness; the null model.
============================  =================================================

References
----------
The Huray formulation, the equivalence of its parameterisations, and the causal
Bracken variant are all as set out in Y. Shlepnev, *"Conductor surface roughness
modeling: from snowballs to cannonballs"*, Simberian Inc., 2019 -- equations (1)-(7)
and (12)-(16) there. Formula numbering in the docstrings below refers to that note.
"""

from __future__ import annotations

import abc
import math
from dataclasses import dataclass

import numpy as np

from .conductor import Conductor

__all__ = [
    "CANNONBALL_ROUGHNESS_FACTOR",
    "CANNONBALL_TWO_LEVEL_ROUGHNESS_FACTOR",
    "HammerstadJensen",
    "Huray",
    "RoughnessModel",
    "SmoothConductor",
]

#: Roughness factor of the one-level "cannonball" arrangement, ``1 + 7*pi/3``.
#: Eleven spheres on a square tile; Shlepnev eq. (13).
CANNONBALL_ROUGHNESS_FACTOR: float = 1.0 + 7.0 * math.pi / 3.0

#: Per-level roughness factor of the two-level "cannonball" variant, ``1 + 7*pi/6``.
#: Shlepnev eq. (16).
CANNONBALL_TWO_LEVEL_ROUGHNESS_FACTOR: float = 1.0 + 7.0 * math.pi / 6.0


class RoughnessModel(abc.ABC):
    """Base class for a multiplicative correction to conductor surface impedance."""

    #: False for models that add loss without the accompanying phase.
    is_causal: bool = True

    @abc.abstractmethod
    def correction_factor(self, f_hz, conductor: Conductor, temperature_c: float = 20.0):
        """Multiplier applied to the smooth-conductor surface impedance.

        Real-valued for non-causal models, complex for causal ones.
        """

    def apply(self, surface_impedance, f_hz, conductor: Conductor, temperature_c: float = 20.0):
        """Apply the correction to a smooth-conductor surface impedance."""
        return surface_impedance * self.correction_factor(f_hz, conductor, temperature_c)

    def loss_ratio(self, f_hz, conductor: Conductor, temperature_c: float = 20.0):
        """Ratio of rough to smooth surface *resistance*.

        This is the quantity roughness models are conventionally quoted in, and it
        is comparable across causal and non-causal variants -- which is exactly how
        the equivalence ``Re[(1+j)*K_HB] == K_H`` is demonstrated.
        """
        smooth = conductor.intrinsic_impedance(f_hz, temperature_c)
        rough = self.apply(smooth, f_hz, conductor, temperature_c)
        return np.real(rough) / np.real(smooth)


# ================================================================================


@dataclass(frozen=True)
class SmoothConductor(RoughnessModel):
    """No roughness correction. Trivially causal."""

    def correction_factor(self, f_hz, conductor: Conductor, temperature_c: float = 20.0):
        shape = np.shape(np.asarray(f_hz, dtype=float))
        return np.ones(shape) if shape else 1.0


# ================================================================================


@dataclass(frozen=True)
class HammerstadJensen(RoughnessModel):
    """Legacy Hammerstad-Jensen correction. **Not causal**, and saturates at 2x.

    ``K = 1 + (2/pi) * arctan(1.4 * (rms_roughness/delta)^2)``

    Two independent problems make this unsuitable as a default:

    1. **It saturates at 2.** No matter how rough the foil or how high the
       frequency, the model cannot predict more than twice the smooth-conductor
       loss. Measured foils exceed that comfortably above roughly 5-10 GHz, so the
       model does not merely lose accuracy -- it is bounded away from the truth.
    2. **It is real, so it is not causal.** Loss rises with no corresponding phase.

    Retained to quantify the error of tools built on it, and to reproduce their
    numbers deliberately when correlating.

    Parameters
    ----------
    rms_roughness
        RMS surface roughness [m]. Often quoted as Rq; note that Ra and Rz are
        *different* statistics and are not interchangeable with it.
    """

    rms_roughness: float

    is_causal = False

    def __post_init__(self) -> None:
        if self.rms_roughness < 0.0:
            raise ValueError(f"roughness must be non-negative, got {self.rms_roughness}")

    def correction_factor(self, f_hz, conductor: Conductor, temperature_c: float = 20.0):
        delta = conductor.skin_depth(f_hz, temperature_c)
        return 1.0 + (2.0 / np.pi) * np.arctan(1.4 * (self.rms_roughness / delta) ** 2)


# ================================================================================


@dataclass(frozen=True)
class Huray(RoughnessModel):
    """Huray "snowball" roughness model, causal by default.

    Models the rough surface as a set of spheres whose absorption is summed. Each
    *level* contributes a sphere population characterised by two numbers: a
    **roughness factor** ``RF``, which sets the maximum achievable loss increase, and
    a **sphere radius** ``r``, which sets the frequency at which the increase turns
    on.

    The real form (Shlepnev eq. 4) is

        ``K_H = 1 + sum_i (RF_i - 1) / (1 + delta/r_i + delta^2/(2*r_i^2))``

    and the causal Huray-Bracken form (eq. 7) is

        ``K_HB = 1 + sum_i (RF_i - 1) / (1 + (1 - j)*delta/(2*r_i))``

    These are not competing approximations: as shown in the module docstring they
    give *identical* surface resistance, and the complex one additionally supplies
    the internal inductance required for causality. Prefer the default.

    Limits, both asserted in the tests:

    - ``delta >> r`` (low frequency): ``K -> 1``. Features much smaller than the
      skin depth are invisible to the current.
    - ``delta -> 0`` (high frequency): ``K -> 1 + sum_i (RF_i - 1)``, the maximum
      loss increase. Unlike Hammerstad-Jensen this bound is a model *parameter*
      rather than hard-wired to 2, which is why the model can represent real foil.

    Parameters
    ----------
    levels
        ``(roughness_factor, sphere_radius)`` pairs. One level is usually enough;
        several give the flexibility that multiple Debye poles give a dielectric.
        ``roughness_factor`` must be at least 1 (1 means no roughness).
    causal
        Use the complex Huray-Bracken form. Leave this on.

    Notes
    -----
    Parameter conventions differ between tools, and this class accepts the common
    ones:

    - **Roughness factor** ``RF = 1 + 6*pi*N*r^2/A``, as used by Simbeor.
    - **Hall-Huray surface ratio** ``sr``, the ratio of total sphere area to flat
      area, as used by HFSS. Related by ``RF = 1 + (3/2)*sr`` (eq. 6); use
      :meth:`from_surface_ratio`.
    """

    levels: tuple[tuple[float, float], ...]
    causal: bool = True

    def __post_init__(self) -> None:
        if not self.levels:
            raise ValueError("at least one roughness level is required")
        for roughness_factor, radius in self.levels:
            if roughness_factor < 1.0:
                raise ValueError(
                    f"roughness factor must be at least 1 (1 = smooth), "
                    f"got {roughness_factor}"
                )
            if radius <= 0.0:
                raise ValueError(f"sphere radius must be positive, got {radius}")

    @property
    def is_causal(self) -> bool:  # type: ignore[override]
        return self.causal

    @property
    def max_loss_ratio(self) -> float:
        """Loss increase approached as ``delta -> 0``: ``1 + sum(RF_i - 1)``."""
        return 1.0 + sum(rf - 1.0 for rf, _radius in self.levels)

    def correction_factor(self, f_hz, conductor: Conductor, temperature_c: float = 20.0):
        delta = conductor.skin_depth(f_hz, temperature_c)
        shape = np.shape(np.asarray(f_hz, dtype=float))

        dtype = complex if self.causal else float
        total = np.ones(shape, dtype=dtype) if shape else dtype(1.0)

        for roughness_factor, radius in self.levels:
            if self.causal:
                # Eq. (7): complex, raises internal inductance alongside resistance.
                denominator = 1.0 + (1.0 - 1j) * delta / (2.0 * radius)
            else:
                # Eq. (4): the traditional real form.
                denominator = 1.0 + delta / radius + delta**2 / (2.0 * radius**2)
            total = total + (roughness_factor - 1.0) / denominator

        return total

    # ----------------------------------------------------------------------------

    @classmethod
    def from_surface_ratio(
        cls, surface_ratio: float, sphere_radius: float, causal: bool = True
    ) -> "Huray":
        """Build from the Hall-Huray surface ratio used by HFSS.

        ``sr`` is the ratio of total sphere surface area to flat tile area, and
        converts by ``RF = 1 + (3/2)*sr`` (Shlepnev eq. 6).
        """
        if surface_ratio < 0.0:
            raise ValueError(f"surface ratio must be non-negative, got {surface_ratio}")
        return cls(
            levels=((1.0 + 1.5 * surface_ratio, sphere_radius),), causal=causal
        )

    @classmethod
    def cannonball(cls, sphere_radius: float, causal: bool = True) -> "Huray":
        """One-level "cannonball" model: roughness factor fixed to ``1 + 7*pi/3``.

        The cannonball variants fix the sphere packing so that only the radius
        remains free. This constructor uses the square-tile eleven-sphere
        arrangement, whose roughness factor works out to
        :data:`CANNONBALL_ROUGHNESS_FACTOR` (~8.33, Shlepnev eq. 13).

        .. warning::
           The radius is **not** derived from Rz here, deliberately. The cannonball
           literature supplies formulas converting Ra or Rz into a sphere radius, but
           Shlepnev's review argues those geometric derivations are unfounded: the
           Huray model does not describe a specific surface geometry, and Ra, Rq and
           Rz carry no shape information, so no mechanical roughness number can by
           itself determine both model parameters. Supply the radius directly --
           either from a value known to correlate for your foil, or by fitting it to
           a measured insertion-loss curve.

        Parameters
        ----------
        sphere_radius
            Sphere radius [m]. Sets the frequency at which roughness loss turns on.
        causal
            Use the complex Huray-Bracken form.
        """
        return cls(levels=((CANNONBALL_ROUGHNESS_FACTOR, sphere_radius),), causal=causal)

    @classmethod
    def cannonball_two_level(
        cls, drum_radius: float, matte_radius: float, causal: bool = True
    ) -> "Huray":
        """Two-level cannonball model, one level per foil side.

        Copper foil is asymmetric: the drum side (against the plating drum) is
        comparatively smooth, while the matte side is deliberately roughened for
        adhesion. Each level takes roughness factor
        :data:`CANNONBALL_TWO_LEVEL_ROUGHNESS_FACTOR` (~4.67, Shlepnev eq. 16).

        The same warning as :meth:`cannonball` applies to obtaining the radii.
        """
        return cls(
            levels=(
                (CANNONBALL_TWO_LEVEL_ROUGHNESS_FACTOR, drum_radius),
                (CANNONBALL_TWO_LEVEL_ROUGHNESS_FACTOR, matte_radius),
            ),
            causal=causal,
        )

    def as_real(self) -> "Huray":
        """The same model in its non-causal real form, for comparison."""
        return Huray(levels=self.levels, causal=False)

    def as_causal(self) -> "Huray":
        """The same model in its causal complex form."""
        return Huray(levels=self.levels, causal=True)
