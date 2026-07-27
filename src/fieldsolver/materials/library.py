"""A small library of common PCB laminates.

.. warning::
   **These are nominal starting points, not datasheet substitutes.** A laminate's Dk
   is not a property of the brand -- it is a property of the specific construction.
   The same material at 45% and 65% resin content can differ in Dk by 5-10%, and
   vendors publish a table per glass style, not one number. Every value here is the
   commonly quoted figure for the material's mid-range construction.

   For work where the answer matters:

   1. Take Dk and Df from the fabricator's data for the *specific* pressed
      construction in your stackup, and build the model with
      :meth:`~fieldsolver.materials.dielectric.DjordjevicSarkar.from_dk_df`.
   2. Better still, identify the material from a measured coupon of your own board
      (planned as Phase 7), which removes the guesswork entirely.
   3. If you know the resin content but not the resulting Dk, use
      :func:`~fieldsolver.materials.anisotropy.laminate_from_resin_content`, which
      derives it from the constituents.

   Treat a result computed from this library as accurate to a few percent in Dk,
   which is roughly a percent or two in impedance -- comparable to the manufacturing
   tolerance a controlled-impedance spec is trying to hold, so it is a reasonable
   design starting point and a poor final answer.

Every entry is returned as a causal
:class:`~fieldsolver.materials.dielectric.DjordjevicSarkar` model, so it is usable
broadband rather than only at its specification frequency.
"""

from __future__ import annotations

from dataclasses import dataclass

from .anisotropy import UniaxialDielectric
from .dielectric import DjordjevicSarkar

__all__ = [
    "LAMINATES",
    "LaminateSpec",
    "available_laminates",
    "laminate",
]


@dataclass(frozen=True)
class LaminateSpec:
    """A laminate's nominal properties at a stated frequency.

    Attributes
    ----------
    name
        Vendor designation.
    dk, df
        Nominal relative permittivity and loss tangent at :attr:`f_hz`.
    f_hz
        Frequency at which ``dk`` and ``df`` are quoted. Vendors differ -- FR-4
        class materials are usually specified at 1 GHz and RF laminates at 10 GHz --
        so it is recorded per entry rather than assumed.
    anisotropy_ratio
        In-plane Dk divided by through-thickness Dk. Woven-glass laminates run
        1.05-1.15; unreinforced PTFE films are near 1.0. Used to build the
        anisotropic model.
    note
        Anything worth knowing before using the entry.
    """

    name: str
    dk: float
    df: float
    f_hz: float
    anisotropy_ratio: float = 1.0
    note: str = ""

    def model(self) -> DjordjevicSarkar:
        """A causal broadband model passing through the nominal point."""
        return DjordjevicSarkar.from_dk_df(dk=self.dk, df=self.df, f_hz=self.f_hz)

    def uniaxial(self) -> UniaxialDielectric:
        """The anisotropic form, treating the nominal Dk as through-thickness.

        The clamped-stripline method used for most datasheet measurements has its
        field predominantly through the thickness, so the quoted number is closer to
        the lower of the two values.
        """
        return UniaxialDielectric.from_anisotropy_ratio(
            self.model(), self.anisotropy_ratio, reference="through_thickness"
        )


# ================================================================================
# The library
# ================================================================================
#
# Grouped by class. Frequencies follow each vendor's own convention: FR-4 family at
# 1 GHz, RF laminates at 10 GHz.

LAMINATES: dict[str, LaminateSpec] = {
    # ---- Generic / unspecified -------------------------------------------------
    "FR4": LaminateSpec(
        name="generic FR-4",
        dk=4.30,
        df=0.020,
        f_hz=1e9,
        anisotropy_ratio=1.10,
        note=(
            "A placeholder, not a material. 'FR-4' is a flammability rating, not a "
            "formulation, and boards sold as FR-4 span Dk 3.9-4.7 and Df 0.015-0.025. "
            "Use only for rough sizing."
        ),
    ),
    # ---- Isola: FR-4 class and improved-loss ----------------------------------
    "370HR": LaminateSpec(
        name="Isola 370HR",
        dk=4.04,
        df=0.021,
        f_hz=1e9,
        anisotropy_ratio=1.10,
        note="High-Tg FR-4 workhorse; the default at many fabricators.",
    ),
    "FR408HR": LaminateSpec(
        name="Isola FR408HR",
        dk=3.68,
        df=0.0092,
        f_hz=1e9,
        anisotropy_ratio=1.10,
        note="Improved-loss FR-4 class; common for multi-gigabit backplanes.",
    ),
    "I-Speed": LaminateSpec(
        name="Isola I-Speed",
        dk=3.56,
        df=0.006,
        f_hz=1e9,
        anisotropy_ratio=1.08,
        note="Low-loss; Dk varies noticeably with glass style.",
    ),
    # ---- Panasonic ------------------------------------------------------------
    "Megtron6": LaminateSpec(
        name="Panasonic Megtron 6 (R-5775)",
        dk=3.40,
        df=0.004,
        f_hz=1e9,
        anisotropy_ratio=1.08,
        note="Very low loss; widespread in 25G+ designs.",
    ),
    # ---- Rogers: RF laminates, quoted at 10 GHz -------------------------------
    "RO4350B": LaminateSpec(
        name="Rogers RO4350B",
        dk=3.48,
        df=0.0037,
        f_hz=1e10,
        anisotropy_ratio=1.05,
        note=(
            "Woven-glass reinforced hydrocarbon/ceramic. Rogers publishes a higher "
            "'design Dk' (~3.66) for microstrip, which already folds in effects this "
            "solver computes from first principles -- use the process Dk given here, "
            "not the design Dk, or the correction is applied twice."
        ),
    ),
    "RO4003C": LaminateSpec(
        name="Rogers RO4003C",
        dk=3.38,
        df=0.0027,
        f_hz=1e10,
        anisotropy_ratio=1.05,
        note="As RO4350B but without the flame-retardant fill; same design-Dk caveat.",
    ),
    "RO3003": LaminateSpec(
        name="Rogers RO3003",
        dk=3.00,
        df=0.0010,
        f_hz=1e10,
        anisotropy_ratio=1.02,
        note="Ceramic-filled PTFE, unreinforced, so nearly isotropic.",
    ),
    "RT5880": LaminateSpec(
        name="Rogers RT/duroid 5880",
        dk=2.20,
        df=0.0009,
        f_hz=1e10,
        anisotropy_ratio=1.02,
        note="Glass-microfibre PTFE; among the lowest-loss laminates in general use.",
    ),
    # ---- Solder mask ----------------------------------------------------------
    "soldermask": LaminateSpec(
        name="generic LPI solder mask",
        dk=3.50,
        df=0.025,
        f_hz=1e9,
        anisotropy_ratio=1.0,
        note=(
            "Unreinforced polymer, so isotropic. Properties vary widely between "
            "vendors and are rarely published; the thickness over a trace is often "
            "less certain than the permittivity."
        ),
    ),
}


def available_laminates() -> list[str]:
    """Keys accepted by :func:`laminate`."""
    return sorted(LAMINATES)


def laminate(key: str, anisotropic: bool = True):
    """Look up a laminate by key.

    Parameters
    ----------
    key
        A name from :func:`available_laminates`. Matching ignores case, spaces and
        hyphens, so ``"RO4350B"``, ``"ro4350b"`` and ``"RO-4350-B"`` all work.
    anisotropic
        Return a :class:`~fieldsolver.materials.anisotropy.UniaxialDielectric` using
        the entry's anisotropy ratio. Set ``False`` for an isotropic model, which is
        useful when comparing against a tool that cannot represent anisotropy.

    Returns
    -------
    A :class:`~fieldsolver.materials.anisotropy.UniaxialDielectric`.

    Examples
    --------
    >>> material = laminate("RO4350B")
    >>> round(material.through_thickness.dk(1e10), 4)
    3.48
    """
    normalised = key.lower().replace(" ", "").replace("-", "").replace("_", "")
    for candidate, spec in LAMINATES.items():
        if candidate.lower().replace(" ", "").replace("-", "").replace("_", "") == normalised:
            return spec.uniaxial() if anisotropic else UniaxialDielectric.isotropic(spec.model())

    raise KeyError(
        f"unknown laminate {key!r}. Available: {', '.join(available_laminates())}. "
        f"For anything not listed, build it directly with "
        f"DjordjevicSarkar.from_dk_df(dk, df, f_hz) using your fabricator's data."
    )
