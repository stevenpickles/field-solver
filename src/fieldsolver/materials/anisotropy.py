"""Uniaxial anisotropy and resin-content mixing for woven-glass laminates.

Why this is not an optional refinement
--------------------------------------
A glass-reinforced laminate is a composite of high-Dk glass (E-glass is around 6.1)
and low-Dk resin (epoxy is around 3.2), with the fibres lying in the plane of the
board. That makes the material **uniaxially anisotropic**, and by a margin that
matters:

- With **E in the plane** of the board, field lines run *along* the glass, so the
  phases add like capacitors in parallel and the high-Dk glass dominates.
- With **E through the thickness**, field lines cross glass and resin in series, so
  the low-Dk resin dominates.

Parallel mixing always exceeds series mixing, so **in-plane Dk exceeds
through-thickness Dk**, typically by 5-15% for ordinary FR-4 weaves. Ignoring that
is a systematic error of a few percent in Z0 -- comparable to the entire
manufacturing tolerance a controlled-impedance spec is trying to hold.

It matters in a subtler way too. A stripline's field is predominantly *vertical*, so
its impedance is governed mostly by the through-thickness value, while the fringing
field at the trace edges samples the in-plane value. An isotropic model cannot get
both regions right at once, so it is tuned to whichever dominates and quietly
mispredicts the other -- which is one reason isotropic solvers need different
"effective Dk" fudges for microstrip and for stripline.

Coordinate convention
---------------------
**The board normal is the y axis**, because the solver works in a cross-section
where ``x`` runs across the trace width, ``y`` runs through the stackup, and ``z`` is
the propagation direction along the trace. So the permittivity tensor is

    diag(eps_in_plane, eps_through_thickness, eps_in_plane)

Note that ``z`` -- the propagation direction -- lies *in the plane of the board* and
therefore takes the in-plane value. Writing the tensor as ``diag(et, et, ez)``, as
material-science texts do with the optic axis along z, would silently swap two
entries and put the wrong permittivity in the vertical direction.

What datasheets actually report
-------------------------------
The usual IPC-TM-650 2.5.5.5 clamped-stripline method measures with the field
predominantly **through the thickness**, so a datasheet Dk is normally closer to the
*lower* of the two values. :meth:`UniaxialDielectric.from_anisotropy_ratio` therefore
treats the supplied model as the through-thickness value by default and derives the
larger in-plane value from it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dielectric import DielectricModel, DjordjevicSarkar

__all__ = [
    "UniaxialDielectric",
    "laminate_from_resin_content",
    "wiener_bounds",
]

#: Representative E-glass properties near 1 GHz. E-glass is the standard
#: reinforcement in FR-4; NE-glass and quartz differ substantially.
E_GLASS_DK = 6.1
E_GLASS_DF = 0.004

#: Representative cured difunctional epoxy resin properties near 1 GHz.
EPOXY_DK = 3.2
EPOXY_DF = 0.025


def wiener_bounds(
    eps_inclusion: float, eps_matrix: float, inclusion_fraction: float
) -> tuple[float, float]:
    """Rigorous lower and upper bounds on the permittivity of a two-phase mixture.

    These are the Wiener bounds, and they are *exact* for the two limiting
    geometries rather than empirical fits:

    - **Upper (parallel / arithmetic):** ``v*e1 + (1-v)*e2``. Attained when the
      phases form continuous slabs *along* the field, as glass fibres do for
      in-plane field.
    - **Lower (series / harmonic):** ``1 / (v/e1 + (1-v)/e2)``. Attained when the
      phases stack *across* the field, as they do through the thickness.

    Any real two-phase composite lies between them, whatever its microstructure, so
    this brackets the answer without assuming a mixing rule.

    Parameters
    ----------
    eps_inclusion
        Permittivity of the inclusion phase (glass).
    eps_matrix
        Permittivity of the matrix phase (resin).
    inclusion_fraction
        Volume fraction of the inclusion phase, in [0, 1].

    Returns
    -------
    ``(lower, upper)`` bounds.

    Examples
    --------
    >>> lo, hi = wiener_bounds(6.1, 3.2, 0.5)
    >>> round(lo, 4), round(hi, 4)
    (4.1978, 4.65)
    """
    if not 0.0 <= inclusion_fraction <= 1.0:
        raise ValueError(
            f"volume fraction must lie in [0, 1], got {inclusion_fraction}"
        )
    if eps_inclusion <= 0.0 or eps_matrix <= 0.0:
        raise ValueError("permittivities must be positive")

    v = inclusion_fraction
    upper = v * eps_inclusion + (1.0 - v) * eps_matrix
    lower = 1.0 / (v / eps_inclusion + (1.0 - v) / eps_matrix)
    return lower, upper


# ================================================================================


@dataclass(frozen=True)
class UniaxialDielectric:
    """A laminate with different in-plane and through-thickness permittivity.

    Holds two independent :class:`~fieldsolver.materials.dielectric.DielectricModel`
    instances, so each direction keeps its own causal frequency dependence -- the
    anisotropy ratio is generally frequency dependent itself, because glass and
    resin have very different loss.

    Parameters
    ----------
    in_plane
        Model for field parallel to the board surface (solver x and z).
    through_thickness
        Model for field normal to the board surface (solver y).
    """

    in_plane: DielectricModel
    through_thickness: DielectricModel

    # ----------------------------------------------------------------------------

    @property
    def is_isotropic(self) -> bool:
        """True when both directions use the same model object."""
        return self.in_plane is self.through_thickness

    def permittivity_tensor(self, f_hz):
        """Diagonal permittivity tensor in **solver** coordinates.

        Returns an array whose last axis holds ``(eps_xx, eps_yy, eps_zz)`` with
        **y as the board normal**, so ``eps_yy`` is the through-thickness value and
        both ``eps_xx`` and ``eps_zz`` are in-plane. See the module docstring.

        For scalar input the result has shape ``(3,)``; for an array of ``n``
        frequencies it has shape ``(n, 3)``.
        """
        e_plane = self.in_plane.permittivity(f_hz)
        e_normal = self.through_thickness.permittivity(f_hz)
        return np.stack([e_plane, e_normal, e_plane], axis=-1)

    def anisotropy_ratio(self, f_hz):
        """Ratio of in-plane to through-thickness ``eps'``.

        Greater than 1 for a normal woven-glass laminate. A value below 1 is
        physically possible only with unusual reinforcement and is worth
        investigating before trusting.
        """
        return self.in_plane.dk(f_hz) / self.through_thickness.dk(f_hz)

    def summary(self, f_hz: float = 1e9) -> str:
        return (
            f"UniaxialDielectric @ {f_hz / 1e9:g} GHz: "
            f"in-plane Dk={self.in_plane.dk(f_hz):.4f}, "
            f"through-thickness Dk={self.through_thickness.dk(f_hz):.4f}, "
            f"ratio={self.anisotropy_ratio(f_hz):.4f}"
        )

    # ----------------------------------------------------------------------------

    @classmethod
    def isotropic(cls, model: DielectricModel) -> "UniaxialDielectric":
        """Wrap a single model so isotropic materials share one code path.

        Solder mask, unreinforced films and pure resin are genuinely isotropic;
        making them a degenerate case of the anisotropic type avoids a second
        branch everywhere downstream.
        """
        return cls(in_plane=model, through_thickness=model)

    @classmethod
    def from_anisotropy_ratio(
        cls,
        model: DielectricModel,
        ratio: float,
        reference: str = "through_thickness",
    ) -> "UniaxialDielectric":
        """Build an anisotropic laminate from one model and a measured ratio.

        This is the practical entry point: a fabricator supplies a datasheet Dk plus,
        if you are lucky, an anisotropy figure. Typical ratios are 1.05-1.15 for
        ordinary woven E-glass, lower for spread-weave and near 1.0 for unreinforced
        films.

        Parameters
        ----------
        model
            The known model.
        ratio
            In-plane Dk divided by through-thickness Dk. Must be >= 1 for a normal
            woven laminate.
        reference
            Which direction ``model`` describes. Defaults to ``"through_thickness"``
            because that is what the clamped-stripline datasheet method measures --
            see the module docstring. Pass ``"in_plane"`` if you know otherwise.

        Notes
        -----
        The scaled direction is produced by refitting a
        :class:`~fieldsolver.materials.dielectric.DjordjevicSarkar` model to the
        scaled Dk with the *same* Df, rather than by multiplying the permittivity by
        a constant. Scaling a causal model by a real constant happens to stay causal,
        but refitting keeps the result inside the same model family and preserves the
        loss tangent, which is the physically meaningful invariant here: the two
        directions sample the same materials in different proportions, so their
        losses stay similar even as their Dk differ.
        """
        if ratio < 1.0:
            raise ValueError(
                f"anisotropy ratio should be at least 1 for a woven-glass laminate "
                f"(in-plane Dk exceeds through-thickness Dk), got {ratio}"
            )
        if reference not in ("through_thickness", "in_plane"):
            raise ValueError(
                f"reference must be 'through_thickness' or 'in_plane', got {reference!r}"
            )

        f_ref = 1e9
        dk = model.dk(f_ref)
        df = model.df(f_ref)

        scaled_dk = dk * ratio if reference == "through_thickness" else dk / ratio
        scaled = DjordjevicSarkar.from_dk_df(dk=scaled_dk, df=df, f_hz=f_ref)

        if reference == "through_thickness":
            return cls(in_plane=scaled, through_thickness=model)
        return cls(in_plane=model, through_thickness=scaled)


# ================================================================================


def laminate_from_resin_content(
    resin_fraction: float,
    glass_dk: float = E_GLASS_DK,
    glass_df: float = E_GLASS_DF,
    resin_dk: float = EPOXY_DK,
    resin_df: float = EPOXY_DF,
    f_hz: float = 1e9,
    in_plane_mixing: float = 0.5,
) -> UniaxialDielectric:
    """Estimate an anisotropic laminate model from its resin content.

    Prepreg is specified by resin content, and pressed thickness varies with it, so
    a stackup that changes ply count or press parameters changes Dk as well. This
    propagates that link instead of leaving Dk pinned to a datasheet value measured
    on a different resin fraction.

    The two directions are built from the :func:`wiener_bounds`:

    - **Through-thickness** uses the series (lower) bound. Field crosses glass and
      resin strictly in series, so this bound is close to exact.
    - **In-plane** interpolates between the bounds with ``in_plane_mixing``. Pure
      parallel would be right if every fibre ran along the field, but in a woven
      fabric the yarns run in two orthogonal directions, so for any given in-plane
      direction only about half the glass is aligned with it. Hence the default of
      0.5, which is a geometric argument rather than a fitted constant.

    .. warning::
       This is an *estimate from constituent properties*, not a substitute for
       measurement. Weave style, yarn flattening and glass chemistry all shift the
       result, and the fibre-weave effect means Dk varies with position across the
       board. Use it to propagate a change in resin content, or as a starting point
       for :func:`~fieldsolver.materials.dielectric.MultipoleDebye.fit_to_measurements`
       against a real coupon -- not as a final answer.

    Parameters
    ----------
    resin_fraction
        Resin volume fraction in [0, 1]. Prepreg data sheets quote resin content by
        weight; convert before calling, since glass is roughly 2.5 g/cm3 against
        1.2 g/cm3 for epoxy and the two differ substantially.
    glass_dk, glass_df, resin_dk, resin_df
        Constituent properties at ``f_hz``. Defaults are representative E-glass and
        cured epoxy.
    f_hz
        Frequency at which the constituent properties are specified.
    in_plane_mixing
        Position between the series bound (0) and the parallel bound (1) for the
        in-plane direction. See above for why 0.5 is the default.

    Returns
    -------
    A :class:`UniaxialDielectric` with causal Djordjevic-Sarkar models in both
    directions.
    """
    if not 0.0 <= resin_fraction <= 1.0:
        raise ValueError(f"resin fraction must lie in [0, 1], got {resin_fraction}")
    if not 0.0 <= in_plane_mixing <= 1.0:
        raise ValueError(f"in_plane_mixing must lie in [0, 1], got {in_plane_mixing}")

    glass_fraction = 1.0 - resin_fraction

    dk_series, dk_parallel = wiener_bounds(glass_dk, resin_dk, glass_fraction)
    dk_normal = dk_series
    dk_plane = dk_series + in_plane_mixing * (dk_parallel - dk_series)

    # Mix the loss as eps'' = Dk*Df, since it is eps'' that is the additive,
    # physically mixable quantity -- Df is a ratio and does not mix linearly.
    eps2_glass = glass_dk * glass_df
    eps2_resin = resin_dk * resin_df
    eps2_parallel = glass_fraction * eps2_glass + resin_fraction * eps2_resin
    # For series mixing, loss follows the square of the local field concentration.
    eps2_series = dk_series**2 * (
        glass_fraction * eps2_glass / glass_dk**2
        + resin_fraction * eps2_resin / resin_dk**2
    )

    eps2_normal = eps2_series
    eps2_plane = eps2_series + in_plane_mixing * (eps2_parallel - eps2_series)

    return UniaxialDielectric(
        in_plane=DjordjevicSarkar.from_dk_df(dk_plane, eps2_plane / dk_plane, f_hz),
        through_thickness=DjordjevicSarkar.from_dk_df(
            dk_normal, eps2_normal / dk_normal, f_hz
        ),
    )
