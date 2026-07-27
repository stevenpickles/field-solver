"""Per-unit-length RLGC parameters and the impedances derived from them.

Where each quantity comes from
------------------------------

``C``
    The electrostatic solve with the true complex permittivity. Its real part is the
    capacitance; its imaginary part carries the dielectric loss.

``L``
    **Not** solved for magnetostatically. Under the quasi-TEM assumption the
    inductance follows from a *second electrostatic solve with every permittivity
    replaced by that of free space*:

        L = mu0 * eps0 * C0^-1

    This identity is exact for a TEM mode and is one of the most useful facts in
    transmission-line extraction: the magnetic problem needs no separate solver,
    because in a homogeneous medium the electric and magnetic field patterns are the
    same and ``v = 1/sqrt(LC) = 1/sqrt(mu eps)``. Replacing the dielectrics with
    vacuum leaves the field *pattern* -- which is what sets L -- untouched, while
    removing the permittivity that must not appear in it.

    The matrix form ``L = mu0 eps0 C0^-1`` generalises this to N conductors.

``G``
    From the imaginary part of the same complex capacitance, ``G = -omega Im(C)``.
    Taking it from the solve rather than as ``omega C tan(delta)`` matters when the
    cross-section contains more than one material: the loss tangents mix according to
    how the field distributes between them, which the solve knows and a single
    scalar does not.

``R``
    Not available in Phase 2. It requires the eddy-current solve, since it depends on
    how current distributes within the conductors, and that distribution changes with
    frequency. Left as ``None`` here rather than approximated.

Frequency dependence
--------------------
``C`` and ``G`` here are frequency dependent through the material models. ``L`` is
not: the vacuum solve has no dispersion, so the quasi-static external inductance is a
constant. The *internal* inductance, which does vary with frequency, arrives with
``R`` in Phase 3.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import sqrtm

from ..mesh.mesh2d import mesh_cross_section
from ..solvers.electrostatic_bem import solve_capacitance_bem
from ..solvers.electrostatic_fem import solve_capacitance_fem
from ..stackup.geometry import CrossSection
from ..units import C0 as SPEED_OF_LIGHT
from ..units import EPS0, MU0

__all__ = ["RLGC", "extract_rlgc"]


@dataclass(frozen=True)
class RLGC:
    """Per-unit-length transmission-line parameters.

    Attributes
    ----------
    capacitance
        ``(N, N)`` capacitance matrix [F/m], Maxwell convention.
    inductance
        ``(N, N)`` external inductance matrix [H/m].
    conductance
        ``(N, N)`` shunt conductance matrix [S/m].
    resistance
        Series resistance [ohm/m], or ``None`` until the Phase 3 eddy-current solve.
    frequency
        Frequency [Hz] the material properties were evaluated at.
    conductor_names
        Row/column order of every matrix.
    """

    capacitance: np.ndarray
    inductance: np.ndarray
    conductance: np.ndarray
    frequency: float
    conductor_names: tuple[str, ...]
    resistance: np.ndarray | None = None

    @property
    def n_conductors(self) -> int:
        return len(self.conductor_names)

    # ----------------------------------------------------------------------------

    @property
    def characteristic_impedance(self) -> np.ndarray:
        """Lossless characteristic impedance matrix [ohm].

        ``Z0 = L (sqrt(L C))^-1``, which reduces to the familiar ``sqrt(L/C)`` for a
        single conductor. Computed from L and C only, so it is the lossless value;
        the lossy form needs R and arrives in Phase 3.
        """
        product = self.inductance @ self.capacitance
        root = np.real(sqrtm(product))
        return self.inductance @ np.linalg.inv(root)

    @property
    def single_ended_impedance(self) -> np.ndarray:
        """Diagonal of the characteristic impedance matrix [ohm]."""
        return np.diag(self.characteristic_impedance).copy()

    @property
    def effective_permittivity(self) -> np.ndarray:
        """Effective relative permittivity seen by each conductor.

        ``eps_eff = (c0 / v)^2`` with ``v = 1/sqrt(LC)``. For a homogeneously filled
        line this returns the fill's permittivity exactly, which makes it a sharp
        check on the L extraction: any error in ``C0`` shows up here immediately.
        """
        product = np.diag(self.inductance @ self.capacitance)
        return SPEED_OF_LIGHT**2 * np.asarray(product)

    @property
    def propagation_delay(self) -> np.ndarray:
        """Delay per unit length [s/m], ``sqrt(LC)``."""
        return np.sqrt(np.diag(self.inductance @ self.capacitance))

    @property
    def loss_tangent(self) -> np.ndarray:
        """Effective loss tangent of each conductor's shunt path, ``G/(omega C)``."""
        omega = 2.0 * np.pi * self.frequency
        return np.diag(self.conductance) / (omega * np.diag(self.capacitance))

    # ----------------------------------------------------------------------------

    def modal_impedances(self) -> dict[str, float]:
        """Odd, even, differential and common-mode impedances of a coupled pair.

        Only defined for a two-conductor cross-section. In the Maxwell convention the
        off-diagonal term is negative, so the odd mode (drive ``+1, -1``) sees
        ``C11 - C12``, which is *larger* than the even-mode ``C11 + C12`` -- the two
        traces charge each other in the odd mode.
        """
        if self.n_conductors != 2:
            raise ValueError(
                f"modal impedances are defined for a two-conductor pair, but this "
                f"cross-section has {self.n_conductors}"
            )

        c11, c12 = self.capacitance[0, 0], self.capacitance[0, 1]
        l11, l12 = self.inductance[0, 0], self.inductance[0, 1]

        c_odd, c_even = c11 - c12, c11 + c12
        l_odd, l_even = l11 - l12, l11 + l12

        z_odd = float(np.sqrt(l_odd / c_odd))
        z_even = float(np.sqrt(l_even / c_even))
        return {
            "odd": z_odd,
            "even": z_even,
            "differential": 2.0 * z_odd,
            "common": z_even / 2.0,
        }

    # ----------------------------------------------------------------------------

    def summary(self) -> str:
        lines = [
            f"RLGC at {self.frequency / 1e9:g} GHz, {self.n_conductors} conductor(s)",
            "",
            f"  {'conductor':<14} {'Z0 [ohm]':>10} {'eps_eff':>9} "
            f"{'delay [ps/in]':>14} {'C [pF/m]':>10} {'L [nH/m]':>10}",
            "  " + "-" * 72,
        ]
        z0 = self.single_ended_impedance
        eps = self.effective_permittivity
        delay = self.propagation_delay * 0.0254 * 1e12
        for index, name in enumerate(self.conductor_names):
            lines.append(
                f"  {name:<14} {z0[index]:>10.4f} {eps[index]:>9.4f} "
                f"{delay[index]:>14.4f} {self.capacitance[index, index] * 1e12:>10.4f} "
                f"{self.inductance[index, index] * 1e9:>10.4f}"
            )
        if self.n_conductors == 2:
            modal = self.modal_impedances()
            lines += [
                "",
                f"  differential {modal['differential']:.4f} ohm, "
                f"common {modal['common']:.4f} ohm "
                f"(odd {modal['odd']:.4f}, even {modal['even']:.4f})",
            ]
        if self.resistance is None:
            lines += [
                "",
                "  R is not available: it needs the eddy-current solve (Phase 3), so",
                "  conductor loss and internal inductance are absent from these figures.",
            ]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


# ================================================================================


def extract_rlgc(
    section: CrossSection,
    f_hz: float = 1e9,
    engine: str = "fem",
    refinement: float = 1.0,
    panel_size: float | None = None,
    background_margin: float = 0.0,
) -> RLGC:
    """Extract per-unit-length parameters from a cross-section.

    Runs the electrostatic solve twice -- once with the real materials and once with
    every permittivity set to that of free space -- because the second is what yields
    the inductance.

    Parameters
    ----------
    section
        The cross-section to extract.
    f_hz
        Frequency [Hz] for the material models.
    engine
        ``"fem"`` or ``"bem"``. They solve the same problem by different means and
        should agree to well under a percent on enclosed geometry; see
        :mod:`fieldsolver.solvers.electrostatic_bem` for why open structures differ.
    refinement
        Mesh refinement for the FEM engine. Below 1 refines.
    panel_size
        Panel length [m] for the BEM engine.
    background_margin
        Extra domain around the geometry for the FEM engine.

    Returns
    -------
    An :class:`RLGC` with ``resistance`` left as ``None``.
    """
    if engine not in ("fem", "bem"):
        raise ValueError(f"engine must be 'fem' or 'bem', got {engine!r}")

    if engine == "fem":
        mesh = mesh_cross_section(
            section, refinement=refinement, background_margin=background_margin
        )
        filled = solve_capacitance_fem(mesh, f_hz=f_hz)
        vacuum = solve_capacitance_fem(mesh, f_hz=f_hz, vacuum=True)
    else:
        filled = solve_capacitance_bem(section, f_hz=f_hz, panel_size=panel_size)
        vacuum = solve_capacitance_bem(
            section, f_hz=f_hz, panel_size=panel_size, vacuum=True
        )

    capacitance = np.atleast_2d(np.real(filled.maxwell))
    vacuum_capacitance = np.atleast_2d(np.real(vacuum.maxwell))

    # L = mu0 eps0 C0^-1, exact for a quasi-TEM mode.
    inductance = MU0 * EPS0 * np.linalg.inv(vacuum_capacitance)

    omega = 2.0 * np.pi * f_hz
    if np.iscomplexobj(filled.maxwell):
        conductance = -omega * np.atleast_2d(np.imag(filled.maxwell))
    else:
        conductance = np.zeros_like(capacitance)

    return RLGC(
        capacitance=capacitance,
        inductance=inductance,
        conductance=conductance,
        frequency=f_hz,
        conductor_names=filled.conductor_names,
    )
