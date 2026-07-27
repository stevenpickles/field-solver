"""Electrostatic boundary-element solver: capacitance from surface charge.

An **independent** second engine for the same quantity the finite-element solver
computes. Independence is the point, so this module shares no code with the FEM path
and does not use the mesher at all: it discretises the cross-section geometry itself.
Two engines that agreed because they shared a bug would prove nothing.

Formulation
-----------
Everything is replaced by its equivalent charge distribution in free space: free
charge on conductor surfaces and bound (polarisation) charge on dielectric
interfaces. With ``sigma`` the total surface charge density, the unknowns satisfy

- **on a conductor panel**, the potential is the conductor's:

      sum_j P_ij sigma_j = V_k

- **on a dielectric interface**, the normal component of D is continuous. Writing
  ``n`` as pointing from medium 1 into medium 2, the field either side of a charged
  sheet is ``E_2 = E_avg + sigma/(2 eps0)`` and ``E_1 = E_avg - sigma/(2 eps0)``, so
  ``eps_1 E_1 = eps_2 E_2`` gives

      sigma_i - 2 eps0 lambda_i sum_j F_ij sigma_j = 0,
      lambda_i = (eps_1 - eps_2) / (eps_1 + eps_2)

  where ``F`` is the principal-value normal field. It vanishes for a point lying on
  the panel itself: a flat sheet produces no field at its own surface by symmetry,
  the discontinuity having been separated out into the ``sigma/(2 eps0)`` terms
  above. The closed-form expression does *not* give zero there -- ``arctan2``
  returns the one-sided limit -- so that case is detected geometrically and zeroed.
  It is deliberately *not* done by zeroing the matrix diagonal, which would be
  correct only when the evaluation points happen to be the panel midpoints.

Panels carry constant charge density and both influence coefficients are closed form,
verified against numerical quadrature in the test suite.

Two differences from the FEM that are physics, not error
--------------------------------------------------------
**The exterior is open.** A boundary-element formulation puts no wall anywhere; the
free-space Green's function already satisfies the condition at infinity. The FEM
instead truncates the domain with a natural (Neumann) boundary. For an *enclosed*
structure -- a coaxial line, or a stripline between its reference planes -- the two
describe the same problem and must agree. For an open structure such as microstrip
they do not: the FEM answer approaches the BEM answer only as its domain grows.
Cross-validation between the engines is therefore done on enclosed geometries, where
disagreement means a bug rather than a modelling difference.

**Isotropic media only.** The free-space kernel assumes a scalar permittivity.
Anisotropic laminate needs a different Green's function, so anisotropy is refused
here rather than silently averaged away; the FEM handles it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..stackup.geometry import ConductorRegion, CrossSection, DielectricRegion
from ..units import EPS0
from .electrostatic_fem import CapacitanceResult

__all__ = ["solve_capacitance_bem"]

_TWO_PI_EPS0 = 2.0 * np.pi * EPS0

#: How far off a panel to probe when deciding what lies on either side, as a
#: fraction of the panel's length. Small enough to stay in the adjacent region,
#: large enough to clear floating-point noise on the boundary itself.
_PROBE_FRACTION = 0.02

#: Relative tolerance for deciding a target lies *on* a panel, where the normal
#: field takes its principal value of zero rather than the one-sided limit.
_ON_PANEL_TOLERANCE = 1e-12


@dataclass
class _Panels:
    """Flat panels with their geometry and the physics attached to each."""

    start: np.ndarray  # (N, 2)
    end: np.ndarray  # (N, 2)
    midpoint: np.ndarray  # (N, 2)
    tangent: np.ndarray  # (N, 2), unit
    normal: np.ndarray  # (N, 2), unit, left of the tangent
    length: np.ndarray  # (N,)
    conductor: list[str | None]  # conductor name, or None for a dielectric interface
    lam: np.ndarray  # (N,) complex, (eps1 - eps2)/(eps1 + eps2); 0 on conductors
    eps_field: np.ndarray  # (N,) complex, relative permittivity on the field side

    def __len__(self) -> int:
        return len(self.length)


# ================================================================================
# Geometry classification -- deliberately independent of the mesher
# ================================================================================


def _point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    x, y = point
    inside = False
    n = len(polygon)
    for index in range(n):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % n]
        if (y1 > y) != (y2 > y):
            if x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                inside = not inside
    return inside


def _region_at(
    point: np.ndarray, section: CrossSection
) -> ConductorRegion | DielectricRegion | None:
    """Smallest region containing the point, or None for the background.

    Smallest-wins handles nesting: a coaxial inner conductor lies inside both the
    dielectric fill and the outer conductor, and only the area test distinguishes
    them.
    """
    best = None
    best_area = np.inf
    for region in list(section.conductors) + list(section.dielectrics):
        if _point_in_polygon(point, region.polygon.vertices):
            area = region.polygon.area
            if area < best_area:
                best, best_area = region, area
    return best


def _permittivity_of(
    region: ConductorRegion | DielectricRegion | None, f_hz: float, vacuum: bool
) -> complex:
    if vacuum or region is None or isinstance(region, ConductorRegion):
        return 1.0 + 0.0j
    tensor = region.material.permittivity_tensor(f_hz)
    eps_xx, eps_yy = complex(tensor[0]), complex(tensor[1])
    if not np.isclose(abs(eps_xx - eps_yy), 0.0, atol=1e-12 * abs(eps_yy)):
        raise ValueError(
            f"the boundary-element solver assumes isotropic media, but region "
            f"{getattr(region, 'name', '?')!r} is anisotropic "
            f"(eps_xx={eps_xx.real:.4f}, eps_yy={eps_yy.real:.4f}). Its free-space "
            f"kernel is not valid for an anisotropic material; use the FEM solver, "
            f"which supports the full tensor."
        )
    return eps_yy


def _build_panels(
    section: CrossSection, panel_size: float, f_hz: float, vacuum: bool
) -> _Panels:
    """Discretise every material interface in the cross-section.

    Panels are derived from *interfaces*, not from raw polygon outlines, by probing
    just off each edge and seeing what is actually there. That matters whenever
    regions nest: a coaxial shield drawn as a solid disc has its electrically
    relevant surface at its *inner* radius, where it meets the dielectric, not at the
    outline that was drawn.

    Each edge falls into one of four cases:

    - conductor on one side, field region on the other -> a conductor panel;
    - two different dielectrics -> an interface panel;
    - the same material both sides -> no interface, dropped;
    - conductor both sides -> interior metal, dropped.
    """
    starts, ends, conductors, lambdas, field_eps = [], [], [], [], []

    for region in list(section.conductors) + list(section.dielectrics):
        vertices = region.polygon.vertices
        count = len(vertices)
        for index in range(count):
            a = vertices[index]
            b = vertices[(index + 1) % count]
            edge = b - a
            edge_length = float(np.hypot(*edge))
            if edge_length <= 0.0:
                continue

            subdivisions = max(1, int(np.ceil(edge_length / panel_size)))
            for step in range(subdivisions):
                p0 = a + edge * (step / subdivisions)
                p1 = a + edge * ((step + 1) / subdivisions)
                mid = 0.5 * (p0 + p1)
                tangent = (p1 - p0) / np.hypot(*(p1 - p0))
                normal = np.array([-tangent[1], tangent[0]])

                probe = _PROBE_FRACTION * np.hypot(*(p1 - p0))
                positive = _region_at(mid + normal * probe, section)
                negative = _region_at(mid - normal * probe, section)

                positive_is_metal = isinstance(positive, ConductorRegion)
                negative_is_metal = isinstance(negative, ConductorRegion)

                if positive_is_metal and negative_is_metal:
                    continue  # buried inside metal

                if positive_is_metal or negative_is_metal:
                    metal = positive if positive_is_metal else negative
                    field_side = negative if positive_is_metal else positive
                    starts.append(p0)
                    ends.append(p1)
                    conductors.append(metal.name)
                    lambdas.append(0.0 + 0.0j)
                    field_eps.append(_permittivity_of(field_side, f_hz, vacuum))
                    continue

                eps_positive = _permittivity_of(positive, f_hz, vacuum)
                eps_negative = _permittivity_of(negative, f_hz, vacuum)
                if abs(eps_positive - eps_negative) <= 1e-12 * abs(eps_positive):
                    continue  # same material both sides: not an interface

                # n points from medium 1 (negative side) into medium 2 (positive).
                starts.append(p0)
                ends.append(p1)
                conductors.append(None)
                lambdas.append(
                    (eps_negative - eps_positive) / (eps_negative + eps_positive)
                )
                field_eps.append(1.0 + 0.0j)  # unused on interface panels

    if not starts:
        raise ValueError("the cross-section produced no panels")

    start = np.array(starts)
    end = np.array(ends)
    delta = end - start
    length = np.hypot(delta[:, 0], delta[:, 1])
    tangent = delta / length[:, None]
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])

    # Drop duplicates: two abutting regions each contribute the shared edge, and a
    # repeated panel would make the system singular. Keyed on midpoints snapped to a
    # grid a quarter of the smallest panel across, which is far finer than any real
    # separation and far coarser than floating-point noise.
    midpoint = 0.5 * (start + end)
    keep = _unique_rows(np.round(midpoint / (0.25 * length.min())).astype(np.int64))

    return _Panels(
        start=start[keep],
        end=end[keep],
        midpoint=midpoint[keep],
        tangent=tangent[keep],
        normal=normal[keep],
        length=length[keep],
        conductor=[conductors[i] for i in np.flatnonzero(keep)],
        lam=np.array(lambdas)[keep],
        eps_field=np.array(field_eps)[keep],
    )


def _unique_rows(values: np.ndarray) -> np.ndarray:
    """Boolean mask keeping the first occurrence of each distinct row."""
    _, first = np.unique(values, axis=0, return_index=True)
    keep = np.zeros(len(values), dtype=bool)
    keep[first] = True
    return keep


# ================================================================================
# Influence coefficients
# ================================================================================


def _local_coordinates(panels: _Panels, targets: np.ndarray):
    """``(u, v)`` of every target in every panel's local frame."""
    relative = targets[:, None, :] - panels.start[None, :, :]
    u = np.einsum("ijk,jk->ij", relative, panels.tangent)
    v = np.einsum("ijk,jk->ij", relative, panels.normal)
    return u, v


def potential_coefficients(panels: _Panels, targets: np.ndarray) -> np.ndarray:
    """Potential at each target from unit charge density on each panel.

    Closed form for a constant-density flat panel::

        phi = -(1/(2 pi eps0)) [ u ln r1 - (u - L) ln r2 - L + v (theta2 - theta1) ]

    The self term is the ``v -> 0``, ``u -> L/2`` limit, ``L (ln(L/2) - 1)``, which
    the general expression cannot evaluate directly because ``ln r`` is singular
    there.
    """
    u, v = _local_coordinates(panels, targets)
    length = panels.length[None, :]

    r1 = np.hypot(u, v)
    r2 = np.hypot(u - length, v)
    safe1 = np.where(r1 > 0.0, r1, 1.0)
    safe2 = np.where(r2 > 0.0, r2, 1.0)

    theta = np.arctan2(v, u - length) - np.arctan2(v, u)
    integral = u * np.log(safe1) - (u - length) * np.log(safe2) - length + v * theta

    return -integral / _TWO_PI_EPS0


def normal_field_coefficients(panels: _Panels, targets: np.ndarray) -> np.ndarray:
    """Normal field at each target (along that target panel's normal), per panel.

    ``E_local = (1/(2 pi eps0)) [ ln(r1/r2), theta2 - theta1 ]`` in the source
    panel's frame, projected onto the target panel's normal.
    """
    u, v = _local_coordinates(panels, targets)
    length = panels.length[None, :]

    r1 = np.hypot(u, v)
    r2 = np.hypot(u - length, v)
    safe1 = np.where(r1 > 0.0, r1, 1.0)
    safe2 = np.where(r2 > 0.0, r2, 1.0)

    e_u = np.log(safe1 / safe2) / _TWO_PI_EPS0
    e_v = (np.arctan2(v, u - length) - np.arctan2(v, u)) / _TWO_PI_EPS0

    # Back to global coordinates, then onto the *target* panel's normal.
    e_x = e_u * panels.tangent[None, :, 0] + e_v * panels.normal[None, :, 0]
    e_y = e_u * panels.tangent[None, :, 1] + e_v * panels.normal[None, :, 1]
    field = e_x * panels.normal[:, None, 0] + e_y * panels.normal[:, None, 1]

    # Principal value: a flat panel produces no field at a point lying *on* it. The
    # closed form returns the one-sided limit there instead, because
    # arctan2(0, negative) is pi rather than the symmetric zero.
    #
    # Detected geometrically rather than by zeroing the matrix diagonal. Diagonal
    # zeroing is right only when the targets happen to be the panel midpoints, and
    # would silently corrupt one entry per panel for any other target set -- which is
    # exactly what a test evaluating the field just above and below a panel does.
    tolerance = _ON_PANEL_TOLERANCE * length
    on_panel = (np.abs(v) <= tolerance) & (u >= -tolerance) & (u <= length + tolerance)
    return np.where(on_panel, 0.0, field)


# ================================================================================


def solve_capacitance_bem(
    section: CrossSection,
    f_hz: float = 1e9,
    vacuum: bool = False,
    panel_size: float | None = None,
    refinement: float = 1.0,
) -> CapacitanceResult:
    """Extract the capacitance matrix by the boundary-element method.

    Parameters
    ----------
    section
        The cross-section. Used directly -- this solver does not mesh.
    f_hz
        Frequency [Hz] for evaluating permittivity.
    vacuum
        Replace every permittivity with free space, giving ``C0`` for inductance.
    panel_size
        Target panel length [m]. Derived from the smallest conductor when omitted.
    refinement
        Scales the derived panel size. Below 1 refines; the knob for a convergence
        study.

    Returns
    -------
    A :class:`~fieldsolver.solvers.electrostatic_fem.CapacitanceResult`, the same
    type the FEM returns, so the two can be compared directly.

    Raises
    ------
    ValueError
        If any material is anisotropic, which this formulation cannot represent.
    """
    if panel_size is None:
        smallest = min(
            min(region.polygon.width, region.polygon.height)
            for region in section.conductors
        )
        panel_size = refinement * smallest / 6.0
    if panel_size <= 0.0:
        raise ValueError(f"panel_size must be positive, got {panel_size}")

    panels = _build_panels(section, panel_size, f_hz, vacuum)

    signal_names = [
        region.name for region in section.conductors if not region.is_reference
    ]
    if not signal_names:
        raise ValueError(
            "the cross-section has no signal conductors; every conductor is marked "
            "as a reference, so there is nothing to extract a capacitance for"
        )

    n = len(panels)
    is_conductor = np.array([name is not None for name in panels.conductor])

    potential = potential_coefficients(panels, panels.midpoint)
    normal_field = normal_field_coefficients(panels, panels.midpoint)

    system = np.zeros((n, n), dtype=complex)
    system[is_conductor] = potential[is_conductor]
    interface = ~is_conductor
    if np.any(interface):
        system[interface] = -2.0 * EPS0 * panels.lam[interface, None] * normal_field[interface]
        system[interface, np.flatnonzero(interface)] += 1.0

    capacitance = np.zeros((len(signal_names), len(signal_names)), dtype=complex)

    for column, driven in enumerate(signal_names):
        rhs = np.zeros(n, dtype=complex)
        for index, name in enumerate(panels.conductor):
            if name == driven:
                rhs[index] = 1.0

        charge_density = np.linalg.solve(system, rhs)

        # `charge_density` is the *total* (free + bound) charge of the equivalent
        # free-space problem. What a capacitance is defined by is the **free** charge
        # on the conductor, and the two differ by the permittivity of the medium
        # touching that panel: with E = 0 inside the metal, Gauss gives
        # E_n = sigma_free/(eps0 eps_r) in the real problem and E_n = sigma_total/eps0
        # in the equivalent one, so sigma_free = eps_r * sigma_total.
        #
        # Omitting this returns the vacuum capacitance regardless of the fill -- it
        # is what made a coaxial line filled with eps_r = 2.2 report exactly 1/2.2 of
        # its true capacitance, converged and stable at every panel size.
        charge = charge_density * panels.length * panels.eps_field

        for row, name in enumerate(signal_names):
            mask = np.array([panel == name for panel in panels.conductor])
            capacitance[row, column] = charge[mask].sum()

    scale = max(abs(panels.lam).max(), 0.0)
    if scale == 0.0 or not np.any(np.abs(capacitance.imag) > 1e-12 * np.abs(capacitance.real).max()):
        capacitance = capacitance.real.astype(float)

    return CapacitanceResult(
        maxwell=capacitance,
        conductor_names=tuple(signal_names),
        energy=0.5 * np.diag(np.atleast_2d(capacitance)).copy(),
    )
