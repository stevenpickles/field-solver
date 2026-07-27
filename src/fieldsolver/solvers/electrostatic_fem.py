"""Electrostatic finite-element solver: capacitance from the cross-section.

Solves the anisotropic Laplace equation

    div( eps . grad(phi) ) = 0

on the dielectric part of the cross-section, with every conductor held at a fixed
potential, and extracts the multi-conductor capacitance matrix.

How the charge is extracted, and why it matters
-----------------------------------------------
The obvious route to capacitance is the stored energy, ``C = 2W/V^2``. This solver
uses the **residual** (or reaction) method instead: after solving, the charge on
conductor *j* is the sum of the assembled residual over that conductor's nodes,

    Q_j = sum_{i in conductor j} (K phi)_i

which is exactly the discrete statement of Gauss's law around the conductor. It costs
nothing extra -- ``K`` and ``phi`` are already in hand -- and it converges faster than
integrating the field over a surface, because the residual inherits the variational
superconvergence of the energy rather than the lower accuracy of a differentiated
finite-element solution. Differentiating ``phi`` to get E and integrating it around a
contour loses an order of accuracy and is sensitive to where the contour is drawn.

Conductors are meshed but not solved
------------------------------------
The mesher fills conductor interiors with elements because the Phase 3 eddy-current
solver needs them. Electrostatically a conductor is an equipotential, so every node
belonging to a conductor -- interior and boundary alike -- becomes a Dirichlet
constraint, and conductor elements are left out of the assembly entirely. The
residual sum above is then taken over that whole node set, which is equivalent to a
surface integral around the conductor but needs no surface extraction.

Boundary conditions on the truncated domain
-------------------------------------------
The outer boundary carries the natural condition, ``dphi/dn = 0``, which is what a
finite-element formulation gives when nothing is imposed. Physically it is a magnetic
wall: field lines meet it at right angles, mirroring the structure. For a stripline
that is nearly exact, since the reference planes already enclose the field.

For an open structure such as microstrip it is an approximation, and a sharper one
than it looks. Mirroring *suppresses* the fringing field, so the error is one-sided
and always removes capacitance. Measured on a 5 mil microstrip over 200 um of FR-4:
with the domain ending at the top of the solder mask, the extracted capacitance is
**10.2% low** -- a 5% impedance error, in the optimistic direction, on a solve that
converges cleanly and passes every symmetry and identity check in the suite.

The cure is to carry the domain far enough out that the answer has stopped moving,
which for the air above a microstrip means roughly eight substrate heights. The
presets do that by declaring an explicit air region rather than relying on whatever
the bounding box happened to be; see
:data:`fieldsolver.stackup.presets.DEFAULT_AIR_FACTOR` for the measured table and
``tests/convergence/test_truncation.py`` for the sweep that keeps it honest.

The boundary-element engine has no wall at all, which is why the project carries it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from ..mesh.mesh2d import Mesh2D, RegionKind
from ..units import EPS0

__all__ = ["CapacitanceResult", "solve_capacitance_fem"]


@dataclass(frozen=True)
class CapacitanceResult:
    """Per-unit-length capacitance of a multi-conductor cross-section.

    Attributes
    ----------
    maxwell
        ``(N, N)`` Maxwell (short-circuit) capacitance matrix [F/m], where
        ``Q_i = sum_j maxwell[i, j] * V_j``. Diagonal entries are positive, off
        diagonal negative. Complex when the permittivity is complex, in which case
        the imaginary part carries the dielectric loss.
    conductor_names
        Signal conductor names, in the row/column order of the matrix.
    energy
        Stored energy [J/m] for each unit-potential excitation, used as an
        independent cross-check on the residual-based charge.
    """

    maxwell: np.ndarray
    conductor_names: tuple[str, ...]
    energy: np.ndarray

    @property
    def n_conductors(self) -> int:
        return len(self.conductor_names)

    @property
    def self_capacitance(self) -> np.ndarray:
        """Capacitance of each conductor to everything else [F/m].

        The row sums of the Maxwell matrix. This is what a capacitance meter reads
        between one conductor and all others tied together.
        """
        return np.asarray(self.maxwell.sum(axis=1)).ravel()

    @property
    def mutual_capacitance(self) -> np.ndarray:
        """Lumped ("SPICE") capacitance matrix [F/m].

        Off-diagonal entries are the positive coupling capacitances between
        conductor pairs, and diagonal entries the capacitance to the reference. This
        is the form a circuit simulator expects; the Maxwell matrix is the form the
        physics produces.
        """
        lumped = -np.array(self.maxwell, copy=True)
        np.fill_diagonal(lumped, self.self_capacitance)
        return lumped

    def energy_capacitance(self) -> np.ndarray:
        """Diagonal capacitance from stored energy, ``C_kk = 2W_k``.

        **Not an independent check on the residual method, despite appearances.**
        The residual vanishes on every free node -- that is the equation being
        solved -- so ``phi^T K phi`` collapses to the sum of the residual over the
        driven conductor, making ``2W`` and ``Q`` the same number by construction
        rather than by agreement. They match to the last printed digit for exactly
        that reason.

        It remains useful as a solver-health check: a mismatch means the linear
        solve did not converge, since the identity holds regardless of mesh quality.
        Genuine independent validation comes from the boundary-element solver.
        """
        return 2.0 * self.energy

    def summary(self) -> str:
        lines = [f"Capacitance [pF/m], {self.n_conductors} conductor(s):", ""]
        header = "  " + " ".join(f"{name:>14}" for name in self.conductor_names)
        lines.append(f"  {'':<14}{header}")
        for index, name in enumerate(self.conductor_names):
            row = " ".join(
                f"{np.real(self.maxwell[index, column]) * 1e12:>14.5f}"
                for column in range(self.n_conductors)
            )
            lines.append(f"  {name:<14}  {row}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


# ================================================================================


def _element_permittivity(
    mesh: Mesh2D, f_hz: float, vacuum: bool, background_eps: complex | None
) -> np.ndarray:
    """Per-element in-plane permittivity tensor diagonal ``(eps_xx, eps_yy)``.

    The cross-section frame has ``y`` as the board normal, so ``eps_yy`` is the
    through-thickness value and ``eps_xx`` the in-plane one. Reversing them would
    put the wrong permittivity in the direction that dominates stripline impedance.
    """
    values = np.zeros((mesh.n_triangles, 2), dtype=complex)

    for index, region in enumerate(mesh.regions):
        mask = mesh.region_ids == index
        if not np.any(mask):
            continue

        if region.kind is RegionKind.DIELECTRIC and region.source is not None:
            tensor = region.source.material.permittivity_tensor(f_hz)
            eps_xx, eps_yy = complex(tensor[0]), complex(tensor[1])
        elif region.kind is RegionKind.BACKGROUND and background_eps is not None:
            eps_xx = eps_yy = background_eps
        else:
            # Background defaults to air. Conductor elements are excluded from the
            # assembly entirely, so their value is never used -- but it must still
            # be a number, and a conductor carries no permittivity to read.
            eps_xx = eps_yy = 1.0 + 0.0j

        if vacuum:
            eps_xx = eps_yy = 1.0 + 0.0j

        values[mask, 0] = eps_xx
        values[mask, 1] = eps_yy

    return values * EPS0


def _assemble_stiffness(
    mesh: Mesh2D, permittivity: np.ndarray, active: np.ndarray
) -> csr_matrix:
    """Assemble the eps-weighted stiffness matrix over the active elements.

    Linear (P1) triangles: the gradient of each shape function is constant on the
    element, so the element matrix is closed form. With
    ``b_i = y_j - y_k`` and ``c_i = x_k - x_j`` taken cyclically,

        grad N_i = (b_i, c_i) / 2A
        K_ij     = (eps_xx * b_i * b_j + eps_yy * c_i * c_j) / 4A
    """
    points = mesh.points
    triangles = mesh.triangles[active]
    eps = permittivity[active]

    x = points[triangles, 0]
    y = points[triangles, 1]

    b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], axis=1)
    c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], axis=1)

    area = 0.5 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    if np.any(np.abs(area) < 1e-30):
        raise ValueError("the mesh contains a degenerate element with zero area")

    # K_ij for every element at once: (n_elements, 3, 3)
    scale = 1.0 / (4.0 * area)
    element = (
        eps[:, 0, None, None] * (b[:, :, None] * b[:, None, :])
        + eps[:, 1, None, None] * (c[:, :, None] * c[:, None, :])
    ) * scale[:, None, None]

    rows = np.repeat(triangles, 3, axis=1).ravel()
    columns = np.tile(triangles, (1, 3)).ravel()

    matrix = coo_matrix(
        (element.ravel(), (rows, columns)),
        shape=(mesh.n_points, mesh.n_points),
        dtype=complex,
    )
    return matrix.tocsr()


def _conductor_node_sets(mesh: Mesh2D) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Nodes belonging to each conductor, and the union of them all.

    A conductor's node set includes its interior nodes, not only its boundary. The
    whole body is an equipotential, and constraining all of it lets the residual sum
    stand in for a surface integral.
    """
    per_conductor: dict[str, list[np.ndarray]] = {}
    for index, region in enumerate(mesh.regions):
        if not region.is_conductor:
            continue
        nodes = np.unique(mesh.triangles[mesh.region_ids == index])
        per_conductor.setdefault(region.name, []).append(nodes)

    merged = {
        name: np.unique(np.concatenate(chunks)) for name, chunks in per_conductor.items()
    }
    if not merged:
        raise ValueError("the mesh contains no conductor regions")

    everything = np.unique(np.concatenate(list(merged.values())))
    return merged, everything


def _reachable_from_conductors(
    mesh: Mesh2D, active: np.ndarray, conductor_nodes: np.ndarray
) -> np.ndarray:
    """Mask of nodes connected to at least one conductor through the field region.

    A patch of dielectric that touches no conductor has no boundary condition at all:
    its potential is undefined, only its charge is, and the stiffness matrix restricted
    to it is exactly singular. This is not a contrived case -- the air outside a
    coaxial shield is exactly such a region, bounded by the shield on one side and by
    the domain's natural (Neumann) truncation on the other, and it made the first
    coaxial solve fail with "Matrix is exactly singular".

    Such a region carries no field and contributes nothing to the capacitance, so it
    is simply excluded rather than being artificially grounded, which would invent a
    conductor that is not there.
    """
    triangles = mesh.triangles[active]
    n = mesh.n_points

    # Adjacency over the field region only: an edge exists where two nodes share an
    # active element.
    rows = np.concatenate([triangles[:, 0], triangles[:, 1], triangles[:, 2]])
    columns = np.concatenate([triangles[:, 1], triangles[:, 2], triangles[:, 0]])
    graph = coo_matrix(
        (np.ones(len(rows)), (rows, columns)), shape=(n, n)
    ).tocsr()

    labels = connected_components(graph, directed=False)[1]
    grounded = np.unique(labels[conductor_nodes])
    return np.isin(labels, grounded)


def solve_capacitance_fem(
    mesh: Mesh2D,
    f_hz: float = 1e9,
    vacuum: bool = False,
    reference: str | None = None,
) -> CapacitanceResult:
    """Extract the capacitance matrix from a meshed cross-section.

    Parameters
    ----------
    mesh
        A conforming mesh from :func:`fieldsolver.mesh.mesh_cross_section`.
    f_hz
        Frequency [Hz] at which to evaluate the permittivity. Only matters for
        dispersive or lossy materials; the electrostatic problem itself is
        frequency independent.
    vacuum
        Replace every permittivity with that of free space. The resulting ``C0`` is
        what gives the inductance, via ``L = mu0 * eps0 * C0^-1``.
    reference
        Name of the conductor to treat as the voltage reference. Defaults to
        grounding every conductor marked as a reference in the cross-section.

    Returns
    -------
    A :class:`CapacitanceResult` whose matrix is ordered by signal conductor name.

    Notes
    -----
    One solve is performed per signal conductor, each with that conductor at 1 V and
    all others at 0 V. The matrix is symmetric in exact arithmetic; the asymmetry of
    the computed result is a useful error indicator and is available as
    ``abs(C - C.T).max()``.
    """
    conductor_nodes, all_conductor_nodes = _conductor_node_sets(mesh)

    signal_names: list[str] = []
    reference_names: list[str] = []
    for region in mesh.regions:
        if not region.is_conductor or region.name in signal_names + reference_names:
            continue
        is_reference = (
            region.name == reference
            if reference is not None
            else bool(getattr(region.source, "is_reference", False))
        )
        (reference_names if is_reference else signal_names).append(region.name)

    if not signal_names:
        raise ValueError(
            "the cross-section has no signal conductors; every conductor is marked "
            "as a reference, so there is nothing to extract a capacitance for"
        )

    permittivity = _element_permittivity(mesh, f_hz, vacuum, background_eps=None)
    active = mesh.dielectric_mask
    if not np.any(active):
        raise ValueError("the mesh has no dielectric elements to solve on")

    stiffness = _assemble_stiffness(mesh, permittivity, active)

    free = np.ones(mesh.n_points, dtype=bool)
    free[all_conductor_nodes] = False
    free &= _reachable_from_conductors(mesh, active, all_conductor_nodes)

    free_indices = np.flatnonzero(free)
    if not free_indices.size:
        raise ValueError("every node is constrained; the mesh has no field region")

    k_ff = stiffness[free_indices][:, free_indices].tocsc()
    k_fc = stiffness[free_indices][:, all_conductor_nodes]

    n_signals = len(signal_names)
    capacitance = np.zeros((n_signals, n_signals), dtype=complex)
    energies = np.zeros(n_signals, dtype=complex)

    for column, driven in enumerate(signal_names):
        potential = np.zeros(mesh.n_points, dtype=complex)
        potential[conductor_nodes[driven]] = 1.0

        # Solve K_ff phi_f = -K_fc phi_c for the free nodes.
        rhs = -(k_fc @ potential[all_conductor_nodes])
        potential[free_indices] = spsolve(k_ff, rhs)

        residual = stiffness @ potential
        for row, name in enumerate(signal_names):
            capacitance[row, column] = residual[conductor_nodes[name]].sum()

        energies[column] = 0.5 * potential @ residual

    # Return a real matrix for a lossless problem, so callers are not forced to take
    # .real everywhere. The comparison must be *relative*: permittivity in SI is of
    # order 1e-11, and numpy.allclose's default absolute tolerance of 1e-8 would
    # declare every real laminate lossless -- FR-4 at Df 0.02 has an imaginary part
    # near 7e-13, which is a hundred-thousandth of that threshold.
    scale = np.abs(permittivity.real).max()
    has_loss = bool(np.any(np.abs(permittivity.imag) > 1e-12 * scale))
    if not has_loss:
        capacitance = capacitance.real.astype(float)
        energies = energies.real.astype(float)

    return CapacitanceResult(
        maxwell=capacitance,
        conductor_names=tuple(signal_names),
        energy=energies,
    )
