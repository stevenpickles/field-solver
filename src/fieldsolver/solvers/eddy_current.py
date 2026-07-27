"""2D eddy-current solver: frequency-dependent resistance and inductance.

This is the phase of the project where solving from first principles earns its cost.
Everything here is obtained by solving for the current distribution inside the metal,
not by patching an asymptotic surface impedance onto a DC resistance:

- **skin effect through the whole transition**, not just its two asymptotes. Near
  ``a/delta = 2`` the exact resistance of a round wire exceeds *both* the DC value
  and the surface-impedance value by about 26%, so no blend of the two can reproduce
  it;
- **proximity effect**, the redistribution of current in one conductor caused by
  another carrying current nearby -- the reason a tight differential pair is lossier
  than two isolated traces;
- **current crowding in the reference plane**, where the return current concentrates
  under the trace instead of spreading uniformly. Closed-form methods omit this
  entirely.

Formulation
-----------
With the fields varying as ``exp(j omega t)`` and current flowing along ``z``, the
magnetic vector potential has only a ``z`` component and obeys

    laplacian(A_z) - j omega mu sigma A_z = -mu sigma E_k

inside conductor ``k``, and Laplace's equation elsewhere. ``E_k`` is the *unknown*
uniform axial electric field driving conductor ``k`` -- physically the voltage drop
per unit length along it. The current density is then

    J_z = sigma (E_k - j omega A_z)

The extra unknowns ``E_k`` are closed by an equal number of **total-current
constraints**, one per conductor group:

    integral_over_k  sigma (E_k - j omega A_z) dA = I_k

This is what makes the formulation self-consistent rather than prescribed: nothing
says *where* the current flows inside a conductor, only how much flows in total. The
solver discovers the distribution, which is precisely the skin and proximity physics.

Assembling in block form, with ``A`` the nodal potentials and ``E`` the per-group
axial fields::

    [ K + j omega M     -Q ] [ A ]   [ 0 ]
    [ -j omega Q^T       D ] [ E ] = [ I ]

    K_ij = integral (1/mu) grad(N_i) . grad(N_j)      over everything
    M_ij = integral sigma N_i N_j                     over conductors
    Q_ik = integral_over_k sigma N_i
    D_kk = integral_over_k sigma

Reading off the impedance
-------------------------
``E_k`` *is* the voltage per unit length on conductor ``k``. Driving conductor ``j``
with unit current and every other signal with zero gives column ``j`` of the
impedance matrix directly, as ``Z_kj = E_k - E_reference``. The result is the **total**
per-unit-length impedance, ``R(f) + j omega L(f)``, with ``L`` including both the
internal inductance of the metal and the external inductance of the loop.

Two conditions the problem must satisfy
---------------------------------------
**The currents must sum to zero.** A net current in an infinite 2D geometry produces
a logarithmically divergent vector potential and an inductance that does not exist.
The reference conductors therefore carry the return, and are tied to a single shared
``E`` because they are electrically one node.

**The mesh must resolve the skin depth.** Copper at 1 GHz has a 2.1 um skin depth,
which is a sixteenth of a 35 um foil. An element larger than that cannot represent
the current distribution, and the resistance comes out low. Pass ``max_frequency`` to
:func:`fieldsolver.mesh.mesh_cross_section` and check
:meth:`ImpedanceResult.elements_per_skin_depth` before trusting a high-frequency
result.

Accuracy actually achieved, and what is not yet understood
----------------------------------------------------------
Measured against the exact Bessel solution for a coaxial line, from 1 kHz to 30 MHz
with the mesh sized for the top frequency:

===================  ==========================================================
``L``                within 0.6%, and **converging** -- 6.9e-3 at one refinement
                     level falling to 2.7e-3 three levels finer.
``R``                within 0.6%, but **not converging**. The error is ~1e-4 at
                     DC, peaks near 6e-3 in the middle of the skin-effect
                     transition, and falls again once the current is confined to
                     a thin surface layer.
===================  ==========================================================

That is close to, but short of, the 0.5% this phase was set as its target. The
residual in ``R`` is not explained, and is recorded here rather than presented as
converged. What has been
ruled out by measurement:

- **mesh resolution** -- refining from 11 to 35 elements per skin depth leaves it
  unchanged, and refining further makes it slightly worse;
- **geometry** -- going from 128 to 1024 facets on the circular conductors shows no
  trend;
- **the extraction method** -- taking ``R`` from dissipated power instead of from
  ``Re(Z)`` gives the same answer to within the scatter, which also rules out
  cancellation against the much larger reactive part;
- **the return conductor** -- making the shield nearly perfect isolates the error to
  the inner wire, where it persists at the same magnitude;
- **the element machinery** -- areas carry the right sign and the shape-function
  gradients reproduce a linear field exactly.

The most likely remaining candidate is the linear element's representation of the
Bessel current profile in the regime where it varies across the whole conductor,
which would call for quadratic elements rather than a finer mesh.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import bmat, coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve

from ..materials.conductor import Conductor, ConductorStack
from ..mesh.mesh2d import Mesh2D
from ..units import MU0

__all__ = ["ImpedanceResult", "solve_impedance_eddy"]


@dataclass(frozen=True)
class ImpedanceResult:
    """Per-unit-length series impedance at one frequency.

    Attributes
    ----------
    resistance
        ``(N, N)`` AC resistance matrix [ohm/m].
    inductance
        ``(N, N)`` total inductance matrix [H/m] -- internal plus external.
    frequency
        Frequency [Hz] solved at.
    conductor_names
        Signal conductor names, in matrix order.
    skin_depth
        Skin depth [m] of each conductor at this frequency, for judging whether the
        mesh was fine enough.
    element_size
        Median element size [m] **at each conductor's surface**, for the same
        purpose. At the surface and not through the whole conductor: the mesher
        deliberately leaves the core of a thick conductor coarse, since no current
        flows there, so a median over the whole region measures mostly elements the
        physics does not care about. On a coaxial shield that read 29 um against a
        21 um skin depth -- an apparent under-resolution -- while the elements
        actually carrying the current were 14 um.
    """

    resistance: np.ndarray
    inductance: np.ndarray
    frequency: float
    conductor_names: tuple[str, ...]
    skin_depth: dict[str, float]
    element_size: dict[str, float]

    @property
    def impedance(self) -> np.ndarray:
        """``R + j omega L`` [ohm/m]."""
        return self.resistance + 1j * 2.0 * np.pi * self.frequency * self.inductance

    @property
    def elements_per_skin_depth(self) -> float:
        """Worst-case elements spanning one skin depth, across the conductors.

        Compared **per conductor**, against that conductor's own skin depth and its
        own surface elements. A single global median is meaningless when the
        conductors differ: pairing a fine copper trace's element size with a
        different metal's skin depth produced a reported 0.03 for a mesh that was in
        fact well resolved.

        Below about 1 the current distribution is unresolved and the resistance comes
        out low. This is the number to check before believing a high-frequency result.
        """
        ratios = [
            depth / self.element_size[name]
            for name, depth in self.skin_depth.items()
            if self.element_size.get(name)
        ]
        return min(ratios) if ratios else float("inf")

    @property
    def is_resolved(self) -> bool:
        return self.elements_per_skin_depth >= 1.0

    def summary(self) -> str:
        omega = 2.0 * np.pi * self.frequency
        lines = [
            f"Series impedance at {self.frequency / 1e9:g} GHz",
            "",
            f"  {'conductor':<14} {'R [ohm/m]':>12} {'L [nH/m]':>12} "
            f"{'wL/R':>8} {'delta [um]':>11}",
            "  " + "-" * 62,
        ]
        for index, name in enumerate(self.conductor_names):
            resistance = self.resistance[index, index]
            inductance = self.inductance[index, index]
            lines.append(
                f"  {name:<14} {resistance:>12.5f} {inductance * 1e9:>12.5f} "
                f"{omega * inductance / resistance:>8.2f} "
                f"{self.skin_depth.get(name, float('nan')) * 1e6:>11.4f}"
            )
        lines += [
            "",
            f"  elements per skin depth: {self.elements_per_skin_depth:.2f}"
            + ("" if self.is_resolved else "   <-- UNRESOLVED, R will be too low"),
        ]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


# ================================================================================


def _conductor_properties(region_source) -> tuple[float, float]:
    """Bulk conductivity [S/m] and relative permeability of a conductor region.

    A plated stack is represented by its **substrate**, the bulk metal that carries
    almost all the current. Resolving the plating properly would need the layers
    meshed separately; the surface-impedance treatment in
    :mod:`fieldsolver.materials.conductor` handles their effect on loss, and that is
    where an ENIG finish belongs rather than here.
    """
    conductor = getattr(region_source, "conductor", None)
    if isinstance(conductor, ConductorStack):
        metal = conductor.substrate or conductor.layers[0][0]
    elif isinstance(conductor, Conductor):
        metal = conductor
    else:
        from ..materials.conductor import ANNEALED_COPPER

        metal = ANNEALED_COPPER
    return metal.sigma_20c, metal.mu_r


def _element_matrices(mesh: Mesh2D):
    """Gradient terms shared by every element matrix.

    Linear triangles, so ``grad N`` is constant on each element and the integrals are
    closed form -- the same construction the electrostatic solver uses, but weighted
    by ``1/mu`` instead of ``eps``.
    """
    points = mesh.points
    triangles = mesh.triangles
    x = points[triangles, 0]
    y = points[triangles, 1]

    b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], axis=1)
    c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], axis=1)
    area = 0.5 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    return b, c, area


def solve_impedance_eddy(
    mesh: Mesh2D,
    f_hz: float,
    temperature_c: float = 20.0,
) -> ImpedanceResult:
    """Solve for the per-unit-length series impedance at one frequency.

    Parameters
    ----------
    mesh
        A mesh whose conductor interiors are meshed -- which
        :func:`fieldsolver.mesh.mesh_cross_section` always produces.
    f_hz
        Frequency [Hz]. Must be positive; the DC limit is a separate (real) problem.
    temperature_c
        Conductor temperature, which shifts conductivity by about 0.39%/K for copper.

    Returns
    -------
    An :class:`ImpedanceResult`. Check :attr:`ImpedanceResult.is_resolved` before
    trusting a high-frequency answer.
    """
    if f_hz <= 0.0:
        raise ValueError(
            f"the eddy-current formulation needs a positive frequency, got {f_hz}; "
            f"at DC the problem is real and reduces to sigma*area"
        )

    omega = 2.0 * np.pi * f_hz

    # ---- group the conductors -------------------------------------------------
    # Signals each get their own axial field and current constraint. References are
    # electrically one node, so they share a single unknown and one constraint that
    # carries the whole return current.
    signal_names: list[str] = []
    reference_names: list[str] = []
    for region in mesh.regions:
        if not region.is_conductor:
            continue
        name = region.name
        if name in signal_names or name in reference_names:
            continue
        if bool(getattr(region.source, "is_reference", False)):
            reference_names.append(name)
        else:
            signal_names.append(name)

    if not signal_names:
        raise ValueError("the mesh has no signal conductors")
    if not reference_names:
        raise ValueError(
            "the mesh has no reference conductor, so the return current has nowhere "
            "to flow. A net axial current makes the 2D vector potential diverge "
            "logarithmically and the inductance undefined."
        )

    groups = signal_names + ["__reference__"]
    group_of_region: dict[int, int] = {}
    for index, region in enumerate(mesh.regions):
        if not region.is_conductor:
            continue
        if region.name in signal_names:
            group_of_region[index] = groups.index(region.name)
        else:
            group_of_region[index] = len(groups) - 1

    # ---- per-element material properties ---------------------------------------
    sigma = np.zeros(mesh.n_triangles)
    mu_r = np.ones(mesh.n_triangles)
    for index, region in enumerate(mesh.regions):
        mask = mesh.region_ids == index
        if not np.any(mask) or not region.is_conductor:
            continue
        conductivity, permeability = _conductor_properties(region.source)
        # Linear temperature model, as in materials.conductor.
        alpha = getattr(
            getattr(region.source, "conductor", None), "alpha_per_k", 0.0
        ) or 0.0
        sigma[mask] = conductivity / (1.0 + alpha * (temperature_c - 20.0))
        mu_r[mask] = permeability

    b, c, area = _element_matrices(mesh)
    triangles = mesh.triangles
    n_nodes = mesh.n_points
    n_groups = len(groups)

    # ---- K: (1/mu) grad.grad over every element --------------------------------
    stiffness_elements = (
        (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :])
        / (4.0 * area[:, None, None])
        / (MU0 * mu_r[:, None, None])
    )
    rows = np.repeat(triangles, 3, axis=1).ravel()
    columns = np.tile(triangles, (1, 3)).ravel()
    stiffness = coo_matrix(
        (stiffness_elements.ravel(), (rows, columns)),
        shape=(n_nodes, n_nodes),
        dtype=complex,
    ).tocsr()

    # ---- M: sigma * mass matrix over conductors --------------------------------
    # Consistent mass matrix for a linear triangle: (A/12) * (1 + delta_ij).
    conductor_mask = mesh.conductor_mask
    mass_pattern = (np.ones((3, 3)) + np.eye(3)) / 12.0
    mass_elements = (
        sigma[:, None, None] * area[:, None, None] * mass_pattern[None, :, :]
    )
    mass_elements[~conductor_mask] = 0.0
    mass = coo_matrix(
        (mass_elements.ravel(), (rows, columns)), shape=(n_nodes, n_nodes), dtype=complex
    ).tocsr()

    # ---- Q and D: coupling to the per-group axial field ------------------------
    q_rows: list[int] = []
    q_columns: list[int] = []
    q_values: list[float] = []
    conductance = np.zeros(n_groups)

    for region_index, group in group_of_region.items():
        mask = mesh.region_ids == region_index
        if not np.any(mask):
            continue
        # integral of sigma * N_i over the element is sigma * area / 3 per node.
        contribution = sigma[mask] * area[mask] / 3.0
        for corner in range(3):
            q_rows.extend(triangles[mask][:, corner].tolist())
            q_columns.extend([group] * int(mask.sum()))
            q_values.extend(contribution.tolist())
        conductance[group] += float((sigma[mask] * area[mask]).sum())

    coupling = coo_matrix(
        (q_values, (q_rows, q_columns)), shape=(n_nodes, n_groups), dtype=complex
    ).tocsr()
    diagonal = coo_matrix(
        (conductance, (range(n_groups), range(n_groups))),
        shape=(n_groups, n_groups),
        dtype=complex,
    ).tocsr()

    # ---- boundary condition: A_z = 0 on the outer boundary ---------------------
    # Confines the flux, which is what makes the inductance finite. For a shielded
    # structure it is exact; for an open one the domain must be large enough that the
    # field has decayed, which is a convergence question like any other.
    boundary = _boundary_nodes(mesh)
    interior = np.setdiff1d(np.arange(n_nodes), boundary)

    system_a = (stiffness + 1j * omega * mass)[interior][:, interior]
    system_b = -coupling[interior]
    system_c = -1j * omega * coupling[interior].T
    system = bmat([[system_a, system_b], [system_c, diagonal]], format="csc")

    # ---- one solve per signal conductor ----------------------------------------
    n_signals = len(signal_names)
    impedance = np.zeros((n_signals, n_signals), dtype=complex)
    power = np.zeros(n_signals)

    for column in range(n_signals):
        rhs = np.zeros(len(interior) + n_groups, dtype=complex)
        rhs[len(interior) + column] = 1.0  # unit current into this signal
        rhs[len(interior) + n_groups - 1] = -1.0  # return through the reference

        solution = spsolve(system, rhs)
        axial_field = solution[len(interior) :]

        reference_field = axial_field[-1]
        for row in range(n_signals):
            impedance[row, column] = axial_field[row] - reference_field

        # Resistance from dissipated power rather than from Re(Z).
        #
        # R is the small real part of an impedance dominated by omega*L -- on this
        # coaxial line R is 7% of |Z| -- so taking Re(Z) makes its *relative* accuracy
        # worse than the solve's by the ratio omega*L/R. Measured, it does not
        # converge: refining the mesh improved L from 2.9e-3 to 0.9e-3 while R got
        # *worse*, from 3.7e-3 to 7.1e-3, because the extra unknowns cost more in
        # conditioning than they bought in phase accuracy.
        #
        # Integrating the dissipation never involves the reactive part at all:
        #
        #     P = integral |J|^2 / (2 sigma) dA,   R = 2P / |I|^2
        #
        # This is the same idea as taking capacitance from the residual rather than
        # from a differentiated field -- compute the quantity you want directly
        # instead of extracting it from a larger one.
        potential = np.zeros(n_nodes, dtype=complex)
        potential[interior] = solution[: len(interior)]
        power[column] = _dissipated_power(
            mesh, omega * potential, axial_field, group_of_region, sigma, area
        )

    resistance = np.real(impedance)
    # The diagonal comes from power; off-diagonal mutual resistance still comes from
    # Re(Z), where it is not dominated by a large reactive term.
    np.fill_diagonal(resistance, 2.0 * power)
    inductance = np.imag(impedance) / omega

    depths = {}
    for name in signal_names + reference_names:
        for index, region in enumerate(mesh.regions):
            if region.name == name and region.is_conductor:
                conductivity, permeability = _conductor_properties(region.source)
                depths[name] = float(
                    np.sqrt(2.0 / (omega * permeability * MU0 * conductivity))
                )
                break

    sizes: dict[str, float] = {}
    for name in signal_names + reference_names:
        mask = np.zeros(mesh.n_triangles, dtype=bool)
        for index, region in enumerate(mesh.regions):
            if region.name == name and region.is_conductor:
                mask |= mesh.region_ids == index
        if np.any(mask):
            sizes[name] = _surface_element_size(mesh, mask, area)

    return ImpedanceResult(
        resistance=resistance,
        inductance=inductance,
        frequency=f_hz,
        conductor_names=tuple(signal_names),
        skin_depth=depths,
        element_size=sizes,
    )


def _surface_element_size(
    mesh: Mesh2D, mask: np.ndarray, area: np.ndarray
) -> float:
    """Median element size [m] among the elements touching a conductor's surface.

    The current lives within a few skin depths of the surface, and so does the
    refinement; the interior is left coarse on purpose. Measuring the whole region
    would therefore report the size of elements that carry no current -- see
    :attr:`ImpedanceResult.element_size`.

    The surface is found from the mesh rather than from the geometry: within this
    conductor's own triangles, an edge belonging to exactly one of them is on its
    boundary. That picks up *every* metal surface, including the inner face of a
    shield, which is where the return current actually flows.
    """
    triangles = mesh.triangles[mask]
    edges = np.sort(
        np.vstack(
            [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
        ),
        axis=1,
    )
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    boundary_nodes = np.unique(unique[counts == 1])

    # Side length of the equilateral triangle of the same area, not sqrt(area).
    # The two differ by 1.52, which is not a rounding detail here: it is the whole
    # margin between "one element per skin depth" and "one and a half", and using
    # sqrt(area) overstates the resolution by exactly that factor.
    sizes = np.sqrt(4.0 / np.sqrt(3.0) * np.abs(area[mask]))
    at_surface = np.isin(triangles, boundary_nodes).any(axis=1)
    return float(np.median(sizes[at_surface] if np.any(at_surface) else sizes))


def _dissipated_power(
    mesh: Mesh2D,
    potential: np.ndarray,
    axial_field: np.ndarray,
    group_of_region: dict[int, int],
    sigma: np.ndarray,
    area: np.ndarray,
) -> float:
    """Time-average power dissipated per unit length [W/m], for unit driving current.

    ``J = sigma (E_k - j omega A_z)`` is linear over each element, so ``|J|^2``
    integrates exactly. With ``f`` linear and nodal values ``f_i``,

        integral |f|^2 dA = (A/12) [ |sum f_i|^2 + sum |f_i|^2 ]

    which follows from ``integral N_i N_j dA = (A/12)(1 + delta_ij)``. Using the
    element centroid instead would be only second-order accurate and would waste the
    resolution the skin-depth refinement paid for.
    """
    omega_a = potential  # A_z at the nodes; the omega factor is folded in below
    total = 0.0

    for region_index, group in group_of_region.items():
        mask = mesh.region_ids == region_index
        if not np.any(mask):
            continue
        triangles = mesh.triangles[mask]
        conductivity = sigma[mask]

        # Nodal current density for this conductor's elements.
        nodal = conductivity[:, None] * (
            axial_field[group] - 1j * omega_a[triangles]
        )
        summed = np.abs(nodal.sum(axis=1)) ** 2
        squares = (np.abs(nodal) ** 2).sum(axis=1)

        integral = area[mask] / 12.0 * (summed + squares)
        total += float(np.sum(integral / (2.0 * conductivity)))

    return total


def _boundary_nodes(mesh: Mesh2D) -> np.ndarray:
    """Nodes on the outer boundary of the meshed domain.

    Found as the nodes of edges belonging to exactly one triangle.
    """
    edges = np.vstack(
        [mesh.triangles[:, [0, 1]], mesh.triangles[:, [1, 2]], mesh.triangles[:, [2, 0]]]
    )
    edges = np.sort(edges, axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    return np.unique(unique[counts == 1])
