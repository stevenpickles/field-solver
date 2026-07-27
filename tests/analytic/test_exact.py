"""Validate the analytic oracle against its own asymptotic limits.

The oracle is ground truth for every solver, so it needs ground truth of its own.
Each closed form here is checked against limits that are independently known:
DC resistance from cross-sectional area, high-frequency resistance from surface
impedance, wide-strip impedance from the parallel-plate value, and so on. A
formula that reproduces both of its asymptotes *and* the correct behaviour in
between is very unlikely to be wrong in the middle.
"""

from __future__ import annotations

import numpy as np
import pytest

from . import exact as E

SIGMA_CU = 5.8e7  # S/m, annealed copper at 20 C

# A representative small coax, dimensioned so that the shield wall is a few skin
# depths at GHz frequencies and much thinner than one at kHz -- i.e. the transition
# region lands inside the sweep range.
A_IN = 0.5e-3  # inner conductor radius
B_SH = 1.6e-3  # shield inner radius
C_SH = 2.0e-3  # shield outer radius


# ================================================================================
# Static parameters
# ================================================================================


def test_coax_z0_equals_sqrt_l_over_c():
    """Z0 must equal sqrt(L/C); the three formulas must be mutually consistent."""
    for eps_r in (1.0, 2.1, 4.3, 10.2):
        c = E.coax_capacitance(A_IN, B_SH, eps_r)
        ell = E.coax_inductance(A_IN, B_SH)
        assert E.coax_impedance(A_IN, B_SH, eps_r) == pytest.approx(
            np.sqrt(ell / c), rel=1e-14
        )


def test_coax_lc_product_gives_light_speed():
    """In a homogeneous medium, 1/sqrt(LC) must be exactly the medium's wave speed.

    This checks that the C and L formulas are consistent with each other and with
    the values of eps0 and mu0 -- an error in either constant shows up here.
    """
    for eps_r in (1.0, 2.2, 4.3):
        c = E.coax_capacitance(A_IN, B_SH, eps_r)
        ell = E.coax_inductance(A_IN, B_SH)
        v = 1.0 / np.sqrt(ell * c)
        assert v == pytest.approx(E.C0 / np.sqrt(eps_r), rel=1e-9)


def test_coax_matches_standard_cable_impedances():
    """Nominal RG-58 and RG-59 geometries must land on their rated impedances."""
    assert E.coax_impedance(0.45e-3, 1.47e-3, 2.25) == pytest.approx(50.0, abs=3.0)
    assert E.coax_impedance(0.29e-3, 1.85e-3, 2.25) == pytest.approx(75.0, abs=3.0)


def test_wire_above_ground_is_two_wire_by_images():
    """A wire at height h over a plane equals half of a two-wire line at spacing 2h.

    The plane is the symmetry plane of the two-wire problem, so the capacitance to
    it is twice the series capacitance between the two wires.
    """
    a, h = 0.2e-3, 2.0e-3
    assert E.wire_above_ground_capacitance(a, h) == pytest.approx(
        2.0 * E.two_wire_capacitance(a, 2.0 * h), rel=1e-14
    )


def test_two_wire_z0_consistent_with_capacitance():
    """Z0 = 1/(v*C) must hold for the two-wire line in a homogeneous medium."""
    a, d = 0.2e-3, 2.0e-3
    for eps_r in (1.0, 2.2):
        c = E.two_wire_capacitance(a, d, eps_r)
        z0 = E.two_wire_impedance(a, d, eps_r)
        v = E.C0 / np.sqrt(eps_r)
        assert z0 == pytest.approx(1.0 / (v * c), rel=1e-12)


@pytest.mark.parametrize(
    "fn,args",
    [
        (E.coax_capacitance, (1e-3, 0.5e-3)),  # outer <= inner
        (E.coax_capacitance, (-1e-3, 2e-3)),  # negative radius
        (E.two_wire_capacitance, (1e-3, 1e-3)),  # wires overlap
        (E.wire_above_ground_capacitance, (1e-3, 0.5e-3)),  # wire below plane
        (E.parallel_plate_capacitance, (1e-3, -1e-3)),  # negative height
        (E.stripline_zero_thickness_impedance, (0.0, 1e-3)),  # zero width
    ],
)
def test_invalid_geometry_raises(fn, args):
    """Impossible geometry must fail loudly, not return a plausible-looking number."""
    with pytest.raises(ValueError):
        fn(*args)


# ================================================================================
# Exact skin effect -- solid wire
# ================================================================================


def test_solid_wire_dc_resistance():
    """As f -> 0, R must approach the DC resistance 1/(sigma*pi*a^2)."""
    z = E.solid_wire_internal_impedance(A_IN, SIGMA_CU, 1e-6)
    r_dc = 1.0 / (SIGMA_CU * np.pi * A_IN**2)
    assert z.real == pytest.approx(r_dc, rel=1e-9)


def test_solid_wire_dc_internal_inductance_is_mu_over_8pi():
    """As f -> 0, internal inductance must approach mu0/(8*pi) = 50 nH/m.

    This value is independent of wire radius -- a strong, geometry-free check that
    the Bessel expression has the right normalisation.
    """
    f = 1e-6
    z = E.solid_wire_internal_impedance(A_IN, SIGMA_CU, f)
    l_int = z.imag / (2.0 * np.pi * f)
    assert l_int == pytest.approx(E.MU0 / (8.0 * np.pi), rel=1e-4)

    # Confirm radius-independence explicitly.
    z2 = E.solid_wire_internal_impedance(4.0 * A_IN, SIGMA_CU, f)
    assert z2.imag / (2.0 * np.pi * f) == pytest.approx(E.MU0 / (8.0 * np.pi), rel=1e-4)


def test_solid_wire_high_frequency_surface_impedance():
    """As f -> inf, Z -> (1+j)/(2*pi*a*sigma*delta): current on the outer surface."""
    f = 1e11
    z = E.solid_wire_internal_impedance(A_IN, SIGMA_CU, f)
    delta = np.sqrt(2.0 / (2.0 * np.pi * f * E.MU0 * SIGMA_CU))
    r_hf = 1.0 / (2.0 * np.pi * A_IN * SIGMA_CU * delta)
    assert z.real == pytest.approx(r_hf, rel=1e-3)
    # In the strong skin-effect limit reactance equals resistance.
    assert z.imag / z.real == pytest.approx(1.0, rel=1e-3)


def test_solid_wire_resistance_is_monotonic_and_never_below_dc():
    """R(f) must rise monotonically from R_dc; internal inductance must fall."""
    f = np.logspace(0, 12, 200)
    z = E.solid_wire_internal_impedance(A_IN, SIGMA_CU, f)
    r_dc = 1.0 / (SIGMA_CU * np.pi * A_IN**2)

    assert np.all(z.real >= r_dc * (1.0 - 1e-9))
    assert np.all(np.diff(z.real) > 0.0)

    l_int = z.imag / (2.0 * np.pi * f)
    assert np.all(np.diff(l_int) < 0.0)
    assert l_int[0] == pytest.approx(E.MU0 / (8.0 * np.pi), rel=1e-3)


def test_solid_wire_transition_region_exceeds_both_asymptotes():
    """Near a/delta ~ 2 the exact R must exceed *both* asymptotes substantially.

    This is the regime that motivates the whole oracle. Neither asymptote is even
    an upper bound here:

    - R_dc underestimates because current has begun to crowd outward.
    - R_hf = 1/(2*pi*a*sigma*delta) underestimates because it models the current as
      spread through a shell of depth delta around circumference 2*pi*a; once delta
      is comparable to a, that shell is *larger* than the wire's actual
      cross-section, so the formula credits the wire with conductor it does not have.

    The exact solution therefore rises above both, peaking around 26% above each at
    a/delta = 2. A solver that merely blended the two asymptotes could not reproduce
    this, so the test pins the behaviour that distinguishes a real eddy-current
    solve from a surface-impedance patch.
    """
    # Choose f such that the radius is two skin depths.
    a_over_delta = 2.0
    f = 2.0 * a_over_delta**2 / (2.0 * np.pi * E.MU0 * SIGMA_CU * A_IN**2)
    z = E.solid_wire_internal_impedance(A_IN, SIGMA_CU, f)

    r_dc = 1.0 / (SIGMA_CU * np.pi * A_IN**2)
    delta = np.sqrt(2.0 / (2.0 * np.pi * f * E.MU0 * SIGMA_CU))
    r_hf = 1.0 / (2.0 * np.pi * A_IN * SIGMA_CU * delta)

    assert A_IN / delta == pytest.approx(a_over_delta, rel=1e-9)
    assert z.real > 1.2 * r_dc, "must have risen well above the DC resistance"
    assert z.real > 1.2 * r_hf, "must exceed the surface-impedance asymptote too"


def test_solid_wire_asymptotes_bracket_only_outside_the_transition():
    """Far from the transition each asymptote must become accurate in its own regime."""
    r_dc = 1.0 / (SIGMA_CU * np.pi * A_IN**2)

    # Deep DC: a/delta = 0.05, R within 0.1% of R_dc.
    f_lo = 2.0 * 0.05**2 / (2.0 * np.pi * E.MU0 * SIGMA_CU * A_IN**2)
    assert E.solid_wire_internal_impedance(A_IN, SIGMA_CU, f_lo).real == pytest.approx(
        r_dc, rel=1e-3
    )

    # Deep skin effect: a/delta = 500, R within 0.3% of the surface-impedance value.
    f_hi = 2.0 * 500.0**2 / (2.0 * np.pi * E.MU0 * SIGMA_CU * A_IN**2)
    delta_hi = np.sqrt(2.0 / (2.0 * np.pi * f_hi * E.MU0 * SIGMA_CU))
    r_hf = 1.0 / (2.0 * np.pi * A_IN * SIGMA_CU * delta_hi)
    assert E.solid_wire_internal_impedance(A_IN, SIGMA_CU, f_hi).real == pytest.approx(
        r_hf, rel=3e-3
    )


# ================================================================================
# Exact skin effect -- tubular shield
# ================================================================================


def test_shield_dc_resistance_uses_full_annulus():
    """As f -> 0, R must approach 1/(sigma*pi*(c^2 - b^2)): the whole wall conducts."""
    z = E.tubular_shield_internal_impedance(B_SH, C_SH, SIGMA_CU, 1e-6)
    r_dc = 1.0 / (SIGMA_CU * np.pi * (C_SH**2 - B_SH**2))
    assert z.real == pytest.approx(r_dc, rel=1e-9)


def test_shield_high_frequency_current_is_on_the_inner_surface():
    """As f -> inf, R -> 1/(2*pi*b*sigma*delta), using radius b, not c.

    The return current is driven from inside the tube, so it crowds onto the *inner*
    wall. Getting radius b rather than c here is the signature that the boundary
    conditions were applied in the right places.
    """
    f = 1e11
    z = E.tubular_shield_internal_impedance(B_SH, C_SH, SIGMA_CU, f)
    delta = np.sqrt(2.0 / (2.0 * np.pi * f * E.MU0 * SIGMA_CU))

    r_inner = 1.0 / (2.0 * np.pi * B_SH * SIGMA_CU * delta)
    r_outer = 1.0 / (2.0 * np.pi * C_SH * SIGMA_CU * delta)

    assert z.real == pytest.approx(r_inner, rel=1e-3)
    assert z.real != pytest.approx(r_outer, rel=0.1)
    assert z.imag / z.real == pytest.approx(1.0, rel=1e-3)


def test_shield_stays_finite_through_many_skin_depths():
    """The exponential scaling must not overflow for arbitrarily thick walls.

    A naive I/K product formulation overflows once the wall exceeds a few hundred
    skin depths. At 1e14 Hz the wall here is ~1e5 skin depths thick.
    """
    f = np.logspace(0, 14, 300)
    z = E.tubular_shield_internal_impedance(B_SH, C_SH, SIGMA_CU, f)
    assert np.all(np.isfinite(z))
    assert np.all(z.real > 0.0), "a passive conductor cannot have negative resistance"
    assert np.all(np.diff(z.real) > 0.0)


# ================================================================================
# Combined coax internal impedance
# ================================================================================


def test_coax_internal_impedance_is_sum_of_parts():
    f = np.logspace(3, 11, 50)
    total = E.coax_internal_impedance(A_IN, B_SH, C_SH, SIGMA_CU, f)
    parts = E.solid_wire_internal_impedance(A_IN, SIGMA_CU, f) + (
        E.tubular_shield_internal_impedance(B_SH, C_SH, SIGMA_CU, f)
    )
    np.testing.assert_allclose(total, parts, rtol=1e-15)


def test_coax_internal_inductance_is_negligible_at_high_frequency():
    """L_int must become a small fraction of L_ext once skin effect is established.

    This is why the lossless Z0 formula is usable at RF, and it sets the expectation
    that the Phase 3 solver's L(f) tends to L_ext, not to L_ext + L_int(DC).
    """
    f = 1e10
    z = E.coax_internal_impedance(A_IN, B_SH, C_SH, SIGMA_CU, f)
    l_int = z.imag / (2.0 * np.pi * f)
    l_ext = E.coax_inductance(A_IN, B_SH)
    assert l_int / l_ext < 0.01


def test_internal_impedance_rejects_dc_and_bad_conductivity():
    with pytest.raises(ValueError):
        E.solid_wire_internal_impedance(A_IN, SIGMA_CU, 0.0)
    with pytest.raises(ValueError):
        E.solid_wire_internal_impedance(A_IN, -1.0, 1e9)
    with pytest.raises(ValueError):
        E.tubular_shield_internal_impedance(C_SH, B_SH, SIGMA_CU, 1e9)  # b > c


# ================================================================================
# Zero-thickness stripline
# ================================================================================


def test_stripline_wide_limit_approaches_parallel_plate():
    """Z0 -> eta0*b/(4w) for wide strips, converging as O(b/w).

    Fringing adds capacitance, so the exact result must always sit *below* the
    parallel-plate value, and the gap must shrink as the strip widens.
    """
    b = 0.5e-3
    ratios = np.array([10.0, 100.0, 1000.0, 5000.0])
    errors = []
    for w_over_b in ratios:
        z0 = E.stripline_zero_thickness_impedance(w_over_b * b, b)
        z_plate = E.ETA0 * b / (4.0 * w_over_b * b)
        assert z0 < z_plate, "fringing must lower Z0 below the parallel-plate value"
        errors.append(abs(z0 / z_plate - 1.0))

    errors = np.array(errors)
    assert errors[-1] < 1e-4
    assert np.all(np.diff(errors) < 0.0), "must converge monotonically"


def test_stripline_narrow_limit_approaches_log_asymptote():
    """Z0 -> (eta0/2pi)*ln(8b/(pi*w)) for narrow strips."""
    b = 0.5e-3
    for w_over_b in (1e-2, 1e-3, 1e-4):
        z0 = E.stripline_zero_thickness_impedance(w_over_b * b, b)
        asymptote = E.ETA0 / (2.0 * np.pi) * np.log(8.0 / (np.pi * w_over_b))
        assert z0 == pytest.approx(asymptote, rel=2e-3)


def test_stripline_is_continuous_across_both_internal_branch_switches():
    """The regime split and the overflow asymptote must not introduce a jump.

    Guards the numerical workaround described in the function's docstring: a
    discontinuity here would silently corrupt any sweep that crossed it.
    """
    b = 1.0e-3
    for x_switch in (E._STRIPLINE_CROSSOVER_X, E._STRIPLINE_ASYMPTOTIC_X):
        w_switch = 2.0 * b * x_switch / np.pi
        eps = w_switch * 1e-9
        below = E.stripline_zero_thickness_impedance(w_switch - eps, b)
        above = E.stripline_zero_thickness_impedance(w_switch + eps, b)
        assert below == pytest.approx(above, rel=1e-6)


def test_stripline_does_not_collapse_to_zero_for_wide_strips():
    """Regression: naive ellipk evaluation returned exactly 0.0 beyond w/b ~ 40.

    tanh(x)**2 rounds to exactly 1.0, ellipk(1) is infinity, and Z0 = K(k)/inf = 0.
    """
    b = 0.5e-3
    for w_over_b in (50.0, 200.0, 1e4, 1e6):
        z0 = E.stripline_zero_thickness_impedance(w_over_b * b, b)
        assert np.isfinite(z0) and z0 > 0.0


def test_stripline_capacitance_consistent_with_impedance():
    """C = sqrt(eps_r)/(c0*Z0), exactly, because the mode is TEM in homogeneous fill."""
    b, w = 0.5e-3, 0.25e-3
    for eps_r in (1.0, 2.2, 4.3):
        z0 = E.stripline_zero_thickness_impedance(w, b, eps_r)
        c = E.stripline_zero_thickness_capacitance(w, b, eps_r)
        v = E.C0 / np.sqrt(eps_r)
        assert z0 * v * c == pytest.approx(1.0, rel=1e-12)


def test_stripline_scales_as_inverse_sqrt_eps_r():
    """Homogeneous fill: Z0 must scale exactly as 1/sqrt(eps_r)."""
    b, w = 0.5e-3, 0.3e-3
    z_air = E.stripline_zero_thickness_impedance(w, b, 1.0)
    for eps_r in (2.2, 4.3, 10.2):
        z = E.stripline_zero_thickness_impedance(w, b, eps_r)
        assert z == pytest.approx(z_air / np.sqrt(eps_r), rel=1e-14)


def test_stripline_impedance_decreases_with_width():
    """Wider strip, more capacitance, lower impedance -- monotonic throughout."""
    b = 0.5e-3
    w = np.logspace(-3, 3, 200) * b
    z0 = np.array([E.stripline_zero_thickness_impedance(wi, b) for wi in w])
    assert np.all(np.diff(z0) < 0.0)


# ================================================================================
# Oracle independence
# ================================================================================


def test_oracle_does_not_import_the_solver():
    """The oracle must stay independent, or agreement with it proves nothing.

    If exact.py ever imports fieldsolver, a shared bug would appear on both sides
    of every comparison and the entire validation strategy silently fails.

    Checked by walking the AST rather than by matching text, so that prose in
    comments and docstrings discussing the rule does not trip the rule.
    """
    import ast
    import pathlib

    tree = ast.parse(pathlib.Path(E.__file__).read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)

    offenders = [name for name in imported if name.split(".")[0] == "fieldsolver"]
    assert not offenders, f"oracle must stay solver-independent, but imports {offenders}"
