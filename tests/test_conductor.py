"""Tests for conductor surface impedance, plating stacks, and roughness models.

The headline result verified here is Bracken's identity,

    Re[(1 + j) * K_HB] == K_H

which says the causal complex roughness correction produces *exactly* the same loss
as the traditional real one. That removes the usual excuse for shipping a non-causal
roughness model, so it is worth pinning down to machine precision.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from fieldsolver.materials.causality import minimum_phase_residual
from fieldsolver.materials.conductor import (
    ANNEALED_COPPER,
    GOLD,
    NICKEL_PHOSPHORUS_HIGH_P,
    NICKEL_PHOSPHORUS_LOW_P,
    Conductor,
    ConductorStack,
    enig_finish,
)
from fieldsolver.materials.roughness import (
    CANNONBALL_ROUGHNESS_FACTOR,
    CANNONBALL_TWO_LEVEL_ROUGHNESS_FACTOR,
    HammerstadJensen,
    Huray,
    SmoothConductor,
)

CU = ANNEALED_COPPER
FOIL_THICKNESS = 34.8e-6  # 1 oz


# ================================================================================
# Surface impedance limits
# ================================================================================


def test_semi_infinite_surface_impedance_has_equal_real_and_imaginary_parts():
    """Zs = sqrt(j*omega*mu/sigma) = (1+j)/(sigma*delta): R and X must be equal.

    This 45-degree phase is the defining signature of a good conductor, and it is
    what makes Bracken's identity work.
    """
    z = CU.surface_impedance(1e9)
    assert z.real == pytest.approx(z.imag, rel=1e-12)
    assert z.real == pytest.approx(1.0 / (CU.sigma_20c * CU.skin_depth(1e9)), rel=1e-12)


def test_thin_conductor_approaches_dc_sheet_resistance():
    """As t -> 0 the surface impedance must become 1/(sigma*t), with no skin effect.

    A semi-infinite formula would badly overestimate resistance here. This is the
    limit that makes the coth form the general answer rather than a refinement.
    """
    for thickness in (1e-9, 1e-8):
        z = CU.surface_impedance(1e9, thickness)
        assert z.real == pytest.approx(CU.dc_sheet_resistance(thickness), rel=1e-6)
        assert abs(z.imag) < z.real * 1e-3, "no appreciable skin effect this thin"


def test_thick_conductor_approaches_the_semi_infinite_limit():
    """Many skin depths thick, the far side stops participating."""
    thick = CU.surface_impedance(1e9, 100e-6)
    semi_infinite = CU.surface_impedance(1e9)
    assert thick == pytest.approx(semi_infinite, rel=1e-9)


def test_surface_impedance_does_not_overflow_for_realistic_foil():
    """Regression: naive coth overflows once the metal is a few hundred skin depths.

    A 1 oz foil at 40 GHz is over a hundred skin depths thick, so this is an
    everyday case, not a corner one. numpy.tanh raises an overflow warning there,
    which the project's warning filter escalates to an error.
    """
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = np.logspace(3, 13, 200)
        z = CU.surface_impedance(f, FOIL_THICKNESS)
    assert np.all(np.isfinite(z))
    assert np.all(z.real > 0.0)


def test_resistance_rises_monotonically_with_frequency():
    f = np.logspace(3, 12, 300)
    r = CU.surface_impedance(f, FOIL_THICKNESS).real
    assert np.all(np.diff(r) > 0.0)


# ================================================================================
# Temperature
# ================================================================================


def test_copper_conductivity_falls_with_temperature():
    """~0.39%/K, so a hot board has materially more conductor loss."""
    assert CU.conductivity(20.0) == pytest.approx(CU.sigma_20c, rel=1e-12)
    assert CU.conductivity(70.0) / CU.conductivity(20.0) == pytest.approx(
        1.0 / (1.0 + 0.00393 * 50.0), rel=1e-9
    )
    assert CU.conductivity(120.0) < CU.conductivity(70.0) < CU.conductivity(20.0)


def test_hot_conductor_has_higher_surface_resistance():
    cold = CU.surface_impedance(1e10, temperature_c=20.0).real
    hot = CU.surface_impedance(1e10, temperature_c=100.0).real
    assert hot > cold * 1.1


def test_absurd_temperature_is_rejected_rather_than_returning_negative_sigma():
    with pytest.raises(ValueError, match="drives conductivity negative"):
        CU.conductivity(-300.0)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(name="x", sigma_20c=0.0), "conductivity must be positive"),
        (dict(name="x", sigma_20c=1e7, mu_r=0.0), "permeability must be positive"),
    ],
)
def test_invalid_conductor_parameters_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Conductor(**kwargs)


# ================================================================================
# Plating stacks
# ================================================================================


def test_zero_thickness_layer_passes_impedance_through_unchanged():
    stack = ConductorStack(layers=((GOLD, 0.0),), substrate=CU)
    assert stack.surface_impedance(1e9) == pytest.approx(CU.surface_impedance(1e9), rel=1e-12)


def test_layer_matched_to_its_substrate_is_invisible():
    """Copper on copper must return the plain copper result, whatever the thickness."""
    stack = ConductorStack(layers=((CU, 1e-6),), substrate=CU)
    assert stack.surface_impedance(1e9) == pytest.approx(CU.surface_impedance(1e9), rel=1e-12)


def test_insulator_backed_stack_reproduces_the_coth_form():
    """A single layer with no substrate must equal the finite-thickness formula."""
    stack = ConductorStack(layers=((CU, FOIL_THICKNESS),), substrate=None)
    assert stack.surface_impedance(1e9) == pytest.approx(
        CU.surface_impedance(1e9, FOIL_THICKNESS), rel=1e-12
    )


def test_thick_layer_hides_whatever_is_beneath_it():
    """Many skin depths in, the substrate cannot matter."""
    on_copper = ConductorStack(layers=((GOLD, 50e-6),), substrate=CU)
    on_nickel = ConductorStack(layers=((GOLD, 50e-6),), substrate=NICKEL_PHOSPHORUS_HIGH_P)
    assert on_copper.surface_impedance(1e10) == pytest.approx(
        on_nickel.surface_impedance(1e10), rel=1e-9
    )
    assert on_copper.surface_impedance(1e10) == pytest.approx(
        GOLD.surface_impedance(1e10), rel=1e-9
    )


def test_enig_raises_loss_substantially_above_bare_copper():
    """The practical point of modelling plating at all.

    Electroless nickel is ~40x more resistive than copper, so once skin depth
    approaches the plating thickness the current runs mostly through the bad metal.
    """
    enig = enig_finish()
    for f_hz, minimum_ratio in ((1e9, 1.5), (1e10, 3.0)):
        ratio = enig.surface_impedance(f_hz).real / CU.surface_impedance(f_hz).real
        assert ratio > minimum_ratio


def test_enig_penalty_grows_as_skin_depth_shrinks_into_the_nickel():
    """At low frequency the field reaches the copper; at high frequency it cannot."""
    enig = enig_finish()
    low = enig.surface_impedance(1e8).real / CU.surface_impedance(1e8).real
    high = enig.surface_impedance(1e10).real / CU.surface_impedance(1e10).real
    assert high > low


def test_ferromagnetic_low_phosphorus_nickel_is_worse_than_high_phosphorus():
    """Why RF fabrication specifies high-P electroless nickel.

    Low-P deposits conduct better but are ferromagnetic, and since skin depth goes
    as 1/sqrt(mu_r) the current is squeezed into a thinner sheet of poor conductor.
    The magnetic penalty outweighs the conductivity benefit.
    """
    high_p = enig_finish(nickel=NICKEL_PHOSPHORUS_HIGH_P).surface_impedance(1e10).real
    low_p = enig_finish(nickel=NICKEL_PHOSPHORUS_LOW_P).surface_impedance(1e10).real

    assert NICKEL_PHOSPHORUS_LOW_P.sigma_20c > NICKEL_PHOSPHORUS_HIGH_P.sigma_20c
    assert low_p > high_p


def test_empty_stack_is_rejected():
    with pytest.raises(ValueError, match="at least one layer"):
        ConductorStack(layers=(), substrate=CU)


def test_stack_handles_frequency_arrays():
    z = enig_finish().surface_impedance(np.array([1e8, 1e9, 1e10]))
    assert z.shape == (3,)
    assert np.all(np.diff(z.real) > 0.0)


# ================================================================================
# Bracken's identity -- the central roughness result
# ================================================================================


@pytest.mark.parametrize(
    "model",
    [
        Huray.cannonball(0.5e-6),
        Huray(levels=((5.0, 0.3e-6),)),
        Huray(levels=((4.0, 0.2e-6), (3.0, 1.0e-6))),
        Huray.from_surface_ratio(4.0, 0.5e-6),
    ],
    ids=["cannonball", "single-level", "two-level", "surface-ratio"],
)
def test_causal_and_real_huray_give_identical_loss(model):
    """Re[(1+j)*K_HB] == K_H, exactly.

    This is the result that makes causality free: the complex correction adds the
    internal inductance that physics requires while changing the predicted loss by
    nothing at all. Verified to machine precision across five decades.
    """
    f = np.logspace(7, 12, 60)
    causal = model.as_causal().loss_ratio(f, CU)
    real = model.as_real().loss_ratio(f, CU)
    np.testing.assert_allclose(causal, real, rtol=1e-12, atol=1e-14)


def test_causal_huray_adds_reactance_that_the_real_form_omits():
    """The identity is about the real part only -- the imaginary parts must differ.

    If they matched too, the causal form would be doing nothing.
    """
    model = Huray.cannonball(0.5e-6)
    z_smooth = CU.surface_impedance(1e10)

    causal = model.as_causal().apply(z_smooth, 1e10, CU)
    real = model.as_real().apply(z_smooth, 1e10, CU)

    assert causal.real == pytest.approx(real.real, rel=1e-12)
    assert causal.imag > real.imag * 1.05, "causal form must raise internal inductance"


# ================================================================================
# Roughness causality
# ================================================================================


def test_causal_huray_passes_the_minimum_phase_check():
    model = Huray.cannonball(0.5e-6)
    report = minimum_phase_residual(
        lambda f: np.atleast_1d(model.correction_factor(f, CU)), 1e8, 1e10
    )
    assert report.is_causal, str(report)
    assert model.is_causal


@pytest.mark.parametrize(
    "model",
    [Huray.cannonball(0.5e-6).as_real(), HammerstadJensen(0.5e-6)],
    ids=["huray-real", "hammerstad"],
)
def test_real_only_roughness_models_fail_the_minimum_phase_check(model):
    """Loss with no phase is not physically realisable, and must be detected."""
    report = minimum_phase_residual(
        lambda f: np.atleast_1d(model.correction_factor(f, CU)).astype(complex),
        1e8,
        1e10,
    )
    assert not report.is_causal
    assert report.max_residual > 0.5
    assert model.is_causal is False


# ================================================================================
# Roughness limits and behaviour
# ================================================================================


def test_huray_tends_to_unity_at_low_frequency():
    """Features far smaller than the skin depth are invisible to the current."""
    assert Huray.cannonball(0.5e-6).loss_ratio(1e3, CU) == pytest.approx(1.0, abs=1e-4)


def test_huray_saturates_at_its_roughness_factor():
    """The high-frequency bound is a model parameter, not a hard-wired constant."""
    model = Huray.cannonball(0.5e-6)
    assert model.max_loss_ratio == pytest.approx(CANNONBALL_ROUGHNESS_FACTOR, rel=1e-12)
    assert model.loss_ratio(1e15, CU) == pytest.approx(model.max_loss_ratio, rel=0.01)


def test_huray_loss_ratio_is_monotonic_and_bounded():
    model = Huray.cannonball(0.5e-6)
    ratio = model.loss_ratio(np.logspace(6, 14, 300), CU)
    assert np.all(np.diff(ratio) > 0.0)
    assert np.all(ratio >= 1.0)
    assert np.all(ratio <= model.max_loss_ratio * (1.0 + 1e-9))


def test_multiple_levels_accumulate_their_roughness_factors():
    single = Huray(levels=((4.0, 0.5e-6),))
    double = Huray(levels=((4.0, 0.5e-6), (3.0, 0.5e-6)))
    assert single.max_loss_ratio == pytest.approx(4.0)
    assert double.max_loss_ratio == pytest.approx(6.0)  # 1 + 3 + 2


def test_larger_spheres_turn_on_at_lower_frequency():
    """Sphere radius sets the onset frequency; roughness factor sets the ceiling."""
    small = Huray(levels=((8.0, 0.1e-6),))
    large = Huray(levels=((8.0, 1.0e-6),))
    assert large.loss_ratio(1e9, CU) > small.loss_ratio(1e9, CU)
    assert small.max_loss_ratio == pytest.approx(large.max_loss_ratio)


def test_hammerstad_saturates_at_two_and_huray_does_not():
    """Hammerstad's ceiling is the reason it cannot represent real foil above ~5 GHz.

    Measured foils exceed 2x comfortably, so the model is bounded away from the
    truth rather than merely imprecise.
    """
    hammerstad = HammerstadJensen(0.5e-6)
    huray = Huray.cannonball(0.5e-6)

    assert hammerstad.loss_ratio(1e13, CU) == pytest.approx(2.0, abs=0.01)
    assert hammerstad.loss_ratio(1e15, CU) < 2.0
    assert huray.loss_ratio(1e13, CU) > 4.0


def test_smooth_conductor_model_is_the_identity():
    smooth = SmoothConductor()
    assert smooth.loss_ratio(1e10, CU) == pytest.approx(1.0, rel=1e-15)
    assert smooth.is_causal


# ================================================================================
# Parameterisation conversions
# ================================================================================


def test_surface_ratio_converts_by_the_published_relation():
    """RF = 1 + (3/2)*sr, per Shlepnev eq. (6)."""
    model = Huray.from_surface_ratio(4.0, 0.5e-6)
    (roughness_factor, radius), = model.levels
    assert roughness_factor == pytest.approx(1.0 + 1.5 * 4.0, rel=1e-12)
    assert radius == 0.5e-6


def test_cannonball_roughness_factors_match_their_closed_forms():
    """1 + 7*pi/3 and 1 + 7*pi/6, per Shlepnev eqs. (13) and (16)."""
    assert CANNONBALL_ROUGHNESS_FACTOR == pytest.approx(1.0 + 7.0 * math.pi / 3.0, rel=1e-15)
    assert CANNONBALL_ROUGHNESS_FACTOR == pytest.approx(8.33, abs=0.01)
    assert CANNONBALL_TWO_LEVEL_ROUGHNESS_FACTOR == pytest.approx(
        1.0 + 7.0 * math.pi / 6.0, rel=1e-15
    )
    assert CANNONBALL_TWO_LEVEL_ROUGHNESS_FACTOR == pytest.approx(4.666, abs=0.01)


def test_two_level_cannonball_uses_one_level_per_foil_side():
    model = Huray.cannonball_two_level(drum_radius=0.2e-6, matte_radius=1.0e-6)
    assert len(model.levels) == 2
    assert model.levels[0][1] == 0.2e-6
    assert model.levels[1][1] == 1.0e-6
    assert model.max_loss_ratio == pytest.approx(
        1.0 + 2.0 * (CANNONBALL_TWO_LEVEL_ROUGHNESS_FACTOR - 1.0), rel=1e-12
    )


@pytest.mark.parametrize(
    "factory,match",
    [
        (lambda: Huray(levels=()), "at least one roughness level"),
        (lambda: Huray(levels=((0.5, 1e-6),)), "at least 1"),
        (lambda: Huray(levels=((4.0, 0.0),)), "radius must be positive"),
        (lambda: Huray.from_surface_ratio(-1.0, 1e-6), "non-negative"),
        (lambda: HammerstadJensen(-1e-6), "non-negative"),
    ],
)
def test_invalid_roughness_parameters_rejected(factory, match):
    with pytest.raises(ValueError, match=match):
        factory()


# ================================================================================
# Roughness combined with plating
# ================================================================================


def test_roughness_and_plating_penalties_compound():
    """A rough ENIG surface must be worse than either effect alone."""
    f = 1e10
    model = Huray.cannonball(0.5e-6)

    smooth_copper = CU.surface_impedance(f).real
    rough_copper = model.loss_ratio(f, CU) * smooth_copper
    smooth_enig = enig_finish().surface_impedance(f).real
    rough_enig = np.real(model.apply(enig_finish().surface_impedance(f), f, CU))

    assert rough_enig > rough_copper > smooth_copper
    assert rough_enig > smooth_enig > smooth_copper
