"""Tests for complex permittivity models and causality verification.

Two things are established here:

1. Each model reproduces the physics it claims -- correct asymptotes, correct
   datasheet round-trip, correct dispersion direction.
2. Every model advertised as causal passes a Kramers-Kronig check, and the one
   advertised as non-causal fails it. That pairing is the point: a causality test
   that nothing fails is not testing anything.
"""

from __future__ import annotations

import numpy as np
import pytest

from fieldsolver.materials.causality import (
    kramers_kronig_residual,
    minimum_phase_residual,
)
from fieldsolver.materials.dielectric import (
    ColeCole,
    ConstantDielectric,
    Debye,
    DjordjevicSarkar,
    MultipoleDebye,
)
from fieldsolver.units import EPS0

# Representative laminates.
FR4 = dict(dk=4.30, df=0.0200, f_hz=1e9)  # ordinary FR-4
ROGERS = dict(dk=3.48, df=0.0037, f_hz=1e10)  # RO4350B-class, low loss


def causal_models():
    """Every model that claims to be causal, for the shared causality test."""
    return {
        "Debye": Debye(3.0, 1.5, 1e-10),
        "MultipoleDebye": MultipoleDebye(3.0, ((0.5, 1e-9), (0.7, 1e-11))),
        "DjordjevicSarkar-FR4": DjordjevicSarkar.from_dk_df(**FR4),
        "DjordjevicSarkar-Rogers": DjordjevicSarkar.from_dk_df(**ROGERS),
        "ColeCole": ColeCole(2.5, 1.0, 1e-10, 0.3),
    }


# ================================================================================
# Sign convention -- gets its own test because everything downstream depends on it
# ================================================================================


@pytest.mark.parametrize("name,model", causal_models().items())
def test_lossy_materials_have_negative_imaginary_permittivity(name, model):
    """The convention is eps' - j*eps'' with eps'' >= 0 for a passive material.

    A sign slip here would produce a transmission line with negative loss, which
    reads as gain and would be caught much later and much more confusingly.
    """
    eps = model.permittivity(np.logspace(6, 11, 40))
    assert np.all(np.imag(eps) <= 0.0), f"{name} has positive Im(eps) somewhere"
    assert np.all(np.real(eps) >= 1.0), f"{name} has Re(eps) below 1 somewhere"


@pytest.mark.parametrize("name,model", causal_models().items())
def test_loss_tangent_and_conductivity_are_positive(name, model):
    f = np.logspace(6, 11, 40)
    assert np.all(model.loss_tangent(f) >= 0.0)
    assert np.all(model.conductivity(f) >= 0.0)


def test_conductivity_matches_omega_eps0_epsimag():
    """G comes from sigma = omega*eps0*eps''; check it against the definition."""
    model = DjordjevicSarkar.from_dk_df(**FR4)
    f = 2.5e9
    eps = model.permittivity(f)
    expected = 2.0 * np.pi * f * EPS0 * (-eps.imag)
    assert model.conductivity(f) == pytest.approx(expected, rel=1e-12)


# ================================================================================
# Debye
# ================================================================================


def test_debye_hits_its_static_and_infinite_limits():
    eps_inf, delta_eps, tau = 3.0, 1.5, 1e-10
    model = Debye(eps_inf, delta_eps, tau)

    assert model.dk(1e-6) == pytest.approx(eps_inf + delta_eps, rel=1e-9)
    assert model.dk(1e16) == pytest.approx(eps_inf, rel=1e-6)


def test_debye_loss_peaks_at_the_relaxation_frequency():
    """eps'' is maximised at omega*tau = 1 -- the defining feature of a Debye pole."""
    tau = 1e-10
    model = Debye(3.0, 1.5, tau)
    f = np.logspace(6, 14, 4001)
    eps_imag = -np.imag(model.permittivity(f))

    f_peak = f[np.argmax(eps_imag)]
    assert f_peak == pytest.approx(1.0 / (2.0 * np.pi * tau), rel=0.01)
    # At the peak eps'' = delta_eps/2 exactly.
    assert eps_imag.max() == pytest.approx(1.5 / 2.0, rel=1e-3)


def test_debye_dk_falls_monotonically_with_frequency():
    """Normal dispersion: permittivity decreases as frequency rises."""
    model = Debye(3.0, 1.5, 1e-10)
    dk = model.dk(np.logspace(6, 14, 200))
    assert np.all(np.diff(dk) < 0.0)


# ================================================================================
# Djordjevic-Sarkar
# ================================================================================


def test_djordjevic_sarkar_reproduces_the_datasheet_point_exactly():
    """The inversion is exact, not fitted, so it must round-trip to machine precision."""
    for spec in (FR4, ROGERS):
        model = DjordjevicSarkar.from_dk_df(**spec)
        assert model.dk(spec["f_hz"]) == pytest.approx(spec["dk"], rel=1e-12)
        assert model.df(spec["f_hz"]) == pytest.approx(spec["df"], rel=1e-12)


def test_djordjevic_sarkar_has_nearly_flat_loss_tangent():
    """The defining property: Df stays nearly constant over many decades.

    A single Debye pole cannot do this, which is precisely why laminates need this
    model. Checked over 1 MHz to 100 GHz, comfortably inside the pole band.
    """
    model = DjordjevicSarkar.from_dk_df(**FR4)
    df = model.df(np.logspace(6, 11, 60))
    assert df.max() / df.min() < 1.2, "loss tangent should vary by well under 20%"
    assert np.all(df > 0.0)


def test_djordjevic_sarkar_dk_falls_logarithmically():
    """Dk must fall slowly and steadily -- the dispersion that pairs with flat Df."""
    model = DjordjevicSarkar.from_dk_df(**FR4)
    dk = model.dk(np.logspace(6, 11, 60))
    assert np.all(np.diff(dk) < 0.0)

    # Roughly linear in log(f): each decade should drop by a similar amount.
    per_decade = -np.diff(model.dk(np.logspace(7, 10, 4)))
    assert per_decade.max() / per_decade.min() < 1.1


def test_djordjevic_sarkar_rejects_a_specification_outside_its_pole_band():
    """Specifying Dk/Df outside (f1, f2) cannot be reproduced, so it must fail loudly."""
    with pytest.raises(ValueError, match="must lie inside the pole band"):
        DjordjevicSarkar.from_dk_df(dk=4.3, df=0.02, f_hz=1e13, f1=1e3, f2=1e12)
    with pytest.raises(ValueError, match="must lie inside the pole band"):
        DjordjevicSarkar.from_dk_df(dk=4.3, df=0.02, f_hz=1e2, f1=1e3, f2=1e12)


def test_djordjevic_sarkar_rejects_loss_too_large_for_the_band():
    """An absurd Df drives eps_inf below 1, which is unphysical and must be caught."""
    with pytest.raises(ValueError, match="unphysical"):
        DjordjevicSarkar.from_dk_df(dk=2.0, df=5.0, f_hz=1e9)


def test_low_loss_laminate_has_much_less_dispersion_than_fr4():
    """Physical consistency: less loss must mean less Dk dispersion.

    Kramers-Kronig ties the two together, so a low-Df laminate cannot have strong
    Dk variation. This checks the models respect that coupling rather than treating
    Dk and Df as independent knobs.
    """
    f = np.logspace(8, 11, 40)
    fr4 = DjordjevicSarkar.from_dk_df(**FR4)
    rogers = DjordjevicSarkar.from_dk_df(**ROGERS)

    fr4_swing = np.ptp(fr4.dk(f)) / fr4.dk(f).mean()
    rogers_swing = np.ptp(rogers.dk(f)) / rogers.dk(f).mean()
    assert rogers_swing < fr4_swing / 3.0


# ================================================================================
# Multipole Debye fitting
# ================================================================================


def test_multipole_fit_reproduces_djordjevic_sarkar_data():
    """Fit against synthetic 'measurements' drawn from a known causal model."""
    truth = DjordjevicSarkar.from_dk_df(**FR4)
    f = np.logspace(7, 10, 15)

    fitted = MultipoleDebye.fit_to_measurements(f, truth.dk(f), truth.df(f), n_poles=14)

    np.testing.assert_allclose(fitted.dk(f), truth.dk(f), rtol=5e-3)
    np.testing.assert_allclose(fitted.df(f), truth.df(f), rtol=5e-2)


def test_multipole_fit_produces_only_non_negative_strengths():
    """NNLS makes passivity structural; a negative strength would generate energy."""
    truth = DjordjevicSarkar.from_dk_df(**FR4)
    f = np.logspace(7, 10, 15)
    fitted = MultipoleDebye.fit_to_measurements(f, truth.dk(f), truth.df(f))

    assert all(delta_eps >= 0.0 for delta_eps, _tau in fitted.poles)
    assert all(tau > 0.0 for _delta_eps, tau in fitted.poles)
    assert fitted.eps_inf >= 1.0


def test_multipole_fit_is_causal():
    """The whole reason for fitting fixed poles with NNLS rather than freely."""
    truth = DjordjevicSarkar.from_dk_df(**FR4)
    f = np.logspace(7, 10, 15)
    fitted = MultipoleDebye.fit_to_measurements(f, truth.dk(f), truth.df(f))

    assert kramers_kronig_residual(fitted.permittivity, 1e8, 1e10).is_causal


def test_multipole_fit_rejects_mismatched_input_lengths():
    with pytest.raises(ValueError, match="matching shapes"):
        MultipoleDebye.fit_to_measurements([1e9, 2e9], [4.3, 4.2], [0.02])


def test_multipole_fit_rejects_non_positive_frequencies():
    with pytest.raises(ValueError, match="must be positive"):
        MultipoleDebye.fit_to_measurements([0.0, 1e9], [4.3, 4.2], [0.02, 0.02])


# ================================================================================
# Cole-Cole
# ================================================================================


def test_cole_cole_reduces_to_debye_at_alpha_zero():
    """alpha = 0 must reproduce a plain Debye pole exactly."""
    f = np.logspace(6, 13, 50)
    cole = ColeCole(3.0, 1.5, 1e-10, alpha=0.0)
    debye = Debye(3.0, 1.5, 1e-10)
    np.testing.assert_allclose(cole.permittivity(f), debye.permittivity(f), rtol=1e-12)


def test_cole_cole_alpha_broadens_and_lowers_the_loss_peak():
    """Larger alpha spreads the relaxation over more decades, so the peak drops."""
    f = np.logspace(6, 14, 2000)
    peaks = [
        (-np.imag(ColeCole(3.0, 1.5, 1e-10, alpha=a).permittivity(f))).max()
        for a in (0.0, 0.2, 0.4)
    ]
    assert peaks[0] > peaks[1] > peaks[2]


# ================================================================================
# Causality -- the paired test
# ================================================================================


@pytest.mark.parametrize("name,model", causal_models().items())
def test_causal_models_satisfy_kramers_kronig(name, model):
    report = kramers_kronig_residual(model.permittivity, 1e8, 1e10)
    assert report.is_causal, f"{name} failed: {report}"
    assert model.is_causal


def test_constant_dk_df_is_flagged_and_fails_kramers_kronig():
    """The counterexample that gives the causality suite its meaning.

    A constant Dk with constant Df is the near-universal default in impedance
    calculators, and it is not physically realisable. The residual should be about
    1.0 -- total failure -- rather than marginally over tolerance.
    """
    model = ConstantDielectric(4.3, 0.02)
    assert model.is_causal is False

    report = kramers_kronig_residual(model.permittivity, 1e8, 1e10)
    assert not report.is_causal
    assert report.max_residual > 0.5
    assert "NOT CAUSAL" in str(report)


def test_lossless_constant_permittivity_is_causal():
    """Constant Dk with *zero* loss is fine: no dispersion is required to accompany it."""
    report = kramers_kronig_residual(ConstantDielectric(4.3, 0.0).permittivity, 1e8, 1e10)
    assert report.is_causal


def test_causality_separation_is_wide_enough_to_be_a_useful_detector():
    """The causal noise floor and a real violation must differ by orders of magnitude.

    If they were close, the tolerance would be a coin flip and the check worthless.
    """
    worst_causal = max(
        kramers_kronig_residual(m.permittivity, 1e8, 1e10).max_residual
        for m in causal_models().values()
    )
    violation = kramers_kronig_residual(
        ConstantDielectric(4.3, 0.02).permittivity, 1e8, 1e10
    ).max_residual

    assert violation / worst_causal > 20.0


def test_wider_truncation_improves_a_single_pole_model():
    """Documents that the residual is truncation-limited, not a fixed noise floor."""
    model = Debye(3.0, 1.5, 1e-10)
    default = kramers_kronig_residual(model.permittivity, 1e8, 1e10)
    wider = kramers_kronig_residual(model.permittivity, 1e8, 1e10, f_max=1e13)
    assert wider.max_residual < default.max_residual / 10.0


# ================================================================================
# Minimum-phase check (used on roughness in a later phase)
# ================================================================================


def test_real_only_multiplier_with_frequency_dependence_is_not_minimum_phase():
    """The classic roughness mistake: scale the loss, forget the phase.

    A frequency-dependent *real* multiplier adds dissipation without the reactance
    that must accompany it. This is the check that will keep the roughness models
    honest.
    """

    def real_only_correction(f_hz):
        # Hammerstad-shaped rise from 1 to 2, purely real.
        return (1.0 + (2.0 / np.pi) * np.arctan(1.4 * (f_hz / 1e10))) + 0.0j

    report = minimum_phase_residual(real_only_correction, 1e8, 1e10)
    assert not report.is_causal
    assert report.max_residual > 0.5


def test_constant_real_multiplier_is_minimum_phase():
    """A frequency-independent gain has no phase to get wrong, so it must pass."""
    report = minimum_phase_residual(lambda f: np.full(np.shape(f), 2.0 + 0j), 1e8, 1e10)
    assert report.is_causal


def test_minimum_phase_rejects_a_response_with_zeros():
    with pytest.raises(ValueError, match="vanishes somewhere"):
        minimum_phase_residual(lambda f: np.zeros(np.shape(f), dtype=complex), 1e8, 1e10)


# ================================================================================
# Input validation
# ================================================================================


@pytest.mark.parametrize(
    "factory,match",
    [
        (lambda: Debye(0.5, 1.0, 1e-10), "eps_inf must be at least 1"),
        (lambda: Debye(3.0, -1.0, 1e-10), "non-negative"),
        (lambda: Debye(3.0, 1.0, 0.0), "relaxation time must be positive"),
        (lambda: ConstantDielectric(0.5), "Dk must be at least 1"),
        (lambda: ConstantDielectric(4.3, -0.01), "non-negative"),
        (lambda: ColeCole(3.0, 1.0, 1e-10, alpha=1.0), r"alpha must lie in \[0, 1\)"),
        (lambda: MultipoleDebye(3.0, ()), "at least one Debye pole"),
        (lambda: MultipoleDebye(3.0, ((-1.0, 1e-9),)), "non-negative"),
        (lambda: DjordjevicSarkar(3.0, 1.0, f1=1e12, f2=1e3), "f2 must exceed f1"),
    ],
)
def test_unphysical_parameters_are_rejected(factory, match):
    with pytest.raises(ValueError, match=match):
        factory()


def test_causality_check_rejects_a_band_too_wide_for_the_grid():
    """Cost scales with f_hi/f_lo, so an unreasonable span must explain itself."""
    with pytest.raises(ValueError, match="above the .* cap"):
        kramers_kronig_residual(Debye(3.0, 1.5, 1e-10).permittivity, 1.0, 1e11)


def test_causality_check_rejects_inverted_band():
    with pytest.raises(ValueError, match="must exceed"):
        kramers_kronig_residual(Debye(3.0, 1.5, 1e-10).permittivity, 1e10, 1e8)


# ================================================================================
# Scalar / array handling
# ================================================================================


@pytest.mark.parametrize("name,model", causal_models().items())
def test_scalar_in_scalar_out(name, model):
    assert isinstance(model.permittivity(1e9), complex)
    assert isinstance(model.permittivity(np.array([1e9, 2e9])), np.ndarray)


def test_repr_shows_constructor_parameters_and_summary_shows_dk_df():
    """Two different audiences: repr for debugging, summary for humans."""
    model = DjordjevicSarkar.from_dk_df(**FR4)

    text = repr(model)
    assert "eps_inf" in text and "delta_eps" in text
    assert "np.float64" not in text, "parameters should be plain floats"

    summary = model.summary(FR4["f_hz"])
    assert "Dk=4.3000" in summary
    assert "Df=0.02000" in summary
