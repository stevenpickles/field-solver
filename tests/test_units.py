"""Tests for unit conversions and physical constants.

Unit bugs are the most dangerous class of error in a solver, because a result that
is wrong by 25.4 or by 2.54 still looks like a plausible impedance. Every conversion
is therefore checked against an independently known value, and every round trip is
checked for exactness.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from fieldsolver import units as u


# ================================================================================
# Constants
# ================================================================================


def test_free_space_impedance():
    """eta0 = sqrt(mu0/eps0) must be the familiar 376.730... ohm."""
    assert u.ETA0 == pytest.approx(376.730313, rel=1e-8)


def test_constants_are_mutually_consistent_with_light_speed():
    """1/sqrt(mu0*eps0) must reproduce c exactly.

    Post-2019 SI, mu0 is measured rather than defined, so this is a real consistency
    check on the CODATA values rather than a tautology.
    """
    assert 1.0 / math.sqrt(u.MU0 * u.EPS0) == pytest.approx(u.C0, rel=1e-9)


def test_neper_to_db_conversion_factor():
    """1 Np = 20/ln(10) dB = 8.6858896... dB for a field quantity."""
    assert u.NEPER_TO_DB == pytest.approx(8.685889638, rel=1e-9)


def test_mu0_is_close_to_but_not_exactly_4pi_e_minus_7():
    """Documents the post-2019 SI redefinition rather than assuming the old value."""
    legacy = 4.0e-7 * math.pi
    assert u.MU0 == pytest.approx(legacy, rel=1e-8)
    assert u.MU0 != legacy


# ================================================================================
# Length
# ================================================================================


def test_inch_is_exactly_25_4_mm():
    """The international inch is exact by definition; no rounding is acceptable."""
    assert u.inch(1.0) == 0.0254
    assert u.mil(1000.0) == pytest.approx(0.0254, rel=1e-15)


@pytest.mark.parametrize(
    "forward,backward,value",
    [
        (u.mm, u.to_mm, 1.6),
        (u.um, u.to_um, 34.8),
        (u.mil, u.to_mil, 5.0),
        (u.inch, u.to_inch, 0.125),
    ],
)
def test_length_round_trips(forward, backward, value):
    assert backward(forward(value)) == pytest.approx(value, rel=1e-15)


def test_length_conversions_against_known_values():
    assert u.mil(5.0) == pytest.approx(127e-6, rel=1e-12)  # 5 mil = 127 um
    assert u.to_mil(u.mm(1.0)) == pytest.approx(39.3700787, rel=1e-6)
    assert u.mm(1.6) == pytest.approx(0.0016, rel=1e-15)  # typical PCB thickness


def test_conversions_preserve_scalar_versus_array():
    """Scalars in, scalars out -- so call sites can use results in f-strings safely."""
    assert isinstance(u.mil(5.0), float)
    result = u.mil(np.array([1.0, 2.0, 3.0]))
    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, [25.4e-6, 50.8e-6, 76.2e-6], rtol=1e-12)


# ================================================================================
# Frequency
# ================================================================================


def test_frequency_scaling():
    assert u.GHz(2.5) == pytest.approx(2.5e9, rel=1e-15)
    assert u.MHz(100.0) == pytest.approx(1e8, rel=1e-15)
    assert u.to_GHz(u.GHz(28.0)) == pytest.approx(28.0, rel=1e-15)


# ================================================================================
# Copper weight
# ================================================================================


def test_one_oz_copper_matches_industry_nominal():
    """1 oz/ft^2 = 1.37 mil = 34.8 um under the IPC-family convention."""
    assert u.copper_weight_to_thickness(1.0) * 1e6 == pytest.approx(34.8, abs=0.01)
    assert u.copper_weight_to_thickness(1.0) == pytest.approx(u.mil(1.37), rel=1e-12)


def test_density_derived_thickness_is_about_two_percent_thinner():
    """The physics-derived value and the industry nominal genuinely differ.

    Both are provided deliberately; this pins the ~2% gap so that neither can be
    silently changed to match the other.
    """
    ipc = u.copper_weight_to_thickness(1.0, "ipc")
    density = u.copper_weight_to_thickness(1.0, "density")

    assert density * 1e6 == pytest.approx(34.06, abs=0.01)
    assert density < ipc
    assert (ipc / density - 1.0) == pytest.approx(0.0218, abs=0.002)


def test_copper_weight_is_linear_in_weight():
    for standard in ("ipc", "density"):
        base = u.copper_weight_to_thickness(1.0, standard)
        assert u.copper_weight_to_thickness(0.5, standard) == pytest.approx(base / 2)
        assert u.copper_weight_to_thickness(2.0, standard) == pytest.approx(base * 2)
        assert u.copper_weight_to_thickness(3.0, standard) == pytest.approx(base * 3)


@pytest.mark.parametrize("standard", ["ipc", "density"])
@pytest.mark.parametrize("oz", [0.5, 1.0, 2.0, 3.0])
def test_copper_weight_round_trip(standard, oz):
    thickness = u.copper_weight_to_thickness(oz, standard)
    assert u.thickness_to_copper_weight(thickness, standard) == pytest.approx(oz, rel=1e-12)


def test_unknown_copper_standard_raises_with_the_valid_options():
    with pytest.raises(ValueError, match="density.*ipc|ipc.*density"):
        u.copper_weight_to_thickness(1.0, "nominal")
    with pytest.raises(ValueError, match="unknown copper weight standard"):
        u.thickness_to_copper_weight(35e-6, "nominal")


# ================================================================================
# Attenuation
# ================================================================================


def test_attenuation_conversions_round_trip():
    for value in (0.1, 0.37, 2.5):
        assert u.np_per_m_to_db_per_inch(
            u.db_per_inch_to_np_per_m(value)
        ) == pytest.approx(value, rel=1e-12)


def test_db_per_inch_is_db_per_metre_times_inch():
    alpha = 3.7
    assert u.np_per_m_to_db_per_inch(alpha) == pytest.approx(
        u.np_per_m_to_db_per_m(alpha) * u.METRE_PER_INCH, rel=1e-15
    )


def test_attenuation_magnitude_is_physically_sensible():
    """A realistic FR-4 loss figure must convert to a realistic Np/m figure.

    ~0.5 dB/inch at 10 GHz is typical for FR-4 stripline; the check guards against
    a factor-of-2 slip between field and power decibels.
    """
    alpha_np = u.db_per_inch_to_np_per_m(0.5)
    assert 2.0 < alpha_np < 3.0
    assert u.np_per_m_to_db_per_inch(alpha_np) == pytest.approx(0.5, rel=1e-12)


# ================================================================================
# Skin depth and wavelength
# ================================================================================


def test_copper_skin_depth_against_textbook_values():
    """Copper skin depth: ~2.09 um at 1 GHz and ~66 um at 1 MHz."""
    sigma_cu = 5.8e7
    assert u.skin_depth(1e9, sigma_cu) * 1e6 == pytest.approx(2.09, abs=0.01)
    assert u.skin_depth(1e6, sigma_cu) * 1e6 == pytest.approx(66.1, abs=0.1)


def test_skin_depth_scales_as_inverse_sqrt_frequency():
    sigma_cu = 5.8e7
    d1 = u.skin_depth(1e9, sigma_cu)
    d100 = u.skin_depth(100e9, sigma_cu)
    assert d1 / d100 == pytest.approx(10.0, rel=1e-12)


def test_magnetic_underlayer_shrinks_skin_depth():
    """ENIG's nickel is magnetic; mu_r must reduce skin depth as sqrt(mu_r).

    This is why an ENIG finish raises loss at high frequency, and the reason mu_r
    is a parameter here at all.
    """
    sigma_ni = 1.4e7
    plain = u.skin_depth(10e9, sigma_ni, mu_r=1.0)
    magnetic = u.skin_depth(10e9, sigma_ni, mu_r=100.0)
    assert magnetic == pytest.approx(plain / 10.0, rel=1e-12)


def test_skin_depth_accepts_arrays():
    result = u.skin_depth(np.array([1e6, 1e9]), 5.8e7)
    assert isinstance(result, np.ndarray)
    assert result[0] > result[1]


def test_free_space_wavelength():
    assert u.free_space_wavelength(u.GHz(1.0)) == pytest.approx(0.29979, abs=1e-5)
    assert u.free_space_wavelength(u.GHz(28.0)) == pytest.approx(0.010707, abs=1e-6)


@pytest.mark.parametrize("bad_f", [0.0, -1e9])
def test_dc_raises_for_quantities_that_diverge_there(bad_f):
    """Skin depth and wavelength are infinite at DC; that must be an error, not inf."""
    with pytest.raises(ValueError, match="undefined at DC|must be positive"):
        u.skin_depth(bad_f, 5.8e7)
    with pytest.raises(ValueError, match="undefined at DC|must be positive"):
        u.free_space_wavelength(bad_f)
