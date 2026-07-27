"""Tests for uniaxial laminate anisotropy and resin-content mixing.

The single most important thing verified here is the **tensor ordering**. The solver
works in a cross-section where y is the board normal, so the through-thickness
permittivity belongs in the *middle* slot. Material-science convention puts the optic
axis last, and copying that convention would put the wrong permittivity in the
vertical direction -- the direction that dominates stripline impedance. A swap there
would shift Z0 by several percent while remaining entirely plausible-looking.
"""

from __future__ import annotations

import numpy as np
import pytest

from fieldsolver.materials.anisotropy import (
    EPOXY_DK,
    E_GLASS_DK,
    UniaxialDielectric,
    laminate_from_resin_content,
    wiener_bounds,
)
from fieldsolver.materials.causality import kramers_kronig_residual
from fieldsolver.materials.dielectric import DjordjevicSarkar

BASE = DjordjevicSarkar.from_dk_df(4.3, 0.020, 1e9)


# ================================================================================
# Wiener bounds
# ================================================================================


def test_wiener_bounds_are_ordered_and_bracket_both_constituents():
    lower, upper = wiener_bounds(E_GLASS_DK, EPOXY_DK, 0.5)
    assert lower < upper
    assert EPOXY_DK < lower < upper < E_GLASS_DK


def test_wiener_bounds_collapse_at_pure_phases():
    """With one phase absent, both bounds must equal the remaining constituent."""
    for fraction, expected in ((0.0, EPOXY_DK), (1.0, E_GLASS_DK)):
        lower, upper = wiener_bounds(E_GLASS_DK, EPOXY_DK, fraction)
        assert lower == pytest.approx(expected, rel=1e-12)
        assert upper == pytest.approx(expected, rel=1e-12)


def test_wiener_bounds_match_the_arithmetic_and_harmonic_means():
    """The bounds are exact formulas, so check them against the definitions."""
    v = 0.42
    lower, upper = wiener_bounds(6.1, 3.2, v)
    assert upper == pytest.approx(v * 6.1 + (1 - v) * 3.2, rel=1e-14)
    assert lower == pytest.approx(1.0 / (v / 6.1 + (1 - v) / 3.2), rel=1e-14)


@pytest.mark.parametrize("fraction", [-0.1, 1.1])
def test_wiener_bounds_reject_impossible_fractions(fraction):
    with pytest.raises(ValueError, match=r"must lie in \[0, 1\]"):
        wiener_bounds(6.1, 3.2, fraction)


# ================================================================================
# Tensor ordering -- y is the board normal
# ================================================================================


def test_tensor_puts_through_thickness_in_the_y_slot():
    """eps_yy must be the through-thickness value; eps_xx and eps_zz in-plane.

    This is the ordering test the module exists to protect. z is the propagation
    direction and lies *in the plane of the board*, so it takes the in-plane value,
    not the through-thickness one.
    """
    laminate = UniaxialDielectric.from_anisotropy_ratio(BASE, 1.10)
    tensor = laminate.permittivity_tensor(1e9)

    assert tensor.shape == (3,)
    eps_xx, eps_yy, eps_zz = tensor

    assert eps_xx == eps_zz, "x and z are both in-plane and must match"
    assert eps_xx != eps_yy, "y is through-thickness and must differ"
    assert eps_yy.real == pytest.approx(BASE.dk(1e9), rel=1e-12)
    assert eps_xx.real == pytest.approx(BASE.dk(1e9) * 1.10, rel=1e-3)


def test_tensor_broadcasts_over_frequency():
    laminate = laminate_from_resin_content(0.55)
    f = np.array([1e8, 1e9, 1e10])
    tensor = laminate.permittivity_tensor(f)

    assert tensor.shape == (3, 3)  # (n_frequencies, 3 components)
    np.testing.assert_allclose(tensor[:, 0], tensor[:, 2], rtol=1e-15)
    assert np.all(tensor[:, 0].real > tensor[:, 1].real)


def test_isotropic_wrapper_gives_a_degenerate_tensor():
    """Isotropic materials must go through the same code path without a special case."""
    laminate = UniaxialDielectric.isotropic(BASE)
    assert laminate.is_isotropic
    assert laminate.anisotropy_ratio(1e9) == pytest.approx(1.0, rel=1e-15)

    tensor = laminate.permittivity_tensor(1e9)
    assert tensor[0] == tensor[1] == tensor[2]


# ================================================================================
# Physical direction of the anisotropy
# ================================================================================


def test_in_plane_permittivity_exceeds_through_thickness():
    """Parallel mixing beats series mixing, so in-plane Dk must be the larger.

    Getting this backwards is the other way to be wrong here, and it would look
    just as plausible on a summary line.
    """
    for resin_fraction in (0.4, 0.5, 0.6, 0.7):
        laminate = laminate_from_resin_content(resin_fraction)
        assert laminate.anisotropy_ratio(1e9) > 1.0


def test_anisotropy_ratio_is_in_the_range_reported_for_woven_glass():
    """Ratios outside roughly 1.02-1.20 would indicate a modelling error."""
    for resin_fraction in (0.4, 0.5, 0.6, 0.7):
        ratio = laminate_from_resin_content(resin_fraction).anisotropy_ratio(1e9)
        assert 1.02 < ratio < 1.20


def test_mixing_parameter_moves_in_plane_between_the_bounds():
    """in_plane_mixing = 0 collapses the anisotropy; 1 maximises it."""
    isotropic_limit = laminate_from_resin_content(0.55, in_plane_mixing=0.0)
    default = laminate_from_resin_content(0.55, in_plane_mixing=0.5)
    parallel_limit = laminate_from_resin_content(0.55, in_plane_mixing=1.0)

    assert isotropic_limit.anisotropy_ratio(1e9) == pytest.approx(1.0, abs=1e-9)
    assert (
        1.0
        < default.anisotropy_ratio(1e9)
        < parallel_limit.anisotropy_ratio(1e9)
    )


def test_through_thickness_equals_the_series_bound_exactly():
    """Field crosses the phases strictly in series, so that bound should be used as-is."""
    resin_fraction = 0.55
    laminate = laminate_from_resin_content(resin_fraction)
    series, _parallel = wiener_bounds(E_GLASS_DK, EPOXY_DK, 1.0 - resin_fraction)
    assert laminate.through_thickness.dk(1e9) == pytest.approx(series, rel=1e-9)


# ================================================================================
# Resin content propagation
# ================================================================================


def test_more_resin_lowers_dk_in_both_directions():
    """The whole point: changing resin content must move Dk, not leave it pinned."""
    fractions = [0.40, 0.50, 0.60, 0.70]
    plane = [laminate_from_resin_content(r).in_plane.dk(1e9) for r in fractions]
    normal = [laminate_from_resin_content(r).through_thickness.dk(1e9) for r in fractions]

    assert np.all(np.diff(plane) < 0.0)
    assert np.all(np.diff(normal) < 0.0)


def test_resin_content_dk_lands_in_the_fr4_range():
    """Typical prepreg at 50-60% resin should give Dk around 3.9-4.5 at 1 GHz."""
    for resin_fraction in (0.50, 0.55, 0.60):
        laminate = laminate_from_resin_content(resin_fraction)
        assert 3.8 < laminate.through_thickness.dk(1e9) < 4.5
        assert 3.8 < laminate.in_plane.dk(1e9) < 4.8


def test_resin_content_loss_is_between_the_constituents():
    """Mixed loss tangent must not exceed the lossier phase or undercut the cleaner one."""
    laminate = laminate_from_resin_content(0.55)
    for direction in (laminate.in_plane, laminate.through_thickness):
        assert 0.004 <= direction.df(1e9) <= 0.025


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_resin_content_rejects_impossible_fractions(bad):
    with pytest.raises(ValueError, match=r"must lie in \[0, 1\]"):
        laminate_from_resin_content(bad)


def test_resin_content_rejects_bad_mixing_parameter():
    with pytest.raises(ValueError, match="in_plane_mixing"):
        laminate_from_resin_content(0.5, in_plane_mixing=1.5)


# ================================================================================
# from_anisotropy_ratio
# ================================================================================


def test_datasheet_model_is_treated_as_through_thickness_by_default():
    """Clamped-stripline measurement is through-thickness, so that is the default.

    The supplied model must be preserved untouched in that direction, with the
    in-plane value derived upward from it.
    """
    laminate = UniaxialDielectric.from_anisotropy_ratio(BASE, 1.12)
    assert laminate.through_thickness is BASE
    assert laminate.in_plane.dk(1e9) > BASE.dk(1e9)


def test_reference_can_be_switched_to_in_plane():
    laminate = UniaxialDielectric.from_anisotropy_ratio(BASE, 1.12, reference="in_plane")
    assert laminate.in_plane is BASE
    assert laminate.through_thickness.dk(1e9) < BASE.dk(1e9)


def test_from_anisotropy_ratio_preserves_the_loss_tangent():
    """Both directions sample the same materials, so Df should stay put."""
    laminate = UniaxialDielectric.from_anisotropy_ratio(BASE, 1.10)
    assert laminate.in_plane.df(1e9) == pytest.approx(BASE.df(1e9), rel=1e-9)


def test_ratio_of_one_gives_an_effectively_isotropic_laminate():
    laminate = UniaxialDielectric.from_anisotropy_ratio(BASE, 1.0)
    assert laminate.anisotropy_ratio(1e9) == pytest.approx(1.0, rel=1e-9)


def test_ratio_below_one_is_rejected():
    with pytest.raises(ValueError, match="at least 1"):
        UniaxialDielectric.from_anisotropy_ratio(BASE, 0.9)


def test_unknown_reference_direction_is_rejected():
    with pytest.raises(ValueError, match="reference must be"):
        UniaxialDielectric.from_anisotropy_ratio(BASE, 1.1, reference="sideways")


# ================================================================================
# Causality survives the anisotropic construction
# ================================================================================


@pytest.mark.parametrize(
    "laminate",
    [
        laminate_from_resin_content(0.55),
        UniaxialDielectric.from_anisotropy_ratio(BASE, 1.12),
    ],
    ids=["resin-content", "anisotropy-ratio"],
)
def test_both_directions_remain_causal(laminate):
    """Deriving one direction from another must not break causality."""
    for direction in (laminate.in_plane, laminate.through_thickness):
        report = kramers_kronig_residual(direction.permittivity, 1e8, 1e10)
        assert report.is_causal, str(report)


def test_summary_reports_both_directions_and_the_ratio():
    text = laminate_from_resin_content(0.55).summary()
    assert "in-plane" in text and "through-thickness" in text and "ratio" in text
