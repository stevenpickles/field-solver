"""Tests for the convergence harness itself.

The harness is what will certify every solver, so it has to be certified first --
against synthetic sequences whose exact order is known by construction. If the
harness reported a flattering order, every downstream accuracy claim would inherit
the flattery.
"""

from __future__ import annotations

import numpy as np
import pytest

from fieldsolver.validation import (
    ConvergenceStudy,
    assert_converges_at_order,
    richardson_extrapolate,
    run_convergence_study,
)

LADDER = [0.4, 0.2, 0.1, 0.05, 0.025]


# ================================================================================
# Order recovery on synthetic sequences
# ================================================================================


@pytest.mark.parametrize("order", [1.0, 2.0, 3.0, 4.0])
def test_recovers_known_order_with_reference(order):
    """A clean h^p sequence must yield p back, given the exact value."""
    exact = 7.5
    study = run_convergence_study(
        lambda h: exact + 2.3 * h**order, LADDER, reference=exact
    )
    assert study.observed_order == pytest.approx(order, abs=1e-6)
    assert study.is_converging


@pytest.mark.parametrize("order", [1.0, 2.0, 3.0, 4.0])
def test_recovers_known_order_without_reference(order):
    """Richardson must recover both the order and the limit from the sequence alone.

    This is the case that matters for real geometries, where no closed form exists.
    """
    exact = -3.25
    study = run_convergence_study(lambda h: exact + 1.7 * h**order, LADDER)
    assert study.observed_order == pytest.approx(order, rel=2e-3)
    assert study.richardson_limit == pytest.approx(exact, rel=1e-6, abs=1e-9)


def test_extrapolated_limit_beats_the_finest_mesh():
    """The whole point of extrapolation: the limit must be closer than any single run.

    Here the finest mesh is ~1% off; the extrapolated value should be orders of
    magnitude better.
    """
    exact = 50.0
    study = run_convergence_study(lambda h: exact * (1.0 + 4.0 * h**2), LADDER)

    finest_error = abs(study.values[-1] - exact)
    limit_error = abs(study.richardson_limit - exact)
    assert limit_error < finest_error / 100.0


def test_tolerates_a_noisy_sequence():
    """Small perturbations must not derail the fitted order.

    Real solves carry linear-solver tolerance and mesh-generation jitter, so the
    fit has to be robust to a little noise rather than assuming clean data.
    """
    exact = 12.0
    rng = np.random.default_rng(20260725)
    noise = rng.normal(scale=1e-9, size=len(LADDER))

    study = run_convergence_study(
        lambda h: exact + 5.0 * h**2 + noise[LADDER.index(h)],
        LADDER,
        reference=exact,
    )
    assert study.observed_order == pytest.approx(2.0, abs=0.05)


def test_handles_non_constant_refinement_ratio():
    """The ladder need not halve; an irregular ratio must still fit correctly."""
    exact = 1.0
    irregular = [0.5, 0.31, 0.17, 0.08, 0.037]
    study = run_convergence_study(lambda h: exact + 3.0 * h**2, irregular, reference=exact)
    assert study.observed_order == pytest.approx(2.0, abs=1e-6)


# ================================================================================
# Rejecting bad studies
# ================================================================================


def test_non_monotonic_errors_are_flagged_and_rejected():
    """A wandering sequence is not in the asymptotic regime and must not be certified."""
    exact = 1.0
    values = [1.5, 1.05, 1.20, 1.02, 1.10]  # noisy, not settling
    study = ConvergenceStudy(
        h=np.array(LADDER), values=np.array(values), reference=exact
    )
    assert not study.is_converging
    with pytest.raises(AssertionError, match="not decreasing monotonically"):
        assert_converges_at_order(study, expected=2.0)


def test_assert_rejects_an_order_that_falls_short():
    """A first-order solver must not pass a second-order assertion."""
    exact = 4.0
    study = run_convergence_study(lambda h: exact + h**1.0, LADDER, reference=exact)
    with pytest.raises(AssertionError, match="falls short"):
        assert_converges_at_order(study, expected=2.0, tol=0.3)


def test_assert_accepts_superconvergence():
    """Beating the expected order is a success, not a failure."""
    exact = 4.0
    study = run_convergence_study(lambda h: exact + h**4.0, LADDER, reference=exact)
    assert_converges_at_order(study, expected=2.0)


def test_assertion_message_includes_the_table():
    """CI failures must be diagnosable without re-running the study."""
    exact = 4.0
    study = run_convergence_study(lambda h: exact + h**1.0, LADDER, reference=exact)
    with pytest.raises(AssertionError) as excinfo:
        assert_converges_at_order(study, expected=2.0)
    message = str(excinfo.value)
    assert "observed order" in message
    assert "rel error" in message  # the table header
    assert "0.4" in message  # the coarsest refinement


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(h=[0.1, 0.2], values=[1.0, 2.0]), "at least 3"),
        (dict(h=[0.1, 0.2, 0.4], values=[1.0, 2.0, 3.0]), "coarse-to-fine"),
        (dict(h=[0.4, 0.2, 0.1], values=[1.0, 2.0]), "matching shapes"),
        (dict(h=[0.4, 0.0, -0.1], values=[1.0, 2.0, 3.0]), "must be positive"),
    ],
)
def test_malformed_studies_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        ConvergenceStudy(**{k: np.array(v) for k, v in kwargs.items()})


def test_exact_solver_reports_a_clear_error_rather_than_nonsense():
    """A solver that is exact at every refinement has no order to fit.

    That is a legitimate outcome (some geometries are captured exactly), so it must
    produce an explanatory error rather than -inf from log(0).
    """
    study = run_convergence_study(lambda h: 3.0, LADDER, reference=3.0)
    with pytest.raises(ValueError, match="fewer than two refinements have nonzero"):
        _ = study.observed_order


# ================================================================================
# Richardson triple
# ================================================================================


@pytest.mark.parametrize("order", [1.0, 2.0, 3.0, 4.0])
@pytest.mark.parametrize("c", [0.5, -0.5, 12.0])
@pytest.mark.parametrize("ratio", [2.0, 3.0])
def test_richardson_triple_recovers_order_and_limit(order, c, ratio):
    """Must hold for either sign of the error constant.

    Regression: the correction term was originally added rather than subtracted,
    which left an error of exactly the same size it was meant to remove -- invisible
    for a single sign convention, obvious across both.
    """
    exact = 2.0
    hs = [0.4, 0.4 / ratio, 0.4 / ratio**2]
    values = [exact + c * h**order for h in hs]

    limit, fitted_order = richardson_extrapolate(values, ratio)
    assert fitted_order == pytest.approx(order, rel=1e-9)
    assert limit == pytest.approx(exact, rel=1e-9)

    # The extrapolated limit must beat the finest value by a wide margin.
    assert abs(limit - exact) < abs(values[-1] - exact) * 1e-6


def test_richardson_triple_agrees_with_least_squares_fit():
    """The two independent extrapolation paths must agree.

    ``richardson_extrapolate`` uses a closed-form triple; ``ConvergenceStudy``
    fits the same model by least squares over the whole ladder. Agreement between
    them cross-checks both.
    """
    exact = 9.0
    hs = [0.4, 0.2, 0.1]
    values = [exact + 2.0 * h**2 for h in hs]

    triple_limit, triple_order = richardson_extrapolate(values, 2.0)
    study = ConvergenceStudy(h=np.array(hs), values=np.array(values))

    assert study.richardson_limit == pytest.approx(triple_limit, rel=1e-6)
    assert study.observed_order == pytest.approx(triple_order, rel=1e-3)


def test_richardson_rejects_a_non_asymptotic_sequence():
    """Differences that grow mean the data cannot support extrapolation."""
    with pytest.raises(ValueError, match="not shrinking"):
        richardson_extrapolate([1.0, 1.1, 1.5], 2.0)


def test_richardson_rejects_identical_finest_values():
    with pytest.raises(ValueError, match="identical"):
        richardson_extrapolate([1.0, 2.0, 2.0], 2.0)


@pytest.mark.parametrize("bad_ratio", [1.0, 0.5, -2.0])
def test_richardson_rejects_bad_ratio(bad_ratio):
    with pytest.raises(ValueError, match="ratio must exceed 1"):
        richardson_extrapolate([1.0, 0.5, 0.25], bad_ratio)


# ================================================================================
# Reporting
# ================================================================================


def test_table_reports_local_rates_and_dof_counts():
    exact = 1.0
    study = run_convergence_study(
        lambda h: (exact + h**2, int(round(1.0 / h**2))), LADDER, reference=exact
    )
    table = study.table()

    assert "Convergence study" in table
    assert "dofs" in table
    assert "observed order:       2.000" in table
    # Local rates between consecutive halvings should read as 2.
    assert table.count("   2.00") >= 3


def test_relative_errors_against_zero_reference_raise_clearly():
    study = ConvergenceStudy(
        h=np.array(LADDER[:3]), values=np.array([1e-3, 1e-4, 1e-5]), reference=0.0
    )
    with pytest.raises(ZeroDivisionError, match="zero reference"):
        _ = study.relative_errors
