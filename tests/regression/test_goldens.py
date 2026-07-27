"""Compare today's extraction against the recorded corpus.

See :mod:`tests.regression.golden` for what the corpus is, why its tolerance is what
it is, and how to regenerate it.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gmsh", reason="the regression corpus is meshed")

from .golden import CASES, TOLERANCE, load, solve_case  # noqa: E402


@pytest.fixture(scope="module")
def goldens() -> dict:
    return load()


@pytest.mark.slow
@pytest.mark.parametrize("name", CASES)
def test_extraction_matches_the_recorded_corpus(name, goldens):
    """Every matrix entry, not just the headline impedance."""
    expected = goldens["cases"][name]
    actual = solve_case(name)

    assert actual["conductors"] == expected["conductors"], (
        "the conductor ordering changed, which silently permutes every matrix below"
    )

    for quantity in (
        "capacitance",
        "inductance",
        "conductance",
        "impedance",
        "effective_permittivity",
    ):
        recorded = np.asarray(expected[quantity], dtype=float)
        computed = np.asarray(actual[quantity], dtype=float)
        assert computed.shape == recorded.shape, f"{quantity} changed shape"

        # Relative comparison against the largest entry rather than entry by entry:
        # an off-diagonal near zero would otherwise fail on noise that is negligible
        # against the matrix it belongs to.
        scale = np.abs(recorded).max()
        drift = np.abs(computed - recorded).max() / scale
        assert drift < TOLERANCE, (
            f"{name} {quantity} drifted by {drift:.2e} (tolerance {TOLERANCE:.0e})\n"
            f"  recorded: {np.array2string(recorded, precision=6)}\n"
            f"  computed: {np.array2string(computed, precision=6)}\n"
            f"If the change is intended, regenerate with "
            f"'python -m tests.regression.golden' and review the diff."
        )

    if "modal" in expected:
        for mode, value in expected["modal"].items():
            assert actual["modal"][mode] == pytest.approx(value, rel=TOLERANCE), (
                f"{name} {mode}-mode impedance drifted"
            )


def test_the_corpus_covers_every_standard_structure(goldens):
    """A case quietly dropped from the corpus is a regression test quietly deleted."""
    assert set(goldens["cases"]) == set(CASES)


def test_the_corpus_records_the_conditions_it_was_taken_under(goldens):
    """A golden without its frequency and refinement is not reproducible."""
    assert "frequency_hz" in goldens
    assert "refinement" in goldens
