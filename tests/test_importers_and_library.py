"""Tests for the Altium importer and the laminate library.

The Altium importer is exercised against a real ``.PcbDoc`` from the user's projects.
The decisive test is that unused layer slots are excluded: an Altium file always
contains all 32 copper slots pre-filled with plausible-looking placeholder defaults,
and the reference board declares four real layers among 28 decoys.
"""

from __future__ import annotations

import pathlib

import pytest

from fieldsolver.materials.library import (
    LAMINATES,
    available_laminates,
    laminate,
)
from fieldsolver.materials.causality import kramers_kronig_residual
from fieldsolver.stackup.model import LayerKind, MetalLayer, DielectricLayer, Stackup
from fieldsolver.stackup.importers.altium import (
    import_altium_stackup,
    parse_altium_length,
    parse_altium_records,
)

PCBDOC = pathlib.Path(r"C:/Users/Steven/work/comms-v4-hardware/comms-v4.PcbDoc")

requires_pcbdoc = pytest.mark.skipif(
    not PCBDOC.exists(), reason="reference Altium board not present"
)


# ================================================================================
# Altium primitives
# ================================================================================


@pytest.mark.parametrize(
    "text,expected_um",
    [
        ("1.5mil", 38.1),
        ("4.55mil", 115.57),
        ("0.035mm", 35.0),
        ("0.7087mil", 18.0),
        ("35um", 35.0),
        ("0.001in", 25.4),
        ("1.5", 38.1),  # bare number is mils, Altium's native unit
    ],
)
def test_length_parsing(text, expected_um):
    assert parse_altium_length(text) * 1e6 == pytest.approx(expected_um, rel=1e-3)


@pytest.mark.parametrize("bad", ["", "abc", "1.5furlongs", "mil"])
def test_bad_length_strings_are_rejected(bad):
    with pytest.raises(ValueError):
        parse_altium_length(bad)


def test_record_parsing_strips_stray_carriage_returns():
    """Altium leaves \\r inside some material names."""
    records = parse_altium_records(b"|LAYER1NAME=Top|LAYER1DIELMATERIAL=FR-4\r|X=1|")
    assert records["LAYER1NAME"] == "Top"
    assert records["LAYER1DIELMATERIAL"] == "FR-4"


# ================================================================================
# Altium import from the real board
# ================================================================================


@requires_pcbdoc
def test_only_linked_layers_are_imported():
    """The central test: 4 real layers, not the 32 slots the file contains.

    Every Altium file pre-fills all 32 copper slots with placeholder defaults
    (12.6 mil of Dk 4.8 FR-4). Importing by slot order rather than by following the
    PREV/NEXT chain would yield a 32-layer board roughly 400 mil thick.
    """
    stackup = import_altium_stackup(PCBDOC)

    assert stackup.copper_count == 4
    assert [layer.name for layer in stackup.metal_layers] == [
        "L1-SIG",
        "L2-GND",
        "L3-3.3V-GND",
        "L4-SIG",
    ]
    assert any("unused Altium slot" in note for note in stackup.notes)


@requires_pcbdoc
def test_total_thickness_is_plausible_for_a_four_layer_board():
    stackup = import_altium_stackup(PCBDOC)
    assert stackup.total_thickness / 25.4e-6 == pytest.approx(60.12, abs=0.05)
    # A 32-layer misparse would land near 400 mil.
    assert stackup.total_thickness < 2.0e-3


@requires_pcbdoc
def test_core_and_prepreg_thicknesses_match_the_source_values():
    """4.55 mil prepreg and 45.6 mil core, read straight from the file."""
    stackup = import_altium_stackup(PCBDOC)

    assert stackup.separation("L2-GND", "L1-SIG") / 25.4e-6 == pytest.approx(4.55, abs=0.01)
    assert stackup.separation("L3-3.3V-GND", "L2-GND") / 25.4e-6 == pytest.approx(45.6, abs=0.01)
    assert stackup.separation("L4-SIG", "L3-3.3V-GND") / 25.4e-6 == pytest.approx(4.55, abs=0.01)


@requires_pcbdoc
def test_dielectric_types_are_mapped_from_the_altium_enum():
    """DIELTYPE 1 = core, 2 = prepreg, 3 = surface material."""
    stackup = import_altium_stackup(PCBDOC)
    kinds = {layer.name: layer.kind for layer in stackup.dielectric_layers}

    assert any(kind is LayerKind.CORE for kind in kinds.values())
    assert any(kind is LayerKind.PREPREG for kind in kinds.values())
    assert sum(kind is LayerKind.SOLDER_MASK for kind in kinds.values()) == 2


@requires_pcbdoc
def test_solder_resist_faces_get_distinct_names_and_positions():
    """Regression: both faces were named "Solder Resist", so the bottom inherited
    the top's coordinates from the name-keyed position lookup."""
    stackup = import_altium_stackup(PCBDOC)
    masks = [
        layer for layer in stackup.dielectric_layers if layer.kind is LayerKind.SOLDER_MASK
    ]
    assert len(masks) == 2
    assert masks[0].name != masks[1].name

    bounds = stackup.layer_bounds()
    assert len(bounds) == len(stackup.layers), "every layer needs its own position"

    lowest = min(bounds.values(), key=lambda pair: pair[0])
    highest = max(bounds.values(), key=lambda pair: pair[1])
    assert lowest[0] == pytest.approx(0.0)
    assert highest[1] == pytest.approx(stackup.total_thickness)


@requires_pcbdoc
def test_bottom_copper_has_no_dielectric_beneath_it():
    """The last slot's DIELHEIGHT is a leftover default and must be discarded.

    Keeping it would add a spurious 12.6 mil FR-4 layer below the bottom copper.
    """
    stackup = import_altium_stackup(PCBDOC)
    names = [layer.name for layer in stackup.layers]
    bottom_copper = names.index("L4-SIG")

    below = stackup.layers[bottom_copper + 1 :]
    assert all(layer.kind is LayerKind.SOLDER_MASK for layer in below)


@requires_pcbdoc
def test_missing_loss_tangent_is_flagged_prominently():
    """Altium's Board6 fields store no Df, so everything imports lossless."""
    stackup = import_altium_stackup(PCBDOC)
    note = next(n for n in stackup.notes if "loss tangent" in n)
    assert "LOSSLESS" in note

    for layer in stackup.dielectric_layers:
        assert layer.material.through_thickness.df(1e9) == pytest.approx(0.0, abs=1e-12)


@requires_pcbdoc
def test_imported_dk_values_survive_as_causal_models():
    stackup = import_altium_stackup(PCBDOC)
    core = next(
        layer for layer in stackup.dielectric_layers if layer.kind is LayerKind.CORE
    )
    assert core.material.through_thickness.dk(1e9) == pytest.approx(4.24, rel=1e-6)
    assert core.material.through_thickness.is_causal


def test_non_ole_file_is_rejected_clearly(tmp_path):
    fake = tmp_path / "not-really.PcbDoc"
    fake.write_text("this is ASCII, not OLE", encoding="utf-8")
    with pytest.raises(ValueError, match="not an OLE compound document"):
        import_altium_stackup(fake)


# ================================================================================
# Duplicate layer names
# ================================================================================


def test_stackup_rejects_duplicate_layer_names():
    """Names index vertical position, so a collision loses a layer silently."""
    from fieldsolver.materials.anisotropy import UniaxialDielectric
    from fieldsolver.materials.dielectric import DjordjevicSarkar

    material = UniaxialDielectric.isotropic(DjordjevicSarkar.from_dk_df(3.5, 0.02, 1e9))
    with pytest.raises(ValueError, match="must be unique"):
        Stackup(
            layers=(
                DielectricLayer("Solder Resist", 20e-6, material, LayerKind.SOLDER_MASK),
                MetalLayer("F.Cu", 35e-6),
                DielectricLayer("Solder Resist", 20e-6, material, LayerKind.SOLDER_MASK),
            )
        )


# ================================================================================
# Laminate library
# ================================================================================


def test_every_library_entry_is_causal_and_self_consistent():
    for key, spec in LAMINATES.items():
        model = spec.model()
        assert model.dk(spec.f_hz) == pytest.approx(spec.dk, rel=1e-9), key
        assert model.df(spec.f_hz) == pytest.approx(spec.df, rel=1e-9), key
        assert kramers_kronig_residual(model.permittivity, 1e8, 1e10).is_causal, key


def test_rf_laminates_are_specified_at_ten_gigahertz_and_fr4_at_one():
    """Vendors differ, so the frequency is stored per entry rather than assumed."""
    assert LAMINATES["RO4350B"].f_hz == 1e10
    assert LAMINATES["RT5880"].f_hz == 1e10
    assert LAMINATES["370HR"].f_hz == 1e9
    assert LAMINATES["FR4"].f_hz == 1e9


def test_low_loss_laminates_really_are_lower_loss():
    """Orders the library by Df as a sanity check on the tabulated values.

    Note that 370HR is a *high-Tg FR-4*, not a low-loss material -- its Df sits in
    the same band as generic FR-4, and marginally above the round 0.020 placeholder.
    The meaningful grouping is FR-4 class against low-loss class, so that is what is
    asserted rather than a strict total ordering across the whole table.
    """
    df = {key: spec.df for key, spec in LAMINATES.items()}

    assert df["RT5880"] < df["RO4003C"] < df["Megtron6"] < df["FR408HR"] < df["370HR"]

    fr4_class = (df["FR4"], df["370HR"])
    low_loss = (df["FR408HR"], df["Megtron6"], df["RO4350B"], df["RO4003C"], df["RT5880"])
    assert min(fr4_class) > max(low_loss), "the two classes must not overlap"


def test_unreinforced_laminates_are_nearly_isotropic():
    """PTFE films have no woven glass, so their anisotropy ratio must be near 1."""
    assert LAMINATES["RT5880"].anisotropy_ratio < 1.05
    assert LAMINATES["RO3003"].anisotropy_ratio < 1.05
    assert LAMINATES["soldermask"].anisotropy_ratio == 1.0
    # Woven-glass materials must not be.
    assert LAMINATES["370HR"].anisotropy_ratio >= 1.05


def test_lookup_is_forgiving_about_punctuation_and_case():
    for key in ("RO4350B", "ro4350b", "RO-4350-B", "ro 4350 b"):
        material = laminate(key)
        assert material.through_thickness.dk(1e10) == pytest.approx(3.48, rel=1e-6)


def test_anisotropic_flag_controls_the_returned_tensor():
    anisotropic = laminate("370HR", anisotropic=True)
    isotropic = laminate("370HR", anisotropic=False)

    assert anisotropic.anisotropy_ratio(1e9) > 1.0
    assert isotropic.is_isotropic
    # The datasheet value is treated as through-thickness in both cases.
    assert anisotropic.through_thickness.dk(1e9) == pytest.approx(
        isotropic.through_thickness.dk(1e9), rel=1e-9
    )


def test_unknown_laminate_lists_alternatives_and_the_escape_hatch():
    with pytest.raises(KeyError, match="from_dk_df"):
        laminate("Unobtainium-9000")


def test_available_laminates_is_sorted_and_matches_the_table():
    assert available_laminates() == sorted(LAMINATES)


def test_every_entry_carries_a_note():
    """Each value is nominal, so each needs its caveat recorded next to it."""
    for key, spec in LAMINATES.items():
        assert spec.note, f"{key} has no note"
