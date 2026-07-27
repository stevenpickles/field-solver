"""Tests for the stackup model and the KiCad importer.

The importer is exercised against two **real** boards from the user's own projects
rather than synthetic fixtures, because the things that break s-expression parsing
are exactly the things nobody puts in a synthetic fixture: two different KiCad
formatting conventions, ``locked`` flags inside clauses, and multi-ply prepreg
written as a bare ``addsublayer`` atom.

Tests needing those files skip cleanly when they are absent, so the suite stays
runnable on a machine that does not have them.
"""

from __future__ import annotations

import pathlib

import pytest

from fieldsolver.materials.anisotropy import UniaxialDielectric
from fieldsolver.materials.conductor import ANNEALED_COPPER, ConductorStack
from fieldsolver.materials.dielectric import DjordjevicSarkar
from fieldsolver.stackup.importers.kicad import (
    ASSUMED_SPECIFICATION_FREQUENCY,
    import_kicad_stackup,
    parse_sexpr,
)
from fieldsolver.stackup.model import (
    DielectricLayer,
    LayerKind,
    MetalLayer,
    Stackup,
)

JETSON = pathlib.Path(
    r"C:/Users/Steven/work/jetson-orin-baseboard/jetson-orin-baseboard.kicad_pcb"
)
SATNOGS = pathlib.Path(
    r"C:/Users/Steven/work/satnogs-comms-hardware/satnogs-comms.kicad_pcb"
)

FR4 = UniaxialDielectric.isotropic(DjordjevicSarkar.from_dk_df(4.3, 0.02, 1e9))


def simple_stackup() -> Stackup:
    """A two-layer board: copper / 1.5 mm core / copper."""
    return Stackup(
        name="test",
        layers=(
            MetalLayer("F.Cu", 35e-6),
            DielectricLayer("core", 1.5e-3, FR4, LayerKind.CORE),
            MetalLayer("B.Cu", 35e-6),
        ),
    )


# ================================================================================
# S-expression parser
# ================================================================================


def test_parses_a_simple_layer_clause():
    assert parse_sexpr('(layer "F.Cu" (type "copper") (thickness 0.035))') == [
        ["layer", "F.Cu", ["type", "copper"], ["thickness", 0.035]]
    ]


def test_parses_trailing_flags_inside_a_clause():
    """``(thickness 0.1164 locked)`` appears throughout the satnogs board.

    A pattern expecting exactly ``(thickness <number>)`` either fails or captures
    the wrong token here.
    """
    parsed = parse_sexpr("(thickness 0.1164 locked)")
    assert parsed == [["thickness", 0.1164, "locked"]]


def test_quoted_numeric_strings_stay_strings():
    """A material named "2116" must not silently become the number 2116."""
    parsed = parse_sexpr('(material "2116")')
    assert parsed == [["material", "2116"]]
    assert isinstance(parsed[0][1], str)


def test_parses_bare_atoms_such_as_addsublayer():
    parsed = parse_sexpr("(layer (thickness 0.12) addsublayer (thickness 0.12))")
    assert "addsublayer" in parsed[0]


def test_handles_escaped_quotes_in_names():
    parsed = parse_sexpr(r'(layer "odd\"name")')
    assert parsed[0][1] == 'odd"name'


def test_whitespace_layout_does_not_matter():
    """KiCad 6 writes one line per layer; KiCad 7+ pretty-prints. Both must parse."""
    compact = parse_sexpr('(layer "F.Cu" (type "copper") (thickness 0.035))')
    pretty = parse_sexpr(
        '(layer "F.Cu"\n\t\t(type "copper")\n\t\t(thickness 0.035)\n\t)'
    )
    assert compact == pretty


@pytest.mark.parametrize(
    "text,match",
    [
        ("(layer", "unbalanced opening"),
        ("(layer))", "unbalanced closing"),
        ('(layer "unterminated', "unterminated quoted string"),
    ],
)
def test_malformed_sexpr_is_rejected(text, match):
    with pytest.raises(ValueError, match=match):
        parse_sexpr(text)


# ================================================================================
# Stackup geometry
# ================================================================================


def test_total_thickness_is_the_sum_of_layers():
    assert simple_stackup().total_thickness == pytest.approx(1.57e-3, rel=1e-12)


def test_layer_bounds_stack_from_zero_upward_without_gaps():
    """y increases upward from 0 at the bottom face; layers must tile exactly."""
    stackup = simple_stackup()
    bounds = stackup.layer_bounds()

    assert bounds["B.Cu"][0] == pytest.approx(0.0)
    assert bounds["F.Cu"][1] == pytest.approx(stackup.total_thickness)

    # Each layer's bottom must meet the one below it exactly.
    ordered = [bounds[layer.name] for layer in stackup.layers]
    for upper, lower in zip(ordered, ordered[1:]):
        assert upper[0] == pytest.approx(lower[1], abs=1e-15)


def test_layer_bounds_are_reported_top_first():
    """Reading order must match the fabrication drawing, whatever the internal walk."""
    names = list(simple_stackup().layer_bounds())
    assert names == ["F.Cu", "core", "B.Cu"]


def test_centre_and_separation():
    stackup = simple_stackup()
    assert stackup.centre_of("core") == pytest.approx(35e-6 + 0.75e-3, rel=1e-12)
    assert stackup.separation("B.Cu", "F.Cu") == pytest.approx(1.5e-3, rel=1e-12)


def test_separation_is_order_independent():
    stackup = simple_stackup()
    assert stackup.separation("B.Cu", "F.Cu") == stackup.separation("F.Cu", "B.Cu")


def test_metal_and_dielectric_partitions():
    stackup = simple_stackup()
    assert stackup.copper_count == 2
    assert len(stackup.dielectric_layers) == 1
    assert {layer.name for layer in stackup.metal_layers} == {"F.Cu", "B.Cu"}


def test_unknown_layer_name_lists_what_is_available():
    with pytest.raises(KeyError, match="F.Cu, core, B.Cu"):
        simple_stackup().layer_by_name("In7.Cu")


@pytest.mark.parametrize(
    "factory,exception,match",
    [
        (lambda: Stackup(layers=()), ValueError, "at least one layer"),
        (lambda: MetalLayer("F.Cu", 0.0), ValueError, "positive thickness"),
        (lambda: DielectricLayer("d", -1.0, FR4), ValueError, "positive thickness"),
        (
            lambda: DielectricLayer("d", 1e-3, DjordjevicSarkar.from_dk_df(4.3, 0.02, 1e9)),
            TypeError,
            "needs a UniaxialDielectric",
        ),
    ],
)
def test_invalid_stackups_are_rejected(factory, exception, match):
    with pytest.raises(exception, match=match):
        factory()


def test_summary_renders_layers_and_notes():
    stackup = Stackup(
        layers=simple_stackup().layers, name="demo", notes=("something to know",)
    )
    text = stackup.summary()
    assert "demo" in text and "2 copper layers" in text
    assert "F.Cu" in text and "soldermask" not in text
    assert "something to know" in text


# ================================================================================
# KiCad import -- real boards
# ================================================================================


@pytest.mark.skipif(not JETSON.exists(), reason="reference board not present")
def test_imports_eight_layer_board_to_standard_thickness():
    """An 8-layer board must come out at the standard 1.6 mm.

    Total thickness is an excellent end-to-end check: it is the sum of every parsed
    number, so an error anywhere -- a dropped ply, a missed unit conversion, a
    mis-captured ``locked`` token -- moves it off the nominal value.
    """
    stackup = import_kicad_stackup(JETSON)

    assert stackup.copper_count == 8
    assert stackup.total_thickness == pytest.approx(1.62e-3, rel=1e-9)
    assert 1.5e-3 < stackup.total_thickness < 1.7e-3


@pytest.mark.skipif(not JETSON.exists(), reason="reference board not present")
def test_multi_ply_prepreg_thicknesses_are_summed():
    """``addsublayer`` plies must all count toward the dielectric separation.

    Dielectrics 3 and 5 on this board are two 0.12 mm plies. Taking only the first
    would halve the separation and land directly as an impedance error.
    """
    stackup = import_kicad_stackup(JETSON)

    for name in ("dielectric 3", "dielectric 5"):
        assert stackup.layer_by_name(name).thickness == pytest.approx(0.24e-3, rel=1e-9)
    # Single-ply neighbours must be unaffected.
    assert stackup.layer_by_name("dielectric 1").thickness == pytest.approx(0.12e-3, rel=1e-9)

    assert any("plies summed" in note for note in stackup.notes)


@pytest.mark.skipif(not SATNOGS.exists(), reason="reference board not present")
def test_imports_pretty_printed_board_with_locked_thicknesses():
    """The satnogs board uses the multi-line format and ``locked`` flags throughout."""
    stackup = import_kicad_stackup(SATNOGS)

    assert stackup.copper_count == 6
    assert stackup.total_thickness == pytest.approx(1.5964e-3, rel=1e-9)
    # A locked thickness must be read as its value, not dropped or misparsed.
    assert stackup.layer_by_name("dielectric 1").thickness == pytest.approx(0.1164e-3, rel=1e-9)
    assert stackup.layer_by_name("dielectric 3").thickness == pytest.approx(0.9328e-3, rel=1e-9)


@pytest.mark.skipif(not SATNOGS.exists(), reason="reference board not present")
def test_thin_inner_copper_is_preserved():
    """0.0152 mm inner foil must not be rounded to a nominal 0.5 oz."""
    stackup = import_kicad_stackup(SATNOGS)
    assert stackup.layer_by_name("In1.Cu").thickness == pytest.approx(15.2e-6, rel=1e-9)


@pytest.mark.skipif(not SATNOGS.exists(), reason="reference board not present")
def test_zero_loss_tangent_is_flagged_rather_than_accepted_silently():
    """Every dielectric on this board has loss_tangent 0, which cannot be true.

    Importing that without comment would produce a lossless board and a badly
    optimistic channel prediction, so it must be surfaced.
    """
    stackup = import_kicad_stackup(SATNOGS)
    note = next(n for n in stackup.notes if "loss tangent" in n)
    assert "UNDER-predicted" in note
    assert "dielectric 1" in note


@pytest.mark.skipif(not JETSON.exists(), reason="reference board not present")
def test_silkscreen_and_paste_layers_are_dropped():
    """They carry no electrical meaning and would corrupt the y coordinates."""
    stackup = import_kicad_stackup(JETSON)
    names = [layer.name for layer in stackup.layers]
    assert not any("SilkS" in name or "Paste" in name for name in names)
    assert "F.Mask" in names, "solder mask does load the field and must be kept"


@pytest.mark.skipif(not JETSON.exists(), reason="reference board not present")
def test_enig_finish_is_applied_to_outer_layers_only():
    """copper_finish is one of the few electrically significant fields KiCad stores."""
    stackup = import_kicad_stackup(JETSON)

    assert isinstance(stackup.layer_by_name("F.Cu").conductor, ConductorStack)
    assert isinstance(stackup.layer_by_name("B.Cu").conductor, ConductorStack)
    assert stackup.layer_by_name("In1.Cu").conductor is ANNEALED_COPPER


@pytest.mark.skipif(not JETSON.exists(), reason="reference board not present")
def test_imported_materials_are_causal_and_hit_the_stated_dk():
    """Bare epsilon_r must become a causal model passing through the given value."""
    stackup = import_kicad_stackup(JETSON)
    layer = stackup.layer_by_name("dielectric 2")  # epsilon_r 4.39 in the file

    dk = layer.material.through_thickness.dk(ASSUMED_SPECIFICATION_FREQUENCY)
    assert dk == pytest.approx(4.39, rel=1e-9)
    assert layer.material.through_thickness.is_causal


@pytest.mark.skipif(not JETSON.exists(), reason="reference board not present")
def test_import_records_every_modelling_gap():
    """Silent defaults are how a solver quietly becomes wrong; they must be stated."""
    notes = " ".join(import_kicad_stackup(JETSON).notes)
    assert "isotropic" in notes  # no anisotropy field in KiCad
    assert "roughness" in notes  # no roughness field in KiCad
    assert "records no frequency" in notes  # Dk/Df frequency assumed


@pytest.mark.skipif(not JETSON.exists(), reason="reference board not present")
def test_layers_alternate_metal_and_dielectric():
    """A structural sanity check on the whole import."""
    stackup = import_kicad_stackup(JETSON)
    interior = stackup.layers[1:-1]  # exclude the outer solder masks
    for previous, current in zip(interior, interior[1:]):
        assert previous.is_metal != current.is_metal


def test_missing_stackup_section_explains_how_to_create_one(tmp_path):
    board = tmp_path / "empty.kicad_pcb"
    board.write_text('(kicad_pcb (version 20221018) (generator pcbnew))', encoding="utf-8")

    with pytest.raises(ValueError, match="Board Setup"):
        import_kicad_stackup(board)
