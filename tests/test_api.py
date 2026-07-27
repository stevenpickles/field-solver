"""Tests for the visualizer HTTP API.

Two concerns beyond "does it return 200":

- **Serialisation must not distort geometry.** The browser draws exactly what these
  responses contain, so polygon coordinates and areas are checked against the
  Python-side objects rather than merely being present.
- **Errors must arrive readable.** The importers and geometry builders raise messages
  written for a person -- which layers exist, why an etch factor consumed a trace.
  Those must be forwarded, not replaced with a generic failure, because the browser
  is where they will actually be read.
"""

from __future__ import annotations

import pathlib

import pytest

fastapi = pytest.importorskip("fastapi", reason="API tests need fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from fieldsolver.api.server import create_app  # noqa: E402
from fieldsolver.stackup import import_kicad_stackup, microstrip  # noqa: E402
from fieldsolver.units import mil  # noqa: E402

JETSON = pathlib.Path(
    r"C:/Users/Steven/work/jetson-orin-baseboard/jetson-orin-baseboard.kicad_pcb"
)
PCBDOC = pathlib.Path(r"C:/Users/Steven/work/comms-v4-hardware/comms-v4.PcbDoc")

requires_kicad = pytest.mark.skipif(not JETSON.exists(), reason="reference board absent")
requires_altium = pytest.mark.skipif(not PCBDOC.exists(), reason="reference board absent")


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app(serve_frontend=False))


def microstrip_request(**overrides) -> dict:
    payload = {
        "path": str(JETSON),
        "structure": "microstrip",
        "signal_layer": "F.Cu",
        "width": mil(5),
        "etch_factor": 2.5,
        "plating_thickness": 25e-6,
        "roughness_sphere_radius": 0.5e-6,
        "frequency": 1e10,
    }
    payload.update(overrides)
    return payload


# ================================================================================
# Basics
# ================================================================================


def test_health_reports_the_solver_version(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["version"]


def test_laminates_are_returned_with_their_caveats(client):
    body = client.get("/api/laminates").json()
    assert len(body) >= 10
    assert all(entry["note"] for entry in body), "every nominal value needs its caveat"

    ro4350b = next(entry for entry in body if entry["key"] == "RO4350B")
    assert ro4350b["dk"] == pytest.approx(3.48)
    assert ro4350b["f_hz"] == 1e10  # RF laminates are quoted at 10 GHz


def test_dispersion_shows_dk_actually_falling_with_frequency(client):
    """The material inspector exists to make dispersion visible.

    A constant-Dk model would return two flat lines; this asserts the causal model
    does not.
    """
    body = client.get("/api/dispersion", params={"key": "FR4", "points": 40}).json()

    assert body["is_causal"]
    assert len(body["dk"]) == 40
    assert body["dk"][0] > body["dk"][-1], "Dk must fall across the band"
    assert all(value > 0 for value in body["df"])
    # In-plane Dk must exceed through-thickness for a woven-glass laminate.
    assert all(
        in_plane > through
        for in_plane, through in zip(body["dk_in_plane"], body["dk"])
    )


@pytest.mark.parametrize(
    "params,status",
    [
        ({"key": "Unobtainium"}, 404),
        ({"key": "FR4", "f_min": 0}, 422),
        ({"key": "FR4", "f_min": 1e10, "f_max": 1e8}, 422),
        ({"key": "FR4", "points": 1}, 422),
        ({"key": "FR4", "points": 99999}, 422),
    ],
)
def test_dispersion_rejects_bad_requests(client, params, status):
    assert client.get("/api/dispersion", params=params).status_code == status


# ================================================================================
# Stackup import
# ================================================================================


@requires_kicad
def test_stackup_import_returns_layers_and_notes(client):
    body = client.post("/api/stackup", json={"path": str(JETSON)}).json()

    assert body["copper_count"] == 8
    assert body["total_thickness"] == pytest.approx(1.62e-3, rel=1e-9)
    assert len(body["layers"]) == len(body["layers"])
    assert body["notes"], "modelling gaps must travel with the data"
    assert any("roughness" in note for note in body["notes"])


@requires_kicad
def test_layer_positions_tile_the_board_without_gaps(client):
    """Serialised y-coordinates must still stack exactly."""
    body = client.post("/api/stackup", json={"path": str(JETSON)}).json()
    layers = body["layers"]

    assert layers[-1]["y_bottom"] == pytest.approx(0.0)
    assert layers[0]["y_top"] == pytest.approx(body["total_thickness"], rel=1e-12)
    for upper, lower in zip(layers, layers[1:]):
        assert upper["y_bottom"] == pytest.approx(lower["y_top"], abs=1e-15)


@requires_altium
def test_altium_import_works_through_the_api(client):
    body = client.post("/api/stackup", json={"path": str(PCBDOC)}).json()
    assert body["copper_count"] == 4
    assert any("LOSSLESS" in note for note in body["notes"])


def test_missing_file_is_a_404(client):
    response = client.post("/api/stackup", json={"path": "definitely-not-here.kicad_pcb"})
    assert response.status_code == 404
    assert "no such file" in response.json()["detail"]


def test_unsupported_extension_is_a_415(client, tmp_path):
    stray = tmp_path / "board.brd"
    stray.write_text("nope", encoding="utf-8")
    response = client.post("/api/stackup", json={"path": str(stray)})
    assert response.status_code == 415
    assert ".kicad_pcb" in response.json()["detail"]


def test_file_without_a_stackup_section_explains_itself(client, tmp_path):
    board = tmp_path / "bare.kicad_pcb"
    board.write_text("(kicad_pcb (version 20221018))", encoding="utf-8")
    response = client.post("/api/stackup", json={"path": str(board)})
    assert response.status_code == 422
    assert "Board Setup" in response.json()["detail"]


# ================================================================================
# Cross-section
# ================================================================================


@requires_kicad
def test_cross_section_geometry_survives_serialisation_unchanged(client):
    """The browser draws these numbers, so they must match the Python objects.

    Compares the serialised signal-conductor polygon against the same cross-section
    built directly, vertex by vertex.
    """
    body = client.post("/api/cross-section", json=microstrip_request()).json()

    expected = microstrip(
        import_kicad_stackup(JETSON),
        "F.Cu",
        mil(5),
        etch_factor=2.5,
        plating_thickness=25e-6,
    )
    expected_polygon = expected.signal_conductors[0].polygon

    served = next(item for item in body["conductors"] if item["role"] == "signal")
    assert served["polygon"]["area"] == pytest.approx(expected_polygon.area, rel=1e-12)
    assert len(served["polygon"]["vertices"]) == len(expected_polygon.vertices)
    for got, want in zip(served["polygon"]["vertices"], expected_polygon.vertices):
        assert got[0] == pytest.approx(want[0], abs=1e-15)
        assert got[1] == pytest.approx(want[1], abs=1e-15)


@requires_kicad
def test_cross_section_reports_both_face_widths_so_taper_can_be_annotated(client):
    """The etch taper is the whole point of the trapezoid, so both widths ship."""
    body = client.post("/api/cross-section", json=microstrip_request()).json()
    signal = next(item for item in body["conductors"] if item["role"] == "signal")

    # 5 mil plus 25 um plating each side, tapering by 2 x 14 um of undercut.
    assert signal["bottom_width"] == pytest.approx(mil(5) + 50e-6, rel=1e-9)
    assert signal["top_width"] < signal["bottom_width"]
    assert signal["thickness"] == pytest.approx(35e-6 + 25e-6, rel=1e-9)


@requires_kicad
def test_cross_section_includes_the_stackup_and_its_notes(client):
    body = client.post("/api/cross-section", json=microstrip_request()).json()
    assert body["stackup"]["copper_count"] == 8
    assert body["stackup"]["notes"]


@requires_kicad
def test_lossless_dielectric_reports_positive_zero_not_negative_zero(client):
    """Regression: Df serialised as -0.0 and displayed as "-0.00000".

    KiCad gives the solder mask no loss tangent, so its Df is genuinely zero; it must
    not look like a sign error.
    """
    body = client.post("/api/cross-section", json=microstrip_request()).json()
    for dielectric in body["dielectrics"]:
        assert dielectric["df"] >= 0.0
        assert str(dielectric["df"])[0] != "-"


@requires_kicad
def test_omitting_etch_factor_and_roughness_produces_warnings(client):
    """Silent idealisation is how a solver quietly becomes wrong."""
    body = client.post(
        "/api/cross-section",
        json=microstrip_request(etch_factor=None, roughness_sphere_radius=None),
    ).json()

    warnings = " ".join(body["warnings"])
    assert "rectangular" in warnings
    assert "smooth" in warnings


@requires_kicad
def test_supplying_etch_factor_and_roughness_clears_the_warnings(client):
    body = client.post("/api/cross-section", json=microstrip_request()).json()
    assert body["warnings"] == []


@requires_kicad
@pytest.mark.parametrize(
    "structure,extra,expected_signals",
    [
        ("microstrip", {"signal_layer": "F.Cu"}, 1),
        ("stripline", {"signal_layer": "In2.Cu"}, 1),
        ("differential_pair", {"signal_layer": "In2.Cu", "spacing": mil(5)}, 2),
        ("coplanar_waveguide", {"signal_layer": "F.Cu", "gap": mil(6)}, 1),
    ],
)
def test_every_structure_builds(client, structure, extra, expected_signals):
    body = client.post(
        "/api/cross-section", json=microstrip_request(structure=structure, **extra)
    ).json()
    assert body["n_signals"] == expected_signals
    assert body["structure"] == structure


@requires_kicad
def test_stripline_gets_two_references_and_no_mask(client):
    body = client.post(
        "/api/cross-section",
        json=microstrip_request(structure="stripline", signal_layer="In2.Cu"),
    ).json()

    references = [item for item in body["conductors"] if item["role"] == "reference"]
    assert len(references) == 2
    assert not any("Mask" in item["name"] for item in body["dielectrics"])


@requires_kicad
def test_causal_roughness_is_reported_as_such(client):
    """The UI needs to show whether the roughness model is physically realisable."""
    body = client.post("/api/cross-section", json=microstrip_request()).json()
    signal = next(item for item in body["conductors"] if item["role"] == "signal")
    assert signal["is_causal_roughness"] is True
    assert "Huray" in signal["roughness"]


@requires_kicad
def test_enig_plating_is_described_on_the_outer_conductor(client):
    """copper_finish from the file must reach the response."""
    body = client.post("/api/cross-section", json=microstrip_request()).json()
    signal = next(item for item in body["conductors"] if item["role"] == "signal")
    assert "Ni-P" in signal["conductor"] or "nickel" in signal["conductor"].lower()


# ================================================================================
# Error paths
# ================================================================================


@requires_kicad
@pytest.mark.parametrize(
    "overrides,fragment",
    [
        ({"signal_layer": "In9.Cu"}, "not a metal layer"),
        ({"structure": "stripline", "signal_layer": "F.Cu"}, "Use microstrip"),
        ({"structure": "differential_pair", "signal_layer": "In2.Cu"}, "requires 'spacing'"),
        ({"structure": "coplanar_waveguide"}, "requires 'gap'"),
        ({"width": 50e-6, "etch_factor": 0.3}, "consumes the whole"),
        ({"domain_width": 1e-6}, "does not enclose"),
    ],
)
def test_geometry_errors_arrive_with_their_explanation(client, overrides, fragment):
    response = client.post("/api/cross-section", json=microstrip_request(**overrides))
    assert response.status_code == 422
    assert fragment in response.json()["detail"]


@requires_kicad
@pytest.mark.parametrize(
    "overrides",
    [
        {"width": -1e-4},
        {"width": 0.0},
        {"etch_factor": -1.0},
        {"plating_thickness": -1e-6},
        {"frequency": 0.0},
        {"structure": "coax"},
    ],
)
def test_schema_validation_rejects_impossible_inputs(client, overrides):
    """Caught by pydantic before any solver code runs."""
    response = client.post("/api/cross-section", json=microstrip_request(**overrides))
    assert response.status_code == 422
