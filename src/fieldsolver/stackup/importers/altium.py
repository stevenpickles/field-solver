"""Import a board stackup from an Altium Designer ``.PcbDoc`` file.

``.PcbDoc`` is an OLE2 compound document, but the stackup itself is stored as plain
ASCII ``|KEY=VALUE|`` records inside the ``Board6/Data`` stream, so it can be read
reliably without reverse-engineering any binary layout.

The records are keyed by **slot number** using Altium's fixed layer numbering: slot 1
is the top copper, slot 32 the bottom copper, and slots 2-31 are Mid-Layer 1 to 30.
Each slot carries the copper thickness plus a description of the dielectric
*beneath* it.

The trap: every slot exists whether or not it is used
-----------------------------------------------------
An Altium file always contains all 32 slots. Unused ones are populated with
placeholder defaults -- typically ``12.6mil`` of ``FR-4`` at Dk 4.8 -- which look
entirely like real layers. The reference board here declares four copper layers and
carries 28 such decoys.

The used layers are identified by the ``PREV``/``NEXT`` fields, which form a linked
list through the stack in physical order. This importer walks that list from slot 1
and ignores everything not reachable, so the placeholders cannot leak in. Importing
by slot order instead would produce a 32-layer board 400 mil thick.

Two further details follow from the layout:

- The **last** copper layer in the chain still has a ``DIELHEIGHT``, but there is no
  dielectric below the bottom copper. That value is a leftover default and is
  discarded.
- Solder resist is not a slot at all. It lives in the separate ``TOPHEIGHT``,
  ``TOPCONST``, ``TOPMATERIAL`` and ``TOPTYPE`` keys (and their ``BOTTOM``
  counterparts), and is added at both faces when the type marks it as surface
  material.

What Altium does not record here
--------------------------------
The ``Board6`` stackup fields carry no **loss tangent** -- only ``DIELCONST``. Every
imported dielectric is therefore lossless unless overridden, which is flagged in
:attr:`~fieldsolver.stackup.model.Stackup.notes`. Roughness, anisotropy and etch
factor are likewise absent, exactly as for the KiCad importer.
"""

from __future__ import annotations

import pathlib
import re
from typing import Any

from ...materials.anisotropy import UniaxialDielectric
from ...materials.conductor import ANNEALED_COPPER
from ...materials.dielectric import DjordjevicSarkar
from ..model import DielectricLayer, LayerKind, MetalLayer, Stackup

__all__ = ["import_altium_stackup", "parse_altium_length", "parse_altium_records"]

#: Frequency [Hz] at which Altium's bare ``DIELCONST`` is taken to apply.
ASSUMED_SPECIFICATION_FREQUENCY = 1e9

#: Altium's ``TDielectricType`` enumeration.
_DIELECTRIC_TYPES = {
    0: None,  # no dielectric / unused slot
    1: LayerKind.CORE,
    2: LayerKind.PREPREG,
    3: LayerKind.SOLDER_MASK,  # "surface material"
}

#: Altium's fixed copper slot numbering: 1 = top, 32 = bottom, 2-31 = mid layers.
_FIRST_COPPER_SLOT = 1
_LAST_COPPER_SLOT = 32

_LENGTH_UNITS = {
    "mil": 25.4e-6,
    "mm": 1e-3,
    "cm": 1e-2,
    "in": 25.4e-3,
    "um": 1e-6,
    "nm": 1e-9,
    "": 25.4e-6,  # bare numbers are mils, Altium's native display unit
}


def parse_altium_length(text: str) -> float:
    """Parse an Altium length string such as ``"4.55mil"`` or ``"0.035mm"`` into metres.

    A bare number is interpreted as mils, Altium's default display unit.

    Examples
    --------
    >>> round(parse_altium_length("1.5mil") * 1e6, 4)
    38.1
    >>> round(parse_altium_length("0.035mm") * 1e6, 4)
    35.0
    """
    cleaned = text.strip().lower()
    match = re.fullmatch(r"([+-]?[0-9]*\.?[0-9]+(?:e[+-]?[0-9]+)?)\s*([a-z]*)", cleaned)
    if not match:
        raise ValueError(f"cannot parse Altium length {text!r}")

    value, unit = match.groups()
    if unit not in _LENGTH_UNITS:
        raise ValueError(
            f"unknown unit {unit!r} in Altium length {text!r}; "
            f"expected one of {sorted(u for u in _LENGTH_UNITS if u)}"
        )
    return float(value) * _LENGTH_UNITS[unit]


def parse_altium_records(blob: bytes) -> dict[str, str]:
    """Extract ``|KEY=VALUE|`` records from an Altium binary stream.

    Values are stripped of stray carriage returns, which Altium leaves embedded in
    some material names.
    """
    text = blob.decode("latin-1")
    return {
        key: value.strip()
        for key, value in re.findall(r"\|([A-Z0-9_]+?)=([^|]*)", text)
    }


def _number(records: dict[str, str], key: str, default: float | None = None) -> float | None:
    raw = records.get(key)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _walk_copper_slots(records: dict[str, str]) -> list[int]:
    """Follow the PREV/NEXT linked list from slot 1, returning used slots in order.

    Guards against a malformed chain: a cycle, or a link outside the copper slot
    range, terminates the walk rather than looping forever.
    """
    order: list[int] = []
    seen: set[int] = set()
    slot = _FIRST_COPPER_SLOT

    while _FIRST_COPPER_SLOT <= slot <= _LAST_COPPER_SLOT and slot not in seen:
        if f"LAYER{slot}NAME" not in records:
            break
        order.append(slot)
        seen.add(slot)
        following = _number(records, f"LAYER{slot}NEXT", 0.0)
        slot = int(following or 0)

    return order


def import_altium_stackup(path: str | pathlib.Path, name: str | None = None) -> Stackup:
    """Read the stackup from an Altium ``.PcbDoc`` file.

    Parameters
    ----------
    path
        Path to the ``.PcbDoc``.
    name
        Name for the resulting stackup; defaults to the file stem.

    Returns
    -------
    A :class:`~fieldsolver.stackup.model.Stackup`, top layer first, containing only
    the copper layers actually present in the design. Read ``.notes`` before
    trusting the numbers -- in particular Altium supplies no loss tangent here.

    Raises
    ------
    ImportError
        If ``olefile`` is not installed. It is an optional dependency, needed only
        for Altium import.
    ValueError
        If the file is not an OLE document or carries no recognisable stackup.
    """
    try:
        import olefile
    except ImportError as exc:  # pragma: no cover - exercised only without the dep
        raise ImportError(
            "reading Altium .PcbDoc files needs the 'olefile' package; "
            "install it with: pip install olefile"
        ) from exc

    path = pathlib.Path(path)
    if not olefile.isOleFile(str(path)):
        raise ValueError(
            f"{path.name} is not an OLE compound document, so it is not a "
            f"readable .PcbDoc. Altium's ASCII .PcbDoc export is a different "
            f"format and is not supported."
        )

    with olefile.OleFileIO(str(path)) as document:
        if not document.exists("Board6/Data"):
            raise ValueError(
                f"{path.name} has no Board6/Data stream, so it carries no stackup. "
                f"It may be a very old or a damaged file."
            )
        records = parse_altium_records(document.openstream("Board6/Data").read())

    slots = _walk_copper_slots(records)
    if not slots:
        raise ValueError(
            f"{path.name} contains no linked copper layers; the stackup could not "
            f"be reconstructed"
        )

    layers: list[MetalLayer | DielectricLayer] = []
    notes: list[str] = []
    lossless: list[str] = []
    used_names: set[str] = set()

    def unique(candidate: str) -> str:
        """Disambiguate repeated layer names.

        Altium names both solder-resist faces "Solder Resist" and reuses the same
        material across several plies. Stackup requires unique names because they
        index vertical position, so collisions are suffixed rather than allowed to
        overwrite one another.
        """
        name = candidate
        index = 2
        while name in used_names:
            name = f"{candidate} #{index}"
            index += 1
        used_names.add(name)
        return name

    def make_dielectric(
        layer_name: str, thickness: float, dk: float, kind: LayerKind
    ) -> DielectricLayer:
        layer_name = unique(layer_name)
        lossless.append(layer_name)
        return DielectricLayer(
            name=layer_name,
            thickness=thickness,
            material=UniaxialDielectric.isotropic(
                DjordjevicSarkar.from_dk_df(
                    dk=dk, df=0.0, f_hz=ASSUMED_SPECIFICATION_FREQUENCY
                )
            ),
            kind=kind,
        )

    # Top surface material, stored outside the slot list.
    top_type = int(_number(records, "TOPTYPE", 0.0) or 0)
    if _DIELECTRIC_TYPES.get(top_type) is LayerKind.SOLDER_MASK and "TOPHEIGHT" in records:
        thickness = parse_altium_length(records["TOPHEIGHT"])
        if thickness > 0.0:
            layers.append(
                make_dielectric(
                    f"Top {records.get('TOPMATERIAL', 'Solder Resist').strip() or 'Solder Resist'}",
                    thickness,
                    _number(records, "TOPCONST", 3.5) or 3.5,
                    LayerKind.SOLDER_MASK,
                )
            )

    for position, slot in enumerate(slots):
        is_last = position == len(slots) - 1
        layer_name = records.get(f"LAYER{slot}NAME", f"Layer{slot}").strip()

        copper = records.get(f"LAYER{slot}COPTHICK")
        if copper:
            thickness = parse_altium_length(copper)
            if thickness > 0.0:
                layers.append(
                    MetalLayer(
                        name=unique(layer_name),
                        thickness=thickness,
                        conductor=ANNEALED_COPPER,
                    )
                )

        # The bottom copper's DIELHEIGHT is a leftover placeholder: nothing lies
        # beneath it.
        if is_last:
            continue

        height = records.get(f"LAYER{slot}DIELHEIGHT")
        kind = _DIELECTRIC_TYPES.get(int(_number(records, f"LAYER{slot}DIELTYPE", 0.0) or 0))
        if not height or kind is None:
            continue
        thickness = parse_altium_length(height)
        if thickness <= 0.0:
            continue

        material_name = records.get(f"LAYER{slot}DIELMATERIAL", "").strip() or "dielectric"
        below_name = records.get(f"LAYER{slots[position + 1]}NAME", "next").strip()
        layers.append(
            make_dielectric(
                f"{layer_name}/{below_name} {material_name}",
                thickness,
                _number(records, f"LAYER{slot}DIELCONST", 4.3) or 4.3,
                kind,
            )
        )

    bottom_type = int(_number(records, "BOTTOMTYPE", 0.0) or 0)
    if (
        _DIELECTRIC_TYPES.get(bottom_type) is LayerKind.SOLDER_MASK
        and "BOTTOMHEIGHT" in records
    ):
        thickness = parse_altium_length(records["BOTTOMHEIGHT"])
        if thickness > 0.0:
            layers.append(
                make_dielectric(
                    f"Bottom {records.get('BOTTOMMATERIAL', 'Solder Resist').strip() or 'Solder Resist'}",
                    thickness,
                    _number(records, "BOTTOMCONST", 3.5) or 3.5,
                    LayerKind.SOLDER_MASK,
                )
            )

    if not layers:
        raise ValueError(f"{path.name} yielded no usable layers")

    skipped = _LAST_COPPER_SLOT - len(slots)
    notes.append(
        f"{len(slots)} copper layer(s) reached via the PREV/NEXT chain; "
        f"{skipped} unused Altium slot(s) with placeholder defaults were ignored"
    )
    if lossless:
        notes.append(
            f"Altium's Board6 stackup stores no loss tangent, so all "
            f"{len(lossless)} dielectric(s) imported as LOSSLESS; dielectric loss "
            f"will be absent entirely. Set it explicitly before trusting any "
            f"loss or insertion-loss result."
        )
    notes.append(
        f"DIELCONST interpreted as specified at "
        f"{ASSUMED_SPECIFICATION_FREQUENCY / 1e9:g} GHz; Altium records no frequency"
    )
    notes.append(
        "materials imported as isotropic and copper as smooth; Altium's stackup "
        "fields carry neither anisotropy nor roughness"
    )

    return Stackup(
        layers=tuple(layers),
        name=name if name is not None else path.stem,
        notes=tuple(notes),
    )
