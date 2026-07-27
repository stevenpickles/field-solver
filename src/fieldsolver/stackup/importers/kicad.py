"""Import a board stackup from a KiCad ``.kicad_pcb`` file.

KiCad stores the stackup as an s-expression under ``(setup (stackup ...))``. Parsing
it properly rather than with regular expressions is not fussiness -- real files carry
several features that defeat pattern matching:

- **Two formatting styles.** KiCad 6 writes each layer on one line; KiCad 7 and 8
  pretty-print across many lines. Both appear in the wild.
- **Trailing flags inside clauses**, as in ``(thickness 0.1164 locked)``. A pattern
  expecting ``(thickness <number>)`` silently fails or captures the wrong token.
- **``addsublayer`` as a bare atom**, not a nested list. Multi-ply prepreg is written
  as a ``(layer ...)`` whose body contains a loose ``addsublayer`` symbol followed by
  further ``(thickness ...)`` and ``(material ...)`` clauses at the same level. The
  plies must be summed, and a parser that ignores them under-reports the dielectric
  thickness -- which lands directly as an impedance error.

What KiCad does *not* record
----------------------------
Rather more than it records, and each gap is noted in
:attr:`~fieldsolver.stackup.model.Stackup.notes` on the returned object instead of
being silently defaulted:

- **The frequency at which Dk and Df apply.** KiCad stores bare numbers. They are
  interpreted here as applying at :data:`ASSUMED_SPECIFICATION_FREQUENCY` and
  converted to a causal Djordjevic-Sarkar model.
- **Loss tangent** is frequently left at ``0``, as it is on both reference boards.
  A lossless laminate does not exist, so this is flagged: dielectric loss will be
  under-predicted, and above a few GHz that is the dominant term.
- **Anisotropy.** No field exists for it, so materials import as isotropic. Real
  woven-glass laminate has in-plane Dk some 5-15% above through-thickness.
- **Copper roughness.** No field exists. Imported as smooth, which under-predicts
  conductor loss substantially above ~5 GHz.
- **Etch factor.** Traces import as rectangular unless a trapezoid is specified
  later.

The ``copper_finish`` field *is* read, and an ENIG finish is applied to the outer
copper layers, because its effect on loss is large and it is one of the few
electrically significant things KiCad does store.
"""

from __future__ import annotations

import pathlib
from typing import Any, Iterator

from ...materials.anisotropy import UniaxialDielectric
from ...materials.conductor import ANNEALED_COPPER, enig_finish
from ...materials.dielectric import DjordjevicSarkar
from ..model import DielectricLayer, LayerKind, MetalLayer, Stackup

__all__ = ["import_kicad_stackup", "parse_sexpr"]

#: Frequency [Hz] at which KiCad's bare ``epsilon_r``/``loss_tangent`` are taken to
#: apply. KiCad records no frequency; 1 GHz is the usual laminate datasheet point.
ASSUMED_SPECIFICATION_FREQUENCY = 1e9

#: KiCad layer type strings that carry no electrical meaning for a field solve.
_NON_ELECTRICAL_TYPES = frozenset(
    {"Top Silk Screen", "Bottom Silk Screen", "Top Solder Paste", "Bottom Solder Paste"}
)

_DIELECTRIC_KINDS = {
    "core": LayerKind.CORE,
    "prepreg": LayerKind.PREPREG,
    "Top Solder Mask": LayerKind.SOLDER_MASK,
    "Bottom Solder Mask": LayerKind.SOLDER_MASK,
}


# ================================================================================
# S-expression parsing
# ================================================================================


def _tokenize(text: str) -> Iterator[str]:
    """Split an s-expression into parentheses, quoted strings and bare atoms."""
    index, length = 0, len(text)
    while index < length:
        char = text[index]

        if char in "()":
            yield char
            index += 1
        elif char.isspace():
            index += 1
        elif char == '"':
            index += 1
            chunks: list[str] = []
            while index < length:
                if text[index] == "\\" and index + 1 < length:
                    chunks.append(text[index + 1])
                    index += 2
                elif text[index] == '"':
                    index += 1
                    break
                else:
                    chunks.append(text[index])
                    index += 1
            else:
                raise ValueError("unterminated quoted string in s-expression")
            # Mark strings so a quoted "1.5" is never mistaken for a number.
            yield '"' + "".join(chunks)
        else:
            start = index
            while index < length and not text[index].isspace() and text[index] not in '()"':
                index += 1
            yield text[start:index]


def parse_sexpr(text: str) -> list:
    """Parse an s-expression into nested lists.

    Quoted strings are returned as :class:`str`, unquoted numbers as :class:`float`,
    and other bare atoms (``locked``, ``yes``, ``addsublayer``) as :class:`str`.
    Quoted tokens are distinguished internally so that a quoted ``"4.16"`` stays a
    string rather than becoming a number.

    Returns a list of the *top-level* forms, so a single expression comes back
    wrapped in a one-element list.

    Examples
    --------
    >>> forms = parse_sexpr('(layer "F.Cu" (type "copper") (thickness 0.035))')
    >>> forms[0]
    ['layer', 'F.Cu', ['type', 'copper'], ['thickness', 0.035]]

    Trailing flags and bare atoms are preserved rather than discarded:

    >>> parse_sexpr('(thickness 0.1164 locked)')[0]
    ['thickness', 0.1164, 'locked']
    """
    stack: list[list] = [[]]

    for token in _tokenize(text):
        if token == "(":
            stack.append([])
        elif token == ")":
            if len(stack) == 1:
                raise ValueError("unbalanced closing parenthesis in s-expression")
            done = stack.pop()
            stack[-1].append(done)
        elif token.startswith('"'):
            stack[-1].append(token[1:])
        else:
            try:
                stack[-1].append(float(token))
            except ValueError:
                stack[-1].append(token)

    if len(stack) != 1:
        raise ValueError("unbalanced opening parenthesis in s-expression")
    return stack[0]


def _find(node: Any, tag: str) -> Iterator[list]:
    """Yield every sub-list whose head is ``tag``, depth first."""
    if isinstance(node, list):
        if node and node[0] == tag:
            yield node
        for child in node:
            yield from _find(child, tag)


def _clause(node: list, tag: str) -> list | None:
    """First direct child list of ``node`` whose head is ``tag``."""
    for child in node:
        if isinstance(child, list) and child and child[0] == tag:
            return child
    return None


def _value(node: list, tag: str, default: Any = None) -> Any:
    """Value of a direct child clause, ignoring trailing flags such as ``locked``."""
    clause = _clause(node, tag)
    if clause is None or len(clause) < 2:
        return default
    return clause[1]


# ================================================================================
# Stackup extraction
# ================================================================================


def _layer_thickness_mm(layer: list) -> float:
    """Total thickness of a layer in millimetres, summing ``addsublayer`` plies.

    Multi-ply prepreg appears as repeated ``(thickness ...)`` clauses separated by a
    bare ``addsublayer`` atom. Every ply counts toward the dielectric separation, so
    all of them are summed rather than only the first.
    """
    total = 0.0
    for child in layer:
        if isinstance(child, list) and child and child[0] == "thickness" and len(child) > 1:
            value = child[1]
            if isinstance(value, (int, float)):
                total += float(value)
    return total


def _sublayer_count(layer: list) -> int:
    return sum(1 for child in layer if child == "addsublayer")


def import_kicad_stackup(path: str | pathlib.Path, name: str | None = None) -> Stackup:
    """Read the stackup from a ``.kicad_pcb`` file.

    Parameters
    ----------
    path
        Path to the ``.kicad_pcb`` file.
    name
        Name for the resulting stackup; defaults to the file stem.

    Returns
    -------
    A :class:`~fieldsolver.stackup.model.Stackup` with copper and dielectric layers
    top-first. Silkscreen and paste layers are dropped, having no electrical effect.
    Everything KiCad could not tell us is recorded in ``.notes`` -- read them before
    trusting the numbers.

    Raises
    ------
    ValueError
        If the file contains no stackup section. KiCad only writes one once the
        board setup dialog has been used, so a default project genuinely may not
        have one.
    """
    path = pathlib.Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")

    # Slice out the stackup before parsing: these files reach tens of megabytes and
    # parsing the whole board to read twenty layers is pure waste.
    start = text.find("(stackup")
    if start < 0:
        raise ValueError(
            f"{path.name} contains no (stackup ...) section. KiCad writes one only "
            f"after the Board Setup > Physical Stackup dialog has been used; set the "
            f"stackup there and re-save."
        )
    end = _matching_paren(text, start)
    parsed = parse_sexpr(text[start:end])
    stackup_node = parsed[0]

    layers: list[MetalLayer | DielectricLayer] = []
    notes: list[str] = []
    lossless: list[str] = []
    missing_dk: list[str] = []

    finish = _value(stackup_node, "copper_finish")
    plating = enig_finish() if isinstance(finish, str) and "ENIG" in finish.upper() else None

    layer_nodes = [child for child in stackup_node if isinstance(child, list) and child and child[0] == "layer"]

    for node in layer_nodes:
        layer_name = node[1] if len(node) > 1 and isinstance(node[1], str) else "?"
        layer_type = _value(node, "type", "")

        if layer_type in _NON_ELECTRICAL_TYPES:
            continue

        thickness_mm = _layer_thickness_mm(node)
        if thickness_mm <= 0.0:
            notes.append(f"{layer_name}: no thickness given, layer skipped")
            continue
        thickness = thickness_mm * 1e-3

        if layer_type == "copper":
            is_outer = layer_name in ("F.Cu", "B.Cu")
            layers.append(
                MetalLayer(
                    name=layer_name,
                    thickness=thickness,
                    conductor=plating if (plating is not None and is_outer) else ANNEALED_COPPER,
                )
            )
            continue

        epsilon_r = _value(node, "epsilon_r")
        loss_tangent = _value(node, "loss_tangent")

        if not isinstance(epsilon_r, (int, float)) or epsilon_r < 1.0:
            missing_dk.append(layer_name)
            epsilon_r = 4.3 if layer_type in ("core", "prepreg") else 3.5

        if not isinstance(loss_tangent, (int, float)) or loss_tangent <= 0.0:
            lossless.append(layer_name)
            loss_tangent = 0.0

        material = DjordjevicSarkar.from_dk_df(
            dk=float(epsilon_r),
            df=float(loss_tangent),
            f_hz=ASSUMED_SPECIFICATION_FREQUENCY,
        )

        plies = _sublayer_count(node)
        display_name = layer_name
        if plies:
            notes.append(
                f"{layer_name}: {plies + 1} plies summed to {thickness_mm:.4f} mm"
            )

        layers.append(
            DielectricLayer(
                name=display_name,
                thickness=thickness,
                material=UniaxialDielectric.isotropic(material),
                kind=_DIELECTRIC_KINDS.get(layer_type, LayerKind.OTHER),
            )
        )

    if not layers:
        raise ValueError(f"{path.name} has a stackup section but no usable layers in it")

    # Record what KiCad could not supply, most consequential first.
    if lossless:
        notes.append(
            f"loss tangent absent or zero on {len(lossless)} layer(s) "
            f"({', '.join(lossless)}); dielectric loss will be UNDER-predicted, and "
            f"above a few GHz it is usually the dominant term"
        )
    if missing_dk:
        notes.append(
            f"no epsilon_r on {len(missing_dk)} layer(s) ({', '.join(missing_dk)}); "
            f"a generic default was substituted"
        )
    notes.append(
        f"Dk/Df interpreted as specified at "
        f"{ASSUMED_SPECIFICATION_FREQUENCY / 1e9:g} GHz and converted to a causal "
        f"Djordjevic-Sarkar model; KiCad records no frequency"
    )
    notes.append(
        "materials imported as isotropic; KiCad has no anisotropy field, but real "
        "woven-glass laminate has in-plane Dk some 5-15% above through-thickness"
    )
    notes.append(
        "copper imported as smooth; KiCad has no roughness field, and roughness "
        "dominates conductor loss above ~5 GHz"
    )
    if plating is not None:
        notes.append(f"copper_finish {finish!r}: ENIG plating applied to outer layers")

    return Stackup(
        layers=tuple(layers),
        name=name if name is not None else path.stem,
        notes=tuple(notes),
    )


def _matching_paren(text: str, start: int) -> int:
    """Index just past the parenthesis matching the one at ``start``.

    Quote-aware, so a parenthesis inside a layer name cannot unbalance the scan.
    """
    depth = 0
    index = start
    in_string = False
    while index < len(text):
        char = text[index]
        if in_string:
            if char == "\\":
                index += 1
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index + 1
        index += 1
    raise ValueError("unbalanced parentheses while locating the stackup section")
