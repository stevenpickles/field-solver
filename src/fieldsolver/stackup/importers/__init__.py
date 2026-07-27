"""Stackup importers for CAD formats.

The Altium importer needs the optional ``olefile`` dependency, so it is imported
lazily -- KiCad-only users should not need it installed.
"""

from .kicad import import_kicad_stackup, parse_sexpr

__all__ = ["import_altium_stackup", "import_kicad_stackup", "parse_sexpr"]


def __getattr__(name: str):
    if name == "import_altium_stackup":
        from .altium import import_altium_stackup

        return import_altium_stackup
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
