"""HTTP API serving the solver to the web visualizer.

The API is the **contract** between Python and the browser: no panel computes physics
in TypeScript, and every quantity crosses the boundary in SI units, formatted for
display only at the last moment. See ``docs/visualizer-scope.md``.

FastAPI is an optional dependency, so this package imports lazily -- a user of the
Python API alone should not need it installed.
"""

__all__ = ["create_app"]


def __getattr__(name: str):
    if name == "create_app":
        from .server import create_app

        return create_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
