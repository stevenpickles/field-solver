# fieldsolver

A first-principles field solver for PCB controlled-impedance extraction.

Computes transmission-line parameters — characteristic impedance, broadband RLGC,
propagation constant, loss budget, skew, crosstalk — by solving Maxwell's equations
on the actual cross-section geometry, rather than evaluating curve-fitted closed-form
approximations (IPC-2141, Wadell, Hammerstad–Jensen synthesis).

## Why

The standard closed-form impedance formulas are fitted to zero-thickness rectangular
traces in a homogeneous, lossless, isotropic dielectric. On a real board every one of
those assumptions is false:

- traces are **trapezoidal** (etch factor), and plated on outer layers
- copper is **rough**, and roughness dominates loss above ~5 GHz
- laminate Dk depends on **resin content** and is **uniaxially anisotropic**
  (woven glass)
- solder mask loads the fields of a microstrip
- return current **crowds** in the reference plane under a differential pair

Each of these moves Z0 by 1–5%, and moves insertion loss by considerably more.

## Status

Under construction. See `docs/` for the theory notes backing each solver.

| Phase | Scope | State |
| ----- | ----- | ----- |
| 0 | Units, analytic reference solutions, convergence harness | **done** |
| 1 | Causal material models, stackup, KiCad/Altium import | **done** |
| 2 | Quasi-static capacitance: FEM + BEM, cross-validated | **done** |
| 3 | Frequency-dependent R(f), L(f) via 2D eddy-current solve | next |
| 4 | Full-wave 2D vector-FEM modal solver | |
| 5 | Synthesis, CLI, web frontend, reports | |
| 6 | 3D full-wave for vias and discontinuities | |
| 7 | Material identification from measured S-parameters | |

A **web visualizer** runs as a cross-cutting track rather than a single phase: one
panel per phase, each serving as the debugging instrument for the physics it
inspects. FastAPI backend plus a Vite/TypeScript SPA. See
[docs/visualizer-scope.md](docs/visualizer-scope.md).

| Increment | Delivers | State |
| --------- | -------- | ----- |
| V1 | Cross-section viewer + full-stackup elevation at true relative thickness | **done** |
| V2 | Mesh, convergence, BEM/FEM agreement | |
| V3 | Fields and current density | |
| V4 | Results dashboard and loss budget | |
| V5 | Interactive editing with live re-solve | |

## Design rules

1. **Two independent engines for every quantity.** Capacitance is computed by both a
   boundary-element and a finite-element solver; they must agree to <0.1%.
2. **Validation is a deliverable.** Every physics change lands with an analytic or
   published benchmark. The coaxial line is the workhorse — it has exact closed-form
   C, L and Z0, *and* an exact Bessel-function solution for R(f) and L_int(f) across
   the entire DC-to-skin-effect transition.
3. **Causality is checked, not assumed.** Every frequency-dependent material model
   passes a Kramers–Kronig consistency test.
4. **No fitted formulas in the physics path.** Closed forms appear only as synthesis
   seeds and as test oracles.

## Development

```
python -m pip install -e ".[dev]"
pytest
```

The suite is organised by what each test is able to prove, which is not the same as
what it covers:

| Suite | Asks |
| ----- | ---- |
| `tests/analytic` | Does it match a closed form that is *exact*? Coax, two-wire, zero-thickness stripline. |
| `tests/convergence` | Does it converge, at the right rate, and is the domain big enough? Also cross-validates the two engines at their extrapolated limits. |
| `tests/published` | Does it land where the published fits land — and by how much do those fits disagree with the exact answer, and with each other? |
| `tests/regression` | Is it the *same* as last time? Recorded outputs, not verified ones. |

Everything else sits alongside the module it tests. The slower physics runs are marked
`slow`; `pytest -m "not slow"` skips them.

Regenerate the regression corpus with `python -m tests.regression.golden`, and read the
diff before committing it.

### Running the visualizer

Two processes. The API:

```
python -m uvicorn fieldsolver.api.server:app --reload
```

and the frontend, which proxies `/api` to it:

```
cd web
npm install
npm run dev          # http://localhost:5173
```

For a single-process deployment, build the frontend first and the backend will serve
it from `web/dist` at `/`:

```
cd web && npm run build
python -m uvicorn fieldsolver.api.server:app
```

Frontend checks:

```
cd web
npm run typecheck
npm test             # vitest, including renderer tests against a real DOM
```

## License

GPL-3.0-or-later.
