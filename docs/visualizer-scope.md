# Web visualizer — scope

## Why it exists

A field solver produces numbers that are impossible to sanity-check by reading them.
A trace 14 µm too narrow, a solder-mask polygon that fails to close over a trace, a
mesh that never graded toward a conductor corner, a reference-plane current
distribution that came out symmetric when it should not be — every one of these
passes a unit test and is obvious in a picture.

The visualizer is therefore **not a presentation layer bolted on at the end**. It is
the debugging instrument for Phases 2–4, and it grows one panel per phase alongside
the physics it inspects.

Its second job is trust. A solver claiming Simbeor-class accuracy has to show its
working: the mesh it actually used, the fields it actually computed, and the loss
budget broken into terms a user can argue with.

## Architecture

**FastAPI backend + Vite/TypeScript SPA**, chosen deliberately over static report
pages so that geometry and sweeps can be re-solved interactively rather than
regenerated offline.

```
src/fieldsolver/api/
  server.py          FastAPI app, CORS, static hosting of the built SPA
  schemas.py         Pydantic request/response models
  jobs.py            background solve jobs with progress streaming   [Phase 3+]
web/
  index.html
  src/main.ts        panel routing and shared state
  src/api.ts         typed client generated against the schemas
  src/panels/        one module per panel
  src/render/        SVG/canvas drawing primitives
```

Design rules:

- **The API is the contract.** Every panel consumes JSON that the Python side also
  serves to the CLI and to test code. No panel computes physics in TypeScript.
- **Units cross the boundary in SI**, exactly as inside the solver, and are formatted
  for display only at the last moment. The boundary is where unit bugs breed.
- **Warnings are first-class payload.** The importer notes recording missing loss
  tangents, assumed anisotropy and smooth copper travel with the data and are
  rendered prominently, not tucked into a log.
- Long solves run as background jobs with progress streaming; a converged full-wave
  sweep is not an interactive-latency operation and the UI must not pretend it is.

## Panels

### 1. Cross-section and stackup — Phase 1 ✅

Two drawings of the same board, switched by a toggle, because they answer different
questions.

**Cross-section view** — the neighbourhood of the signal layer, which is what governs
impedance: trapezoidal traces with their real etch taper, plating, conformal solder
mask, dielectric regions, reference planes.

- Independent x/y scaling, because a realistic cross-section is ~12:1 wide and
  isotropic scaling makes 35 µm copper invisible
- **Two scale bars and the exaggeration factor stated on the drawing**, since the two
  axes differ. A scaled drawing that hides its scaling is a misleading picture.
- Dimension annotations: trace width at both faces, thickness

**Full-stackup view** — every layer top to bottom at **true relative thickness**,
which is what a fabrication drawing shows and therefore what an imported stackup can
be checked against. The cross-section view deliberately hides most of the board; this
one shows all of it in correct proportion.

- One scale for every layer, never adjusted per layer. On a 1.6 mm board a 10 µm
  solder mask is 0.62% of the total and is drawn at ~4 px — thin, but honest.
  Clamping it to a comfortable minimum would destroy the only property this view
  promises, so the drawing-height control exists instead.
- Vertical axis to scale; **the horizontal axis carries no meaning and says so**
- Labels in outside columns with leader lines, pushed apart to a minimum spacing so
  that adjacent thin layers stay readable
- Click a copper layer to make it the signal layer
- Available as soon as a stackup loads, and retained if a cross-section then fails to
  build — a bad layer choice is precisely when you need to look at the whole board

**Shared** — layer table with absolute `y` coordinates, thickness, material, Dk/Df;
imported-stackup warning notes surfaced at the top; material inspector showing Dk and
Df versus frequency, making visible the dispersion a constant-Dk tool would miss.

### 2. Mesh and convergence — Phase 2

- Triangulation with element-quality shading, so bad elements are visible rather
  than merely counted
- Corner grading around conductors made evident — this is the specific thing that
  buys accuracy at the `r^(-1/3)` field singularity
- Element and DOF counts, worst aspect ratio
- Convergence plots from `fieldsolver.validation`: error versus refinement with the
  fitted order annotated
- **BEM/FEM agreement panel**: the two engines' capacitance side by side with the
  difference called out against the 0.1% target

### 3. Fields and current density — Phase 3

- Potential contours and E-field vectors
- Current-density maps on a log scale, showing skin effect developing with frequency
  and proximity crowding between differential traces
- Return-current distribution in the reference plane — the effect rule-of-thumb
  methods omit entirely, and the most persuasive single image the tool can produce
- Frequency slider driving the field display

### 4. Results dashboard — Phase 4

- Z0, Zdiff, Zodd/Zeven versus frequency
- Full RLGC(f) matrices
- Effective Dk, propagation delay, dispersion, intra-pair skew
- **Loss budget** stacked by term: dielectric, conductor (smooth), roughness — in
  dB/inch, the number a channel budget is actually argued in
- Causality and passivity indicators from `materials.causality`, shown as status
  rather than buried in a test run
- Sweep tables over width/spacing, and target-impedance solving once Phase 5 lands

## Phasing

| Increment | Delivers | Depends on |
| --------- | -------- | ---------- |
| V1 | API skeleton, cross-section + stackup panel | Phase 1 ✅ |
| V2 | Mesh viewer, convergence and BEM/FEM agreement panels | Phase 2 |
| V3 | Field and current-density plots, frequency slider | Phase 3 |
| V4 | Results dashboard, loss budget, sweeps | Phase 4 |
| V5 | Interactive cross-section editing with live re-solve, synthesis | Phase 5 |

Each increment must leave the visualizer working end to end. A panel that renders
placeholder data is worse than an absent panel, because it invites belief.

## Testing

- API: FastAPI `TestClient` against every endpoint, including the failure paths —
  a stackup file with no stackup section, an unknown laminate, a domain narrower
  than the conductors.
- Schemas: round-trip geometry through JSON and confirm polygon areas and
  coordinates survive unchanged, so a serialisation bug cannot silently distort what
  is displayed.
- Rendering: kept thin enough to verify by eye, with the arithmetic that matters
  (coordinate transforms, scale bars) unit-tested in TypeScript.
