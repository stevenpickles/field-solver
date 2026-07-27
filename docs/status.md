# Status — 2026-07-26

Living handoff note. Update it rather than adding a dated sibling.

## Where the project is

| Phase | Scope | State |
| ----- | ----- | ----- |
| 0 | Units, analytic oracles, convergence harness | done |
| 1 | Causal material models, stackup, KiCad/Altium import | done |
| 2 | Quasi-static capacitance: FEM + BEM, cross-validated | **done, and now backed by its acceptance criteria** |
| 3 | Frequency-dependent R(f), L(f) via 2D eddy-current solve | **in progress — 2 tests failing** |
| 4-8 | Full-wave modal, synthesis/CLI/web, 3D vias, material ID, Rust | not started |

Visualizer V1 done; V2-V5 not started.

**Suite state:** `526 passed` across `tests` + `src` with `tests/test_eddy_current.py`
excluded (15 min, slow tests included). The eddy suite is `2 failed, 19 passed`
(1h51m) — details below.

---

## What closed today

Phase 2 was marked done but three of its acceptance criteria had never actually been
tested. All three are now closed, and closing the first one turned up a real bug.

### The open-boundary truncation — was a live 10% error

The `microstrip` and `coplanar_waveguide` presets never declared an air region. The
finite-element domain therefore ended at the top of the solder mask, and its natural
(Neumann) boundary acted as a magnetic lid a few tens of microns above the copper.

| air above / substrate height | C [pF/m] | error |
| --- | --- | --- |
| **0 — what the presets did** | 68.64 | **−10.2%** |
| 4 | 76.24 | −0.25% |
| 8 | 76.39 | −0.06% |
| 16 | 76.41 | −0.02% |

Roughly 5% on impedance, in the optimistic direction, on the most common structure on
any board — and it passed every test in the suite at the time.

Fixed by `DEFAULT_AIR_FACTOR = 8.0` in `stackup/presets.py`, with `air_height` exposed
on the open-structure presets and zero refused outright.

Two things fell out of it that are worth carrying forward:

- **The vacuum solve is 3-4× more sensitive to the lid than the filled solve.**
  `L = µ₀ε₀C₀⁻¹` comes from a second solve with every permittivity set to 1, which
  removes the substrate that was holding the field down. Going 4h → 8h moves `C` by
  0.19% and `C₀` by 0.69%. Any future change to `DEFAULT_AIR_FACTOR` must be justified
  against `C₀`, not `C` — otherwise it biases `L` high and takes `Z0` and `eps_eff`
  with it. `tests/convergence/test_truncation.py` checks both.
- **Etched gaps beside an *outer*-layer trace were being filled with prepreg**, by a
  helper written for buried layers. Nothing presses against an outer layer from above;
  the gap is solder mask as far as the mask drapes, then free space.

### Published benchmarks

`tests/published/formulas.py` carries IPC-2141A microstrip and stripline plus
Hammerstad (1975) microstrip, each with its validity window enforced — out-of-range
input is refused rather than extrapolated. The provenance docstring states plainly
that the printed sources were not to hand and lists what to re-verify.

Headline result, and Phase 2's acceptance criterion on a PCB-shaped geometry:
**extrapolated to zero strip thickness, the FEM reproduces the exact
Schwarz-Christoffel stripline to 0.07%.** That oracle had existed in
`tests/analytic/exact.py` since Phase 0 and had never been pointed at a solver.

Measured against the same exact answer, IPC-2141 is **2.1% to 4.5% low inside its own
published validity window**, worsening as the strip widens. The two microstrip fits
disagree with *each other* by 2-3% and change sign between w/h of 1 and 2, so there is
no single published number to check against.

### Engine cross-validation

Previously demonstrated on the coax alone. Comparing raw values measures the coarser
discretisation rather than the agreement — the engines approach from opposite sides
(FEM down, BEM up) and never get inside ~0.1% at any affordable setting. Each is now
run on its own refinement ladder and Richardson-extrapolated:

| case | FEM limit | BEM limit | disagreement |
| --- | --- | --- | --- |
| stripline C11 | 143.7438 | 143.7321 | 8.1e-05 |
| coupled pair C11 | 118.2945 | 118.2955 | 8.8e-06 |
| coupled pair C12 | −21.3573 | −21.3434 | 6.5e-04 |

All inside the 0.1% design rule. Both engines fit order ≈1.5 rather than 2,
independently — the Meixner corner singularity appearing exactly where
`fieldsolver.validation.convergence` says it will.

CPWG was dropped from this: it is open above, so the two engines legitimately model
different problems there. The coupled pair is the better second case anyway, since it
reaches the off-diagonal where a convention error would hide.

---

## Test suite layout

| Suite | Asks |
| --- | --- |
| `tests/analytic` | Does it match a closed form that is *exact*? |
| `tests/convergence` | Does it converge at the right rate, is the domain big enough, do the engines agree at their limits? |
| `tests/published` | Does it land where the fits land — and how far apart are the fits? |
| `tests/regression` | Is it the same as last time? Recorded outputs, not verified ones. |

Regenerate the corpus with `python -m tests.regression.golden`; read the diff before
committing.

**Gmsh is not reproducible run to run.** Three identical stripline meshes gave 19262,
19192 and 19324 triangles, with capacitances spread over ~1e-4 relative. Pinning
`Mesh.RandomSeed` does not fix it. That scatter is the floor for any tolerance here,
and the regression tolerance sits at 1e-3, ten times it.

---

## Phase 3 — the two failures to pick up

Both from `tests/test_eddy_current.py`. Run: `2 failed, 19 passed in 6670s`.

### 1. `test_resistance_tracks_the_exact_bessel_solution[1e7]`

```
obtained 0.3543751467989617
expected 0.3497200772389695 ± 0.0034972   (rel=1e-2)
```

**1.33% high at 10 MHz** against a 1% tolerance. This is the long-standing
non-converging R residual. The size-field curve-attribution fix — which had been
mis-driving every threshold in the project — did **not** clear it.

The module docstring in `solvers/eddy_current.py` documents the investigation and
records the following as ruled out by measurement: mesh resolution (11 → 35 elements
per skin depth changes nothing), polygon facet count (128 → 1024, no trend), the
extraction method (dissipated power vs `Re(Z)` agree), the return conductor (a nearly
perfect shield isolates the error to the inner wire), and the element machinery
(areas and shape-function gradients verified).

Remaining candidate named there: **linear elements cannot represent the Bessel current
profile** in the regime where it varies across the whole conductor, which calls for
quadratic elements rather than a finer mesh.

Note the docstring's accuracy table says "within 0.6%" — that predates the attribution
fix and the current number is worse. **Re-measure and update the table before trusting
it.** A convergence script is staged at
`<scratchpad>/eddy_accuracy.py` (refinement 2.0 → 0.7, four frequencies) and has never
been run.

### 2. `test_each_conductor_is_meshed_for_its_own_skin_depth`

```
assert 0.00017139295730757246 == 0.0   # mesh.sliver_fraction
```

This one is my own assertion being too strict — a single sliver in ~6000 triangles on a
deliberately extreme case (two metals 10,000× apart in conductivity). Either loosen the
bound with a stated reason or find the sliver. Not a physics problem.

---

## Suggested order tomorrow

1. **Run `eddy_accuracy.py`** and refresh the accuracy table in
   `solvers/eddy_current.py`. Everything about Phase 3's status is currently quoted
   from a pre-fix measurement.
2. **Decide on the R residual.** If quadratic elements are the answer it is a real
   piece of work, and it also unlocks the P2 gap listed below. If the target is
   relaxed instead, say so in the docstring rather than moving the tolerance quietly.
3. **Fix the sliver assertion** — cheap.
4. Then Phase 3 can be marked done and the README table updated.

## Phase 2 gaps deliberately left open

Neither blocks Phase 3; both are refinements to a solver already inside tolerance.

- **BEM discretisation is first-order and uniform.** `panel_size` is flat across the
  whole boundary — no higher-order panels, no adaptive refinement at corners, no image
  handling for ground planes. The FEM gets Meixner corner grading from the mesher and
  the BEM gets nothing, which caps how tight the agreement test can be pushed. It also
  makes BEM unaffordable on preset geometry: a 20 mm-wide reference plane costs
  thousands of panels carrying almost no charge, which is why the cross-validation uses
  the compact `centred_stripline` builder instead.
- **FEM is P1, not the P2 the plan asked for.** Capacitance still converges at order 2
  through the residual route, so the acceptance number is met — but E from P1 is
  element-wise constant, which the V3 field plots will expose, and quadratic elements
  are the leading candidate for the Phase 3 R residual above.

Also unresolved from earlier sessions: the narrow-UI structural rethink (deferred), and
restarting Claude Code so the stop hook picks up `jq` on PATH.
