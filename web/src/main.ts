/**
 * Cross-section and stackup viewer — visualizer increment V1.
 *
 * Panel structure is deliberately laid out for the increments that follow: the mesh,
 * field and results panels slot in beside this one without restructuring. See
 * `docs/visualizer-scope.md`.
 */

import "./style.css";
import {
  ApiError,
  api,
  type CrossSectionResponse,
  type StackupResponse,
  type Structure,
} from "./api";
import {
  formatFieldValue,
  formatFrequency,
  formatLength,
  fromUnit,
  toUnit,
  type LengthUnit,
} from "./format";
import { installControlsDrawer, wideViewportQuery } from "./layout";
import { renderCrossSection } from "./render/crossSection";
import { renderStackupElevation } from "./render/stackupElevation";

/**
 * Which drawing the main panel shows.
 *
 * `cross-section` is the impedance view: the neighbourhood of the signal layer, with
 * the vertical axis exaggerated so 35 um copper is visible.
 *
 * `stackup` is the whole board top to bottom at **true relative thickness**, which is
 * what a fabrication drawing shows and therefore what an imported stackup can be
 * checked against.
 */
type View = "cross-section" | "stackup";

interface State {
  path: string;
  structure: Structure;
  signalLayer: string;
  width: number;
  spacing: number;
  gap: number;
  etchFactor: number | null;
  platingThickness: number;
  roughnessRadius: number | null;
  solderMask: boolean;
  frequency: number;
  unit: LengthUnit;
  exaggeration: number;
  showAnnotations: boolean;
  showGrid: boolean;
  view: View;
  elevationHeight: number;
  /**
   * Held separately from `data` so the elevation stays available when a
   * cross-section fails to build -- a bad layer choice or an impossible etch factor
   * should not take away the stackup you just loaded.
   */
  stackup: StackupResponse | null;
  data: CrossSectionResponse | null;
  error: string | null;
  busy: boolean;
}

const state: State = {
  path: "",
  structure: "microstrip",
  signalLayer: "F.Cu",
  width: 127e-6,
  spacing: 127e-6,
  gap: 152.4e-6,
  etchFactor: 2.5,
  platingThickness: 25e-6,
  roughnessRadius: 0.5e-6,
  solderMask: true,
  frequency: 1e10,
  unit: "um",
  exaggeration: 4,
  showAnnotations: true,
  showGrid: true,
  view: "cross-section",
  elevationHeight: 700,
  stackup: null,
  data: null,
  error: null,
  busy: false,
};

/** Set by the display-controls block below; a no-op until then. */
let syncElevationReadout: () => void = () => {};

const app = document.querySelector<HTMLDivElement>("#app");
if (!app) {
  throw new Error("#app container is missing from index.html");
}

function query<T extends HTMLElement>(selector: string): T {
  const node = document.querySelector<T>(selector);
  if (!node) throw new Error(`missing element: ${selector}`);
  return node;
}

// ================================================================================
// Layout
// ================================================================================

app.innerHTML = `
  <header class="app-header">
    <button type="button" class="drawer-toggle" id="controls-toggle"
            aria-controls="controls" aria-expanded="false" hidden>
      Controls
    </button>
    <div>
      <h1>fieldsolver</h1>
      <p class="subtitle">cross-section viewer &mdash; visualizer V1</p>
    </div>
    <div class="version" id="version">connecting&hellip;</div>
  </header>

  <div class="backdrop" id="controls-backdrop" hidden></div>

  <div class="layout">
    <aside class="controls" id="controls" aria-label="Controls">
      <button type="button" class="drawer-dismiss" id="controls-dismiss" hidden>
        Done
      </button>
      <section>
        <h2>Board</h2>
        <label>Stackup file
          <input type="text" id="path" placeholder="C:/path/to/board.kicad_pcb or .PcbDoc" />
        </label>
        <p class="hint">A KiCad <code>.kicad_pcb</code> or Altium <code>.PcbDoc</code>.</p>
        <button id="load" class="primary">Load stackup</button>
      </section>

      <section>
        <h2>Structure</h2>
        <label>Type
          <select id="structure">
            <option value="microstrip">Microstrip</option>
            <option value="stripline">Stripline</option>
            <option value="differential_pair">Differential pair</option>
            <option value="coplanar_waveguide">Coplanar waveguide (CPWG)</option>
          </select>
        </label>
        <label>Signal layer
          <select id="signal-layer"><option value="F.Cu">F.Cu</option></select>
        </label>
        <label>Trace width
          <span class="row"><input type="number" id="width" step="any" min="0" /><span class="unit" data-unit>µm</span></span>
        </label>
        <label class="conditional" data-for="differential_pair">Spacing (edge to edge)
          <span class="row"><input type="number" id="spacing" step="any" min="0" /><span class="unit" data-unit>µm</span></span>
        </label>
        <label class="conditional" data-for="coplanar_waveguide">Gap to coplanar ground
          <span class="row"><input type="number" id="gap" step="any" min="0" /><span class="unit" data-unit>µm</span></span>
        </label>
      </section>

      <section>
        <h2>Fabrication</h2>
        <label>Etch factor
          <input type="number" id="etch-factor" step="any" min="0" placeholder="blank = rectangular" />
        </label>
        <p class="hint">Thickness &divide; undercut per side. ~2.5 typical; larger is straighter.</p>
        <label>Plating thickness
          <span class="row"><input type="number" id="plating" step="any" min="0" /><span class="unit" data-unit>µm</span></span>
        </label>
        <label>Roughness sphere radius
          <span class="row"><input type="number" id="roughness" step="any" min="0" placeholder="blank = smooth" /><span class="unit" data-unit>µm</span></span>
        </label>
        <p class="hint">Cannonball&ndash;Huray radius. Roughness dominates loss above ~5&nbsp;GHz.</p>
        <label class="checkbox"><input type="checkbox" id="solder-mask" checked /> Solder mask</label>
      </section>

      <section>
        <h2>Display</h2>
        <label>Frequency for material values
          <input type="range" id="frequency" min="6" max="11" step="0.05" />
          <output id="frequency-out"></output>
        </label>
        <label class="view-only" data-view="cross-section">Vertical exaggeration
          <input type="range" id="exaggeration" min="1" max="40" step="0.5" />
          <output id="exaggeration-out"></output>
        </label>
        <label class="view-only" data-view="stackup">Drawing height
          <input type="range" id="elevation-height" min="300" max="1600" step="20" />
          <output id="elevation-height-out"></output>
        </label>
        <p class="hint view-only" data-view="stackup">
          The stackup view is always at true relative thickness &mdash; this only
          changes how many pixels the board is drawn across, which is what makes a
          10&nbsp;&micro;m mask legible.
        </p>
        <label>Units
          <select id="unit">
            <option value="um">µm</option>
            <option value="mm">mm</option>
            <option value="mil">mil</option>
          </select>
        </label>
        <label class="checkbox"><input type="checkbox" id="annotations" checked /> Dimensions</label>
        <label class="checkbox"><input type="checkbox" id="grid" checked /> Grid</label>
      </section>
    </aside>

    <main class="content">
      <div id="messages"></div>
      <section class="panel">
        <div class="panel-head">
          <h2 id="canvas-title">Cross-section</h2>
          <div class="segmented" role="tablist" aria-label="View">
            <button id="view-cross-section" role="tab" aria-selected="true" class="active">
              Cross-section
            </button>
            <button id="view-stackup" role="tab" aria-selected="false" disabled
                    title="Load a stackup first">
              Full stackup
            </button>
          </div>
        </div>
        <p class="panel-note" id="canvas-note"></p>
        <div id="canvas" class="canvas"></div>
        <div id="legend" class="legend"></div>
      </section>
      <section class="panel">
        <h2>Stackup</h2>
        <div id="stackup"></div>
      </section>
      <section class="panel">
        <h2>Materials at <span id="material-frequency"></span></h2>
        <div id="materials"></div>
      </section>
    </main>
  </div>
`;

// ================================================================================
// Rendering
// ================================================================================

function renderMessages(): void {
  const host = query("#messages");
  host.replaceChildren();

  if (state.error) {
    const box = document.createElement("div");
    box.className = "message error";
    box.innerHTML = `<strong>Could not build the cross-section.</strong><p></p>`;
    box.querySelector("p")!.textContent = state.error;
    host.append(box);
  }

  const data = state.data;

  // Solver-side warnings: idealisations that will bias the answer.
  if (data && data.warnings.length) {
    const box = document.createElement("div");
    box.className = "message warn";
    box.innerHTML = `<strong>Modelling simplifications in effect</strong>`;
    const list = document.createElement("ul");
    for (const warning of data.warnings) {
      const item = document.createElement("li");
      item.textContent = warning;
      list.append(item);
    }
    box.append(list);
    host.append(box);
  }

  // Importer notes: what the CAD file could not supply. Driven from state.stackup
  // rather than the cross-section, so they still appear when only the stackup loaded.
  const stackup = state.stackup;
  if (stackup && stackup.notes.length) {
    const box = document.createElement("details");
    box.className = "message note";
    box.open = true;
    const summary = document.createElement("summary");
    summary.textContent = `${stackup.notes.length} note(s) from importing ${stackup.name}`;
    box.append(summary);
    const list = document.createElement("ul");
    for (const note of stackup.notes) {
      const item = document.createElement("li");
      item.textContent = note;
      list.append(item);
    }
    box.append(list);
    host.append(box);
  }
}

function renderLegend(): void {
  const host = query("#legend");
  host.replaceChildren();

  if (state.view === "stackup") {
    const stackup = state.stackup;
    if (!stackup) return;
    const dielectrics = stackup.layers.filter((layer) => !layer.is_metal);
    const masks = dielectrics.filter((layer) => layer.kind === "soldermask");
    const entries: [string, string][] = [
      ["hsl(24 72% 50%)", `copper (${stackup.copper_count})`],
      ["hsl(28 42% 75%)", `dielectric (${dielectrics.length - masks.length})`],
      ["hsl(150 30% 62%)", `solder mask (${masks.length})`],
    ];
    for (const entry of entries) {
      const [colour, label] = entry;
      const item = document.createElement("span");
      item.className = "legend-item";
      const swatch = document.createElement("i");
      swatch.style.background = colour;
      item.append(swatch, document.createTextNode(label));
      host.append(item);
    }
    const hint = document.createElement("span");
    hint.className = "legend-hint";
    hint.textContent = "Click a copper layer to make it the signal layer.";
    host.append(hint);
    return;
  }

  const data = state.data;
  if (!data) return;

  const entries: [string, string][] = [
    ["hsl(24 78% 52%)", `signal (${data.n_signals})`],
    ["hsl(24 30% 38%)", `reference (${data.conductors.length - data.n_signals})`],
    ["hsl(28 42% 75%)", `dielectric (${data.dielectrics.length})`],
  ];
  for (const entry of entries) {
    const [colour, text] = entry;
    const item = document.createElement("span");
    item.className = "legend-item";
    const swatch = document.createElement("i");
    swatch.style.background = colour;
    item.append(swatch, document.createTextNode(text));
    host.append(item);
  }
}

function renderStackup(): void {
  const host = query("#stackup");
  host.replaceChildren();
  const stackup = state.stackup;
  if (!stackup) {
    host.innerHTML = `<p class="empty">Load a stackup to begin.</p>`;
    return;
  }

  const caption = document.createElement("p");
  caption.className = "table-caption";
  caption.textContent =
    `${stackup.name}: ${stackup.copper_count} copper layers, ` +
    `${formatLength(stackup.total_thickness, "mm", 4)} total`;
  host.append(caption);

  const table = document.createElement("table");
  table.innerHTML = `
    <thead><tr>
      <th>Layer</th><th>Kind</th><th class="num">Thickness</th>
      <th class="num">y bottom</th><th class="num">y top</th>
      <th class="num">Dk</th><th class="num">Df</th>
    </tr></thead>`;
  const body = document.createElement("tbody");

  for (const layer of stackup.layers) {
    const row = document.createElement("tr");
    row.className = layer.is_metal ? "metal" : "dielectric";
    const cells = [
      layer.name,
      layer.kind,
      formatLength(layer.thickness, state.unit),
      formatLength(layer.y_bottom, state.unit),
      formatLength(layer.y_top, state.unit),
      layer.dk === null ? "\u2014" : layer.dk.toFixed(4),
      layer.df === null ? "\u2014" : layer.df.toFixed(5),
    ];
    cells.forEach((text, index) => {
      const cell = document.createElement("td");
      cell.textContent = text;
      if (index >= 2) cell.className = "num";
      row.append(cell);
    });
    body.append(row);
  }
  table.append(body);
  host.append(table);
}

function renderMaterials(): void {
  query("#material-frequency").textContent = formatFrequency(state.frequency);
  const host = query("#materials");
  host.replaceChildren();
  const data = state.data;
  if (!data) {
    host.innerHTML = `<p class="empty">Load a stackup to begin.</p>`;
    return;
  }

  const table = document.createElement("table");
  table.innerHTML = `
    <thead><tr>
      <th>Region</th>
      <th class="num">Dk (through)</th><th class="num">Dk (in-plane)</th>
      <th class="num">ratio</th><th class="num">Df</th>
    </tr></thead>`;
  const body = document.createElement("tbody");
  for (const dielectric of data.dielectrics) {
    const row = document.createElement("tr");
    const cells = [
      dielectric.name,
      dielectric.dk.toFixed(4),
      dielectric.dk_in_plane.toFixed(4),
      dielectric.anisotropy_ratio.toFixed(3),
      dielectric.df.toFixed(5),
    ];
    cells.forEach((text, index) => {
      const cell = document.createElement("td");
      cell.textContent = text;
      if (index >= 1) cell.className = "num";
      row.append(cell);
    });
    body.append(row);
  }
  table.append(body);
  host.append(table);

  const conductorTable = document.createElement("table");
  conductorTable.innerHTML = `
    <thead><tr>
      <th>Conductor</th><th>Role</th>
      <th class="num">bottom</th><th class="num">top</th><th class="num">thickness</th>
      <th>Metal</th><th>Roughness</th>
    </tr></thead>`;
  const conductorBody = document.createElement("tbody");
  for (const conductor of data.conductors) {
    const row = document.createElement("tr");
    const roughness = conductor.is_causal_roughness
      ? conductor.roughness
      : `${conductor.roughness} (NOT causal)`;
    const cells = [
      conductor.name,
      conductor.role,
      formatLength(conductor.bottom_width, state.unit),
      formatLength(conductor.top_width, state.unit),
      formatLength(conductor.thickness, state.unit),
      conductor.conductor,
      roughness,
    ];
    cells.forEach((text, index) => {
      const cell = document.createElement("td");
      cell.textContent = text;
      if (index >= 2 && index <= 4) cell.className = "num";
      row.append(cell);
    });
    if (!conductor.is_causal_roughness) row.className = "flag";
    conductorBody.append(row);
  }
  conductorTable.append(conductorBody);
  host.append(conductorTable);
}

function renderCanvas(): void {
  const host = query("#canvas");
  const title = query("#canvas-title");
  const note = query("#canvas-note");

  if (state.view === "stackup") {
    title.textContent = "Full stackup";
    note.textContent =
      "Every layer top to bottom, heights in true proportion to their actual " +
      "thicknesses. The horizontal axis carries no meaning.";
    if (!state.stackup) {
      host.innerHTML = `<p class="empty">Load a stackup to begin.</p>`;
      return;
    }
    renderStackupElevation(host, state.stackup, {
      unit: state.unit,
      height: state.elevationHeight,
      highlightLayer: state.signalLayer,
      onSelectLayer: (name) => {
        if (name === state.signalLayer) return;
        state.signalLayer = name;
        query<HTMLSelectElement>("#signal-layer").value = name;
        renderCanvas();
        void reload();
      },
    });
    return;
  }

  title.textContent = "Cross-section";
  note.textContent =
    "The neighbourhood of the signal layer. The vertical axis is exaggerated so the " +
    "copper is visible; both scale bars are drawn because the two axes differ.";

  if (!state.data) {
    host.innerHTML = `<p class="empty">Load a stackup to begin.</p>`;
    return;
  }
  renderCrossSection(host, state.data, {
    exaggeration: state.exaggeration,
    unit: state.unit,
    showAnnotations: state.showAnnotations,
    showGrid: state.showGrid,
  });
}

function setView(view: View): void {
  state.view = view;
  for (const name of ["cross-section", "stackup"] as const) {
    const button = query<HTMLButtonElement>(`#view-${name}`);
    const active = name === view;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", String(active));
  }
  renderAll();
}

function renderAll(): void {
  renderMessages();
  syncElevationReadout();
  renderCanvas();
  renderLegend();
  renderStackup();
  renderMaterials();
  for (const node of document.querySelectorAll<HTMLElement>("[data-unit]")) {
    node.textContent = state.unit === "um" ? "µm" : state.unit;
  }
  for (const node of document.querySelectorAll<HTMLElement>(".conditional")) {
    node.hidden = node.dataset.for !== state.structure;
  }
  // Show only the display controls that apply to the current view.
  for (const node of document.querySelectorAll<HTMLElement>(".view-only")) {
    node.hidden = node.dataset.view !== state.view;
  }
  query<HTMLButtonElement>("#load").disabled = state.busy || !state.path.trim();
  query<HTMLButtonElement>("#view-stackup").disabled = state.stackup === null;
}

// ================================================================================
// Data flow
// ================================================================================

async function reload(): Promise<void> {
  if (!state.path.trim()) return;
  state.busy = true;
  renderAll();

  try {
    const data = await api.crossSection({
      path: state.path,
      structure: state.structure,
      signal_layer: state.signalLayer,
      width: state.width,
      spacing: state.structure === "differential_pair" ? state.spacing : null,
      gap: state.structure === "coplanar_waveguide" ? state.gap : null,
      etch_factor: state.etchFactor,
      plating_thickness: state.platingThickness,
      roughness_sphere_radius: state.roughnessRadius,
      solder_mask: state.solderMask,
      frequency: state.frequency,
    });
    state.data = data;
    state.stackup = data.stackup;
    state.error = null;
    populateLayerChoices(data.stackup);
  } catch (error) {
    state.error = error instanceof ApiError ? error.message : String(error);
    // Keep the previous geometry on screen rather than blanking it; the error
    // message explains what failed, and the old picture stays useful for comparison.
    // state.stackup is deliberately left intact, so the full-stackup view and the
    // layer table remain usable while the cross-section is being fixed.
  } finally {
    state.busy = false;
    renderAll();
  }
}

/** Offer only the metal layers the loaded board actually has. */
function populateLayerChoices(stackup: StackupResponse): void {
  const select = query<HTMLSelectElement>("#signal-layer");
  const metals = stackup.layers.filter((layer) => layer.is_metal);
  const current = state.signalLayer;
  select.replaceChildren();
  for (const layer of metals) {
    const option = document.createElement("option");
    option.value = layer.name;
    option.textContent = layer.name;
    select.append(option);
  }
  select.value = metals.some((layer) => layer.name === current)
    ? current
    : (metals[0]?.name ?? current);
  state.signalLayer = select.value;
}

/**
 * Load the stackup first, then build a cross-section from it.
 *
 * Split in two so the stackup lands even if the cross-section cannot be built: the
 * default signal layer may not suit an unfamiliar board, and the full-stackup view is
 * exactly what you need in order to choose a better one.
 */
async function loadStackup(): Promise<void> {
  state.busy = true;
  renderAll();
  try {
    const stackup = await api.stackup(state.path);
    state.stackup = stackup;
    state.data = null;
    populateLayerChoices(stackup);
    state.error = null;
  } catch (error) {
    state.stackup = null;
    state.data = null;
    state.error = error instanceof ApiError ? error.message : String(error);
    state.busy = false;
    renderAll();
    return;
  }
  state.busy = false;
  await reload();
}

// ================================================================================
// Wiring
// ================================================================================

/**
 * Below the sidebar breakpoint the controls become an overlay drawer, so the
 * drawing keeps the viewport instead of sitting under a screen-height column of
 * form fields. Above it this is inert and the sidebar behaves as it always has.
 */
const controlsDrawer = installControlsDrawer(
  {
    toggle: query("#controls-toggle"),
    drawer: query("#controls"),
    backdrop: query("#controls-backdrop"),
    dismiss: query("#controls-dismiss"),
  },
  wideViewportQuery(),
);

function bindNumber(
  selector: string,
  read: () => number | null,
  write: (value: number | null) => void,
  unitScaled: boolean,
): void {
  const input = query<HTMLInputElement>(selector);
  const sync = () => {
    const value = read();
    input.value =
      value === null
        ? ""
        : formatFieldValue(unitScaled ? toUnit(value, state.unit) : value);
  };
  sync();
  input.addEventListener("change", () => {
    const raw = input.value.trim();
    if (raw === "") {
      write(null);
    } else {
      const parsed = Number(raw);
      if (!Number.isFinite(parsed)) return;
      write(unitScaled ? fromUnit(parsed, state.unit) : parsed);
    }
    void reload();
  });
  unitSyncers.push(sync);
}

const unitSyncers: (() => void)[] = [];

query<HTMLInputElement>("#path").addEventListener("input", (event) => {
  state.path = (event.target as HTMLInputElement).value;
  query<HTMLButtonElement>("#load").disabled = !state.path.trim();
});
query("#load").addEventListener("click", () => {
  // A load is precisely the moment you want to see the board, and on a narrow
  // viewport the drawer is covering it. No-op when the sidebar is permanent.
  controlsDrawer.close();
  void loadStackup();
});

query<HTMLSelectElement>("#structure").addEventListener("change", (event) => {
  state.structure = (event.target as HTMLSelectElement).value as Structure;
  renderAll();
  void reload();
});
query<HTMLSelectElement>("#signal-layer").addEventListener("change", (event) => {
  state.signalLayer = (event.target as HTMLSelectElement).value;
  void reload();
});

bindNumber("#width", () => state.width, (v) => (state.width = v ?? state.width), true);
bindNumber("#spacing", () => state.spacing, (v) => (state.spacing = v ?? state.spacing), true);
bindNumber("#gap", () => state.gap, (v) => (state.gap = v ?? state.gap), true);
bindNumber("#etch-factor", () => state.etchFactor, (v) => (state.etchFactor = v), false);
bindNumber(
  "#plating",
  () => state.platingThickness,
  (v) => (state.platingThickness = v ?? 0),
  true,
);
bindNumber("#roughness", () => state.roughnessRadius, (v) => (state.roughnessRadius = v), true);

query<HTMLInputElement>("#solder-mask").addEventListener("change", (event) => {
  state.solderMask = (event.target as HTMLInputElement).checked;
  void reload();
});

const frequencySlider = query<HTMLInputElement>("#frequency");
frequencySlider.value = String(Math.log10(state.frequency));
const frequencyOut = query<HTMLOutputElement>("#frequency-out");
const syncFrequencyLabel = () => {
  frequencyOut.textContent = formatFrequency(state.frequency);
};
syncFrequencyLabel();
frequencySlider.addEventListener("input", () => {
  state.frequency = Math.pow(10, Number(frequencySlider.value));
  syncFrequencyLabel();
});
frequencySlider.addEventListener("change", () => void reload());

query("#view-cross-section").addEventListener("click", () => setView("cross-section"));
query("#view-stackup").addEventListener("click", () => setView("stackup"));

const elevationSlider = query<HTMLInputElement>("#elevation-height");
elevationSlider.value = String(state.elevationHeight);
const elevationOut = query<HTMLOutputElement>("#elevation-height-out");
const syncElevation = () => {
  const stackup = state.stackup;
  const detail = stackup
    ? ` · thinnest layer ${(
        (state.elevationHeight *
          Math.min(...stackup.layers.map((layer) => layer.thickness))) /
        stackup.total_thickness
      ).toFixed(1)} px`
    : "";
  elevationOut.textContent = `${state.elevationHeight} px tall${detail}`;
};
syncElevationReadout = syncElevation;
syncElevation();
elevationSlider.addEventListener("input", () => {
  state.elevationHeight = Number(elevationSlider.value);
  syncElevation();
  if (state.view === "stackup") renderCanvas();
});

const exaggerationSlider = query<HTMLInputElement>("#exaggeration");
exaggerationSlider.value = String(state.exaggeration);
const exaggerationOut = query<HTMLOutputElement>("#exaggeration-out");
const syncExaggeration = () => {
  exaggerationOut.textContent = `${state.exaggeration.toFixed(1)}\u00d7 vertical`;
};
syncExaggeration();
exaggerationSlider.addEventListener("input", () => {
  state.exaggeration = Number(exaggerationSlider.value);
  syncExaggeration();
  renderCanvas();
});

query<HTMLSelectElement>("#unit").addEventListener("change", (event) => {
  state.unit = (event.target as HTMLSelectElement).value as LengthUnit;
  for (const sync of unitSyncers) sync();
  syncElevation();
  renderAll();
});
query<HTMLInputElement>("#annotations").addEventListener("change", (event) => {
  state.showAnnotations = (event.target as HTMLInputElement).checked;
  renderCanvas();
});
query<HTMLInputElement>("#grid").addEventListener("change", (event) => {
  state.showGrid = (event.target as HTMLInputElement).checked;
  renderCanvas();
});

window.addEventListener("resize", () => renderCanvas());

// ================================================================================
// Start
// ================================================================================

void (async () => {
  try {
    const health = await api.health();
    query("#version").textContent = `solver ${health.version}`;
  } catch {
    query("#version").textContent = "backend unreachable";
  }
  renderAll();
})();
