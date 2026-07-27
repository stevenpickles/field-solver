/**
 * SVG renderer for a cross-section.
 *
 * Drawing order matters: dielectrics first, then reference planes, then signal
 * conductors, then annotations on top. Solder mask overlaps the trace it coats, so
 * painting order is what makes both visible.
 */

import type { Conductor, CrossSectionResponse, Dielectric } from "../api";
import { formatLength, niceScaleValue, type LengthUnit } from "../format";
import { Transform, boundsFromTuple, padBounds } from "./transform";

const SVG_NS = "http://www.w3.org/2000/svg";

export interface RenderOptions {
  exaggeration: number;
  unit: LengthUnit;
  showAnnotations: boolean;
  showGrid: boolean;
}

function element<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attributes: Record<string, string | number>,
): SVGElementTagNameMap[K] {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attributes)) {
    node.setAttribute(key, String(value));
  }
  return node;
}

/** Colour dielectrics by permittivity so the stack reads at a glance. */
function dielectricFill(dielectric: Dielectric, dkMin: number, dkMax: number): string {
  const span = dkMax - dkMin;
  const t = span > 1e-9 ? (dielectric.dk - dkMin) / span : 0.5;
  // Low Dk pale, high Dk saturated: a single hue, varying lightness, so it stays
  // legible in both light and dark themes and does not compete with the copper.
  const lightness = 88 - 26 * t;
  return `hsl(28 42% ${lightness}%)`;
}

export function renderCrossSection(
  host: HTMLElement,
  data: CrossSectionResponse,
  options: RenderOptions,
): void {
  host.replaceChildren();

  const viewport = {
    width: Math.max(host.clientWidth || 900, 320),
    height: Math.max(host.clientHeight || 420, 240),
    padding: 48,
  };
  const bounds = padBounds(boundsFromTuple(data.bounds), 0.04);
  const transform = Transform.fit(bounds, viewport, options.exaggeration);
  const size = transform.drawnSize;

  const svg = element("svg", {
    width: Math.max(size.width, viewport.width),
    height: Math.max(size.height, 200),
    viewBox: `0 0 ${Math.max(size.width, viewport.width)} ${Math.max(size.height, 200)}`,
    class: "cross-section-svg",
    role: "img",
    "aria-label": `${data.structure} cross-section`,
  });

  const dielectricDks = data.dielectrics.map((entry) => entry.dk);
  const dkMin = dielectricDks.length ? Math.min(...dielectricDks) : 1;
  const dkMax = dielectricDks.length ? Math.max(...dielectricDks) : 1;

  if (options.showGrid) {
    svg.append(buildGrid(transform, options.unit));
  }

  // --- dielectrics --------------------------------------------------------------
  const dielectricGroup = element("g", { class: "layer-dielectrics" });
  for (const dielectric of data.dielectrics) {
    const polygon = element("polygon", {
      points: transform.polygonPoints(dielectric.polygon.vertices),
      fill: dielectricFill(dielectric, dkMin, dkMax),
      stroke: "hsl(28 30% 45%)",
      "stroke-width": 0.6,
      "fill-opacity": 0.85,
    });
    polygon.append(
      titleFor(
        `${dielectric.name}\nDk ${dielectric.dk.toFixed(4)}  Df ${dielectric.df.toFixed(5)}` +
          (dielectric.anisotropy_ratio > 1.0001
            ? `\nin-plane Dk ${dielectric.dk_in_plane.toFixed(4)} (ratio ${dielectric.anisotropy_ratio.toFixed(3)})`
            : ""),
      ),
    );
    dielectricGroup.append(polygon);
  }
  svg.append(dielectricGroup);

  // --- conductors ---------------------------------------------------------------
  const referenceGroup = element("g", { class: "layer-references" });
  const signalGroup = element("g", { class: "layer-signals" });

  for (const conductor of data.conductors) {
    const isSignal = conductor.role === "signal";
    const polygon = element("polygon", {
      points: transform.polygonPoints(conductor.polygon.vertices),
      fill: isSignal ? "hsl(24 78% 52%)" : "hsl(24 30% 38%)",
      stroke: isSignal ? "hsl(24 82% 32%)" : "hsl(24 34% 24%)",
      "stroke-width": 0.8,
      class: isSignal ? "conductor signal" : "conductor reference",
    });
    polygon.append(titleFor(conductorTooltip(conductor, options.unit)));
    (isSignal ? signalGroup : referenceGroup).append(polygon);
  }

  svg.append(referenceGroup, signalGroup);

  // --- annotations --------------------------------------------------------------
  if (options.showAnnotations) {
    svg.append(buildAnnotations(transform, data, options.unit));
  }
  svg.append(buildScaleBars(transform, options.unit));

  host.append(svg);
}

function titleFor(text: string): SVGTitleElement {
  const title = document.createElementNS(SVG_NS, "title");
  title.textContent = text;
  return title;
}

function conductorTooltip(conductor: Conductor, unit: LengthUnit): string {
  const lines = [
    `${conductor.name} (${conductor.role})`,
    `bottom width ${formatLength(conductor.bottom_width, unit)}`,
    `top width    ${formatLength(conductor.top_width, unit)}`,
    `thickness    ${formatLength(conductor.thickness, unit)}`,
    `metal        ${conductor.conductor}`,
    `roughness    ${conductor.roughness}${conductor.is_causal_roughness ? "" : "  (NOT causal)"}`,
  ];
  const taper = conductor.bottom_width - conductor.top_width;
  if (taper > 1e-12) {
    const percent = (100 * taper) / conductor.bottom_width;
    lines.push(`etch taper   ${formatLength(taper, unit)} (${percent.toFixed(1)}% of width)`);
  }
  return lines.join("\n");
}

/**
 * Two scale bars, one per axis.
 *
 * Not optional. When the vertical axis is exaggerated the two scales differ, and a
 * single scale bar — or none — turns the drawing into a misleading picture.
 */
function buildScaleBars(transform: Transform, unit: LengthUnit): SVGGElement {
  const group = element("g", { class: "scale-bars" });
  const size = transform.drawnSize;
  const padding = transform.viewport.padding;

  // Horizontal bar: aim for roughly a fifth of the drawing width, rounded.
  const targetX = (size.width - 2 * padding) / (5 * transform.xScale);
  const spanX = niceScaleValue(targetX);
  const pixelsX = spanX * transform.xScale;
  const baseY = size.height - padding * 0.45;

  group.append(
    element("line", {
      x1: padding,
      y1: baseY,
      x2: padding + pixelsX,
      y2: baseY,
      stroke: "currentColor",
      "stroke-width": 1.5,
    }),
    tick(padding, baseY),
    tick(padding + pixelsX, baseY),
    label(padding + pixelsX / 2, baseY - 6, formatLength(spanX, unit, 0), "middle"),
  );

  // Vertical bar.
  const targetY = (size.height - 2 * padding) / (4 * transform.yScale);
  const spanY = niceScaleValue(targetY);
  const pixelsY = spanY * transform.yScale;
  const baseX = padding * 0.45;
  const topY = padding;

  group.append(
    element("line", {
      x1: baseX,
      y1: topY,
      x2: baseX,
      y2: topY + pixelsY,
      stroke: "currentColor",
      "stroke-width": 1.5,
    }),
    tick(baseX, topY, true),
    tick(baseX, topY + pixelsY, true),
  );
  const verticalLabel = label(
    baseX + 4,
    topY + pixelsY / 2,
    formatLength(spanY, unit, 0),
    "start",
  );
  group.append(verticalLabel);

  // State the exaggeration explicitly, so nobody reads the picture as isotropic.
  const ratio = transform.appliedExaggeration;
  group.append(
    label(
      size.width - padding,
      size.height - padding * 0.45,
      ratio > 1.02 || ratio < 0.98
        ? `vertical exaggeration ${ratio.toFixed(1)}x`
        : "true scale (1:1)",
      "end",
    ),
  );

  return group;
}

function tick(x: number, y: number, horizontal = false): SVGLineElement {
  const half = 4;
  return element("line", {
    x1: horizontal ? x - half : x,
    y1: horizontal ? y : y - half,
    x2: horizontal ? x + half : x,
    y2: horizontal ? y : y + half,
    stroke: "currentColor",
    "stroke-width": 1.2,
  });
}

function label(
  x: number,
  y: number,
  text: string,
  anchor: "start" | "middle" | "end",
): SVGTextElement {
  const node = element("text", {
    x,
    y,
    "text-anchor": anchor,
    "dominant-baseline": "middle",
    class: "svg-label",
  });
  node.textContent = text;
  return node;
}

function buildGrid(transform: Transform, unit: LengthUnit): SVGGElement {
  const group = element("g", { class: "grid" });
  const size = transform.drawnSize;
  const padding = transform.viewport.padding;

  const stepX = niceScaleValue((size.width - 2 * padding) / (8 * transform.xScale));
  const stepY = niceScaleValue((size.height - 2 * padding) / (6 * transform.yScale));

  const startX = Math.ceil(transform.bounds.xMin / stepX) * stepX;
  for (let x = startX; x <= transform.bounds.xMax; x += stepX) {
    group.append(
      element("line", {
        x1: transform.screenX(x),
        y1: padding,
        x2: transform.screenX(x),
        y2: size.height - padding,
        class: "grid-line",
      }),
    );
  }
  const startY = Math.ceil(transform.bounds.yMin / stepY) * stepY;
  for (let y = startY; y <= transform.bounds.yMax; y += stepY) {
    group.append(
      element("line", {
        x1: padding,
        y1: transform.screenY(y),
        x2: size.width - padding,
        y2: transform.screenY(y),
        class: "grid-line",
      }),
    );
  }
  // Keep the unit referenced so the signature stays honest about what it draws.
  group.setAttribute("data-unit", unit);
  return group;
}

/** Dimension leaders for the signal conductors: width at both faces, and thickness. */
function buildAnnotations(
  transform: Transform,
  data: CrossSectionResponse,
  unit: LengthUnit,
): SVGGElement {
  const group = element("g", { class: "annotations" });

  for (const conductor of data.conductors) {
    if (conductor.role !== "signal") continue;

    const vertices = conductor.polygon.vertices;
    const xs = vertices.map((v) => v[0]);
    const ys = vertices.map((v) => v[1]);
    const yTop = Math.max(...ys);
    const yBottom = Math.min(...ys);
    const xMax = Math.max(...xs);

    const topVertices = vertices.filter(([, y]) => Math.abs(y - yTop) < 1e-15);
    const bottomVertices = vertices.filter(([, y]) => Math.abs(y - yBottom) < 1e-15);

    if (topVertices.length >= 2 && bottomVertices.length >= 2) {
      const topLeft = Math.min(...topVertices.map((v) => v[0]));
      const topRight = Math.max(...topVertices.map((v) => v[0]));
      const bottomLeft = Math.min(...bottomVertices.map((v) => v[0]));
      const bottomRight = Math.max(...bottomVertices.map((v) => v[0]));

      group.append(
        dimension(
          transform.screenX(topLeft),
          transform.screenY(yTop) - 14,
          transform.screenX(topRight),
          transform.screenY(yTop) - 14,
          formatLength(topRight - topLeft, unit),
        ),
        dimension(
          transform.screenX(bottomLeft),
          transform.screenY(yBottom) + 16,
          transform.screenX(bottomRight),
          transform.screenY(yBottom) + 16,
          formatLength(bottomRight - bottomLeft, unit),
        ),
      );
    }

    // Thickness, to the right of the conductor.
    const xThickness = transform.screenX(xMax) + 16;
    group.append(
      dimension(
        xThickness,
        transform.screenY(yBottom),
        xThickness,
        transform.screenY(yTop),
        formatLength(yTop - yBottom, unit),
        true,
      ),
    );
  }

  return group;
}

function dimension(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  text: string,
  vertical = false,
): SVGGElement {
  const group = element("g", { class: "dimension" });
  group.append(
    element("line", { x1, y1, x2, y2, class: "dimension-line" }),
    tick(x1, y1, !vertical),
    tick(x2, y2, !vertical),
  );
  const node = label(
    vertical ? x1 + 5 : (x1 + x2) / 2,
    vertical ? (y1 + y2) / 2 : y1 - 5,
    text,
    vertical ? "start" : "middle",
  );
  group.append(node);
  return group;
}
