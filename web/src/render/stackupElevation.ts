/**
 * Full-stackup elevation, drawn to **true relative thickness**.
 *
 * The cross-section panel shows only the neighbourhood of the signal layer — the
 * reference plane below it, the dielectric between, the mask above. That is the right
 * view for impedance, and it makes the rest of the board invisible. This view shows
 * every layer from top to bottom with its heights in correct proportion, which is
 * what a fabrication drawing shows and what makes an imported stackup checkable
 * against one.
 *
 * The vertical axis is genuinely to scale: a layer twice as thick is drawn twice as
 * tall, with no per-layer fudging. That is the whole point, so it is never relaxed —
 * not even to make a thin layer easier to see. On a 1.6 mm board the thinnest layer
 * is typically a 10 µm solder mask, 0.6% of the total, which comes out at 3 to 6
 * pixels depending on the chosen height. Thin, but honest and legible; the height
 * control exists for exactly that reason.
 *
 * **The horizontal axis is not to scale and cannot be.** A board is around 1.6 mm
 * thick and perhaps 100 mm wide; drawn isotropically the whole stackup would be a
 * hairline. The drawing therefore says so on its face, for the same reason the
 * cross-section view declares its vertical exaggeration: a scaled drawing that does
 * not disclose its scaling is a misleading picture.
 *
 * Because bands can be only a few pixels tall, labels go outside in two columns with
 * leader lines, and are pushed apart to a minimum spacing so that thin adjacent
 * layers do not pile their text on top of each other.
 */

import type { Layer, StackupResponse } from "../api";
import { formatLength, niceScaleValue, type LengthUnit } from "../format";

const SVG_NS = "http://www.w3.org/2000/svg";

export interface ElevationOptions {
  unit: LengthUnit;
  /** Drawing height in pixels for the stack itself, excluding margins. */
  height: number;
  /** Layer to highlight, normally the current signal layer. */
  highlightLayer?: string | null;
  /** Called when a copper layer is clicked, so the view can drive layer selection. */
  onSelectLayer?: (name: string) => void;
}

const MARGIN = { top: 26, bottom: 40, left: 150, right: 190 };
const BAND_WIDTH = 190;
const MIN_LABEL_GAP = 13;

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

function text(
  x: number,
  y: number,
  content: string,
  anchor: "start" | "middle" | "end",
  className = "svg-label",
): SVGTextElement {
  const node = element("text", {
    x,
    y,
    "text-anchor": anchor,
    "dominant-baseline": "middle",
    class: className,
  });
  node.textContent = content;
  return node;
}

/** Copper is copper; dielectrics shade by permittivity, as in the cross-section view. */
function bandFill(layer: Layer, dkMin: number, dkMax: number): string {
  if (layer.is_metal) {
    return "hsl(24 72% 50%)";
  }
  if (layer.kind === "soldermask") {
    return "hsl(150 30% 62%)";
  }
  const span = dkMax - dkMin;
  const t = span > 1e-9 && layer.dk !== null ? (layer.dk - dkMin) / span : 0.5;
  return `hsl(28 42% ${88 - 26 * t}%)`;
}

/**
 * Push label positions apart to a minimum spacing while staying near their ideal.
 *
 * Without this, the labels for a 35 µm copper layer and the 10 µm mask above it —
 * four pixels apart on a true-scale drawing — would overlap and be unreadable.
 */
export function spreadLabels(
  ideal: number[],
  minGap: number,
  top: number,
  bottom: number,
): number[] {
  const positions = [...ideal];

  // Forward pass: never closer than minGap to the previous label.
  for (let index = 0; index < positions.length; index += 1) {
    const lowerBound = index === 0 ? top : positions[index - 1]! + minGap;
    positions[index] = Math.max(positions[index]!, lowerBound);
  }

  // If that pushed the last label past the bottom, sweep back up.
  const overflow = positions.length ? positions[positions.length - 1]! - bottom : 0;
  if (overflow > 0) {
    for (let index = positions.length - 1; index >= 0; index -= 1) {
      const upperBound = index === positions.length - 1 ? bottom : positions[index + 1]! - minGap;
      positions[index] = Math.min(positions[index]!, upperBound);
      if (positions[index]! < top) positions[index] = top;
    }
  }

  return positions;
}

export function renderStackupElevation(
  host: HTMLElement,
  stackup: StackupResponse,
  options: ElevationOptions,
): void {
  host.replaceChildren();

  const total = stackup.total_thickness;
  if (!(total > 0) || stackup.layers.length === 0) {
    host.innerHTML = `<p class="empty">This stackup has no layers to draw.</p>`;
    return;
  }

  const stackHeight = Math.max(options.height, 120);
  const width = MARGIN.left + BAND_WIDTH + MARGIN.right;
  const svgHeight = stackHeight + MARGIN.top + MARGIN.bottom;

  // True relative scale: pixels per metre, applied uniformly to every layer.
  const yScale = stackHeight / total;
  const screenY = (y: number) => MARGIN.top + stackHeight - (y * yScale);

  const svg = element("svg", {
    width,
    height: svgHeight,
    viewBox: `0 0 ${width} ${svgHeight}`,
    class: "stackup-elevation-svg",
    role: "img",
    "aria-label": `${stackup.name} stackup elevation, ${stackup.layers.length} layers, drawn to true relative thickness`,
  });

  const dks = stackup.layers
    .filter((layer) => !layer.is_metal && layer.dk !== null)
    .map((layer) => layer.dk as number);
  const dkMin = dks.length ? Math.min(...dks) : 1;
  const dkMax = dks.length ? Math.max(...dks) : 1;

  // --- bands --------------------------------------------------------------------
  const bandGroup = element("g", { class: "elevation-bands" });
  const bandLeft = MARGIN.left;

  for (const layer of stackup.layers) {
    const top = screenY(layer.y_top);
    const height = Math.max(layer.thickness * yScale, 0.75);
    const isHighlighted = layer.name === options.highlightLayer;

    const rect = element("rect", {
      x: bandLeft,
      y: top,
      width: BAND_WIDTH,
      height,
      fill: bandFill(layer, dkMin, dkMax),
      stroke: isHighlighted ? "hsl(210 90% 45%)" : "hsl(28 25% 40%)",
      "stroke-width": isHighlighted ? 2 : 0.5,
      class: `band ${layer.is_metal ? "metal" : "dielectric"}${isHighlighted ? " highlighted" : ""}`,
    });

    const details = [
      `${layer.name} (${layer.is_metal ? "copper" : layer.kind})`,
      `thickness ${formatLength(layer.thickness, options.unit)}`,
      `y ${formatLength(layer.y_bottom, options.unit)} to ${formatLength(layer.y_top, options.unit)}`,
    ];
    if (layer.dk !== null) details.push(`Dk ${layer.dk.toFixed(4)}`);
    if (layer.df !== null) details.push(`Df ${layer.df.toFixed(5)}`);
    if (layer.material) details.push(layer.material);

    const title = document.createElementNS(SVG_NS, "title");
    title.textContent = details.join("\n");
    rect.append(title);

    if (layer.is_metal && options.onSelectLayer) {
      rect.classList.add("selectable");
      rect.addEventListener("click", () => options.onSelectLayer?.(layer.name));
    }
    bandGroup.append(rect);
  }
  svg.append(bandGroup);

  // --- labels, spread apart so thin layers stay readable -------------------------
  const idealPositions = stackup.layers.map(
    (layer) => screenY(layer.y_top) + (layer.thickness * yScale) / 2,
  );
  const labelPositions = spreadLabels(
    idealPositions,
    MIN_LABEL_GAP,
    MARGIN.top,
    MARGIN.top + stackHeight,
  );

  const labelGroup = element("g", { class: "elevation-labels" });
  stackup.layers.forEach((layer, index) => {
    const bandY = idealPositions[index]!;
    const labelY = labelPositions[index]!;

    // Left column: layer name, with a leader line back to its band.
    labelGroup.append(
      element("polyline", {
        points: `${bandLeft - 6},${labelY} ${bandLeft - 3},${bandY} ${bandLeft},${bandY}`,
        class: "leader",
      }),
      text(
        bandLeft - 9,
        labelY,
        layer.name,
        "end",
        layer.is_metal ? "svg-label metal-label" : "svg-label",
      ),
    );

    // Right column: thickness, then Dk/Df where they exist.
    const right = bandLeft + BAND_WIDTH;
    const parts = [formatLength(layer.thickness, options.unit)];
    if (layer.dk !== null) {
      parts.push(`Dk ${layer.dk.toFixed(3)}`);
      if (layer.df !== null && layer.df > 0) parts.push(`Df ${layer.df.toFixed(4)}`);
    }
    labelGroup.append(
      element("polyline", {
        points: `${right},${bandY} ${right + 3},${bandY} ${right + 6},${labelY}`,
        class: "leader",
      }),
      text(right + 9, labelY, parts.join("   "), "start"),
    );
  });
  svg.append(labelGroup);

  // --- vertical scale bar, genuinely to scale ------------------------------------
  const scaleGroup = element("g", { class: "elevation-scale" });
  const barX = 26;
  const targetSpan = total / 4;
  const span = niceScaleValue(targetSpan);
  const pixels = span * yScale;
  const barTop = MARGIN.top;

  scaleGroup.append(
    element("line", {
      x1: barX,
      y1: barTop,
      x2: barX,
      y2: barTop + pixels,
      stroke: "currentColor",
      "stroke-width": 1.5,
    }),
    element("line", {
      x1: barX - 4,
      y1: barTop,
      x2: barX + 4,
      y2: barTop,
      stroke: "currentColor",
      "stroke-width": 1.2,
    }),
    element("line", {
      x1: barX - 4,
      y1: barTop + pixels,
      x2: barX + 4,
      y2: barTop + pixels,
      stroke: "currentColor",
      "stroke-width": 1.2,
    }),
    text(barX + 7, barTop + pixels / 2, formatLength(span, options.unit, 0), "start"),
  );
  svg.append(scaleGroup);

  // --- footer: what is and is not to scale --------------------------------------
  const footerY = MARGIN.top + stackHeight + 16;
  svg.append(
    text(
      bandLeft,
      footerY,
      `total ${formatLength(total, "mm", 4)} · ${stackup.copper_count} copper layers · ${stackup.layers.length} layers drawn`,
      "start",
    ),
    text(
      bandLeft + BAND_WIDTH + MARGIN.right - 10,
      footerY,
      "vertical: true relative scale · horizontal: not to scale",
      "end",
      "svg-label caveat",
    ),
  );

  host.append(svg);
}
