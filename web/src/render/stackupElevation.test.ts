/**
 * Tests for the full-stackup elevation.
 *
 * The claim this view makes is that heights are in **true proportion to actual
 * thicknesses**, so that is what gets pinned hardest: the ratio of any two drawn
 * band heights must equal the ratio of their real thicknesses, exactly. If that ever
 * drifts — by clamping a thin layer to a minimum height, say — the view stops being
 * checkable against a fabrication drawing, which is its entire purpose.
 */

import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderStackupElevation, spreadLabels } from "./stackupElevation";
import type { Layer, StackupResponse } from "../api";

function layer(
  name: string,
  kind: string,
  isMetal: boolean,
  thickness: number,
  yBottom: number,
  dk: number | null = null,
  df: number | null = null,
): Layer {
  return {
    name,
    kind,
    is_metal: isMetal,
    thickness,
    y_bottom: yBottom,
    y_top: yBottom + thickness,
    dk,
    df,
    material: isMetal ? "annealed copper" : null,
  };
}

/**
 * A 4-layer 1.6 mm board, top first, with a deliberately wide thickness range:
 * 10 um mask against a 1000 um core is 100:1, the regime where a naive renderer
 * would be tempted to clamp.
 */
function sampleStackup(): StackupResponse {
  const layers: Layer[] = [
    layer("F.Mask", "soldermask", false, 10e-6, 1.59e-3, 3.5, 0.0),
    layer("F.Cu", "copper", true, 35e-6, 1.555e-3),
    layer("prepreg1", "prepreg", false, 200e-6, 1.355e-3, 4.3, 0.02),
    layer("In1.Cu", "copper", true, 35e-6, 1.32e-3),
    layer("core", "core", false, 1000e-6, 0.32e-3, 4.6, 0.018),
    layer("In2.Cu", "copper", true, 35e-6, 0.285e-3),
    layer("prepreg2", "prepreg", false, 200e-6, 0.085e-3, 4.3, 0.02),
    layer("B.Cu", "copper", true, 35e-6, 0.05e-3),
    layer("B.Mask", "soldermask", false, 10e-6, 0.04e-3, 3.5, 0.0),
  ];
  // y coordinates above are illustrative; normalise them so the stack tiles exactly.
  let y = 0;
  for (let index = layers.length - 1; index >= 0; index -= 1) {
    const entry = layers[index]!;
    entry.y_bottom = y;
    entry.y_top = y + entry.thickness;
    y = entry.y_top;
  }

  return {
    name: "test-4L",
    total_thickness: y,
    copper_count: 4,
    layers,
    notes: [],
  };
}

const options = { unit: "um" as const, height: 700, highlightLayer: "In1.Cu" };

let host: HTMLElement;

beforeEach(() => {
  host = document.createElement("div");
  document.body.replaceChildren(host);
});

function bandHeights(): Map<string, number> {
  const rects = [...host.querySelectorAll("rect.band")];
  const heights = new Map<string, number>();
  rects.forEach((rect, index) => {
    const name = rect.querySelector("title")?.textContent?.split(" ")[0] ?? String(index);
    heights.set(name, Number(rect.getAttribute("height")));
  });
  return heights;
}

describe("renderStackupElevation", () => {
  it("draws every layer, not just those near the signal layer", () => {
    const stackup = sampleStackup();
    renderStackupElevation(host, stackup, options);
    expect(host.querySelectorAll("rect.band")).toHaveLength(stackup.layers.length);
  });

  it("draws heights in true proportion to actual thicknesses", () => {
    const stackup = sampleStackup();
    renderStackupElevation(host, stackup, options);
    const heights = bandHeights();

    // The core is 100x the mask, and 5x a prepreg ply. Both ratios must hold exactly.
    expect(heights.get("core")! / heights.get("F.Mask")!).toBeCloseTo(
      1000e-6 / 10e-6,
      6,
    );
    expect(heights.get("core")! / heights.get("prepreg1")!).toBeCloseTo(
      1000e-6 / 200e-6,
      6,
    );
    expect(heights.get("F.Cu")! / heights.get("prepreg1")!).toBeCloseTo(
      35e-6 / 200e-6,
      6,
    );
  });

  it("uses one scale for every layer, with no per-layer adjustment", () => {
    const stackup = sampleStackup();
    renderStackupElevation(host, stackup, options);
    const heights = bandHeights();

    const scales = stackup.layers.map(
      (entry) => heights.get(entry.name)! / entry.thickness,
    );
    const first = scales[0]!;
    for (const scale of scales) {
      expect(scale).toBeCloseTo(first, 6);
    }
  });

  it("does not clamp thin layers to a minimum visible height", () => {
    // A 10 um mask on a 1.6 mm board at 700 px is ~4.4 px. Rounding it up to
    // something comfortable would break proportionality, which is the one thing
    // this view promises.
    const stackup = sampleStackup();
    renderStackupElevation(host, stackup, options);
    const heights = bandHeights();
    const expected = (700 * 10e-6) / stackup.total_thickness;
    expect(heights.get("F.Mask")!).toBeCloseTo(expected, 4);
    expect(heights.get("F.Mask")!).toBeLessThan(6);
  });

  it("tiles the stack without gaps or overlaps", () => {
    const stackup = sampleStackup();
    renderStackupElevation(host, stackup, options);

    const rects = [...host.querySelectorAll("rect.band")].map((rect) => ({
      y: Number(rect.getAttribute("y")),
      height: Number(rect.getAttribute("height")),
    }));
    for (let index = 0; index < rects.length - 1; index += 1) {
      const current = rects[index]!;
      const next = rects[index + 1]!;
      expect(current.y + current.height).toBeCloseTo(next.y, 4);
    }
  });

  it("spans the requested drawing height", () => {
    const stackup = sampleStackup();
    renderStackupElevation(host, stackup, { ...options, height: 500 });
    const heights = [...bandHeights().values()].reduce((sum, value) => sum + value, 0);
    expect(heights).toBeCloseTo(500, 3);
  });

  it("orders bands top-first, matching the stackup and a fabrication drawing", () => {
    const stackup = sampleStackup();
    renderStackupElevation(host, stackup, options);
    const names = [...host.querySelectorAll("rect.band title")].map(
      (title) => title.textContent?.split(" ")[0],
    );
    expect(names[0]).toBe("F.Mask");
    expect(names[names.length - 1]).toBe("B.Mask");
  });

  it("states that the vertical axis is true and the horizontal is not", () => {
    renderStackupElevation(host, sampleStackup(), options);
    const content = host.textContent ?? "";
    expect(content).toContain("vertical: true relative scale");
    expect(content).toContain("horizontal: not to scale");
  });

  it("draws a vertical scale bar with a round value", () => {
    renderStackupElevation(host, sampleStackup(), options);
    const scale = host.querySelector(".elevation-scale");
    expect(scale).not.toBeNull();
    const label = scale!.querySelector("text")?.textContent ?? "";
    // niceScaleValue rounds to 1, 2 or 5 times a power of ten.
    expect(label).toMatch(/^(1|2|5|10|20|50|100|200|500|1000|2000)\s?µm$/);
  });

  it("reports the total thickness and layer counts", () => {
    const stackup = sampleStackup();
    renderStackupElevation(host, stackup, options);
    const content = host.textContent ?? "";
    expect(content).toContain("4 copper layers");
    expect(content).toContain(`${stackup.layers.length} layers drawn`);
    expect(content).toMatch(/total 1\.5\d{2}0 mm/);
  });

  it("highlights the nominated layer and only that one", () => {
    renderStackupElevation(host, sampleStackup(), options);
    const highlighted = [...host.querySelectorAll("rect.band.highlighted")];
    expect(highlighted).toHaveLength(1);
    expect(highlighted[0]!.querySelector("title")?.textContent).toContain("In1.Cu");
  });

  it("makes copper layers clickable and dielectrics not", () => {
    const onSelectLayer = vi.fn();
    renderStackupElevation(host, sampleStackup(), { ...options, onSelectLayer });

    const selectable = [...host.querySelectorAll("rect.band.selectable")];
    expect(selectable).toHaveLength(4); // the four copper layers

    const names = selectable.map((rect) => rect.querySelector("title")?.textContent);
    expect(names.every((name) => name?.includes("copper"))).toBe(true);

    (selectable[0] as SVGElement).dispatchEvent(new Event("click"));
    expect(onSelectLayer).toHaveBeenCalledWith("F.Cu");
  });

  it("puts thickness, position and material data in the tooltip", () => {
    renderStackupElevation(host, sampleStackup(), options);
    const titles = [...host.querySelectorAll("title")].map((node) => node.textContent ?? "");

    const core = titles.find((entry) => entry.startsWith("core"));
    expect(core).toContain("thickness 1000.00 µm");
    expect(core).toContain("Dk 4.6000");
    expect(core).toContain("Df 0.01800");
    expect(core).toMatch(/y \d+\.\d+ µm to \d+\.\d+ µm/);
  });

  it("labels every layer on both sides", () => {
    const stackup = sampleStackup();
    renderStackupElevation(host, stackup, options);
    const labels = [...host.querySelectorAll(".elevation-labels text")];
    // One name label plus one data label per layer.
    expect(labels.length).toBe(stackup.layers.length * 2);
    expect(labels.map((node) => node.textContent)).toContain("F.Mask");
  });

  it("draws leader lines so labels can sit clear of thin bands", () => {
    const stackup = sampleStackup();
    renderStackupElevation(host, stackup, options);
    expect(host.querySelectorAll(".elevation-labels polyline").length).toBe(
      stackup.layers.length * 2,
    );
  });

  it("switches display units", () => {
    renderStackupElevation(host, sampleStackup(), { ...options, unit: "mil" });
    expect(host.textContent).toContain("mil");
    expect(host.textContent).not.toContain("µm");
  });

  it("re-renders cleanly instead of accumulating", () => {
    const stackup = sampleStackup();
    renderStackupElevation(host, stackup, options);
    renderStackupElevation(host, stackup, options);
    expect(host.querySelectorAll("svg")).toHaveLength(1);
    expect(host.querySelectorAll("rect.band")).toHaveLength(stackup.layers.length);
  });

  it("handles an empty stackup without throwing", () => {
    renderStackupElevation(
      host,
      { name: "empty", total_thickness: 0, copper_count: 0, layers: [], notes: [] },
      options,
    );
    expect(host.textContent).toContain("no layers");
  });

  it("carries an accessible label naming the scale convention", () => {
    renderStackupElevation(host, sampleStackup(), options);
    const label = host.querySelector("svg")?.getAttribute("aria-label") ?? "";
    expect(label).toContain("true relative thickness");
    expect(label).toContain("9 layers");
  });
});

describe("spreadLabels", () => {
  it("leaves well-separated labels where they are", () => {
    const ideal = [10, 40, 70];
    expect(spreadLabels(ideal, 13, 0, 100)).toEqual(ideal);
  });

  it("pushes crowded labels apart to the minimum gap", () => {
    // Three layers only 4 px apart, as a 10 um mask beside 35 um copper would be.
    const spread = spreadLabels([50, 54, 58], 13, 0, 200);
    for (let index = 0; index < spread.length - 1; index += 1) {
      expect(spread[index + 1]! - spread[index]!).toBeGreaterThanOrEqual(13 - 1e-9);
    }
  });

  it("keeps labels within bounds by sweeping back up when they overflow", () => {
    const spread = spreadLabels([90, 92, 94, 96], 13, 0, 100);
    expect(Math.min(...spread)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...spread)).toBeLessThanOrEqual(100 + 1e-9);
    for (let index = 0; index < spread.length - 1; index += 1) {
      expect(spread[index + 1]! - spread[index]!).toBeGreaterThanOrEqual(13 - 1e-9);
    }
  });

  it("preserves order, so leaders never cross", () => {
    const spread = spreadLabels([5, 6, 7, 60, 61], 13, 0, 200);
    const sorted = [...spread].sort((a, b) => a - b);
    expect(spread).toEqual(sorted);
  });

  it("handles a single label and an empty list", () => {
    expect(spreadLabels([50], 13, 0, 100)).toEqual([50]);
    expect(spreadLabels([], 13, 0, 100)).toEqual([]);
  });
});
