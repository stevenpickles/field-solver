/**
 * Tests for the cross-section SVG renderer, against a real DOM.
 *
 * These verify the drawing itself, not just the arithmetic under it: that every
 * region is emitted, that painting order puts conductors above dielectrics, that a
 * trapezoid's four vertices survive into the `points` attribute, and above all that
 * **both scale bars appear and the vertical exaggeration is stated on the drawing**.
 *
 * The last point is the one that matters most. Exaggerating the vertical axis is
 * mandatory to see 35 µm copper in a 2.4 mm-wide cross-section, but an exaggerated
 * drawing without that fact declared on its face is a misleading picture rather than
 * a useful one.
 */

import { beforeEach, describe, expect, it } from "vitest";
import { renderCrossSection, type RenderOptions } from "./crossSection";
import type { Conductor, CrossSectionResponse, Dielectric, Polygon } from "../api";

function polygon(vertices: [number, number][]): Polygon {
  return { vertices, area: 1e-9, centroid: [0, 0] };
}

/** A microstrip: trapezoidal trace over a plane, in prepreg, with mask. */
function sampleData(): CrossSectionResponse {
  const trace: Conductor = {
    name: "signal",
    role: "signal",
    polygon: polygon([
      [-88.5e-6, 1.575e-3],
      [88.5e-6, 1.575e-3],
      [74.5e-6, 1.635e-3],
      [-74.5e-6, 1.635e-3],
    ]),
    conductor: "gold 0.1 um / Ni-P 5 um / annealed copper",
    roughness: "Huray",
    is_causal_roughness: true,
    bottom_width: 177e-6,
    top_width: 149e-6,
    thickness: 60e-6,
  };
  const plane: Conductor = {
    name: "In1.Cu",
    role: "reference",
    polygon: polygon([
      [-1.2e-3, 1.42e-3],
      [1.2e-3, 1.42e-3],
      [1.2e-3, 1.455e-3],
      [-1.2e-3, 1.455e-3],
    ]),
    conductor: "annealed copper",
    roughness: "SmoothConductor",
    is_causal_roughness: true,
    bottom_width: 2.4e-3,
    top_width: 2.4e-3,
    thickness: 35e-6,
  };
  const prepreg: Dielectric = {
    name: "dielectric 1",
    polygon: polygon([
      [-1.2e-3, 1.455e-3],
      [1.2e-3, 1.455e-3],
      [1.2e-3, 1.575e-3],
      [-1.2e-3, 1.575e-3],
    ]),
    dk: 4.1739,
    df: 0.02049,
    dk_in_plane: 4.59,
    anisotropy_ratio: 1.1,
  };
  const mask: Dielectric = {
    name: "F.Mask",
    polygon: polygon([
      [-1.2e-3, 1.575e-3],
      [1.2e-3, 1.575e-3],
      [1.2e-3, 1.585e-3],
      [-1.2e-3, 1.585e-3],
    ]),
    dk: 3.5,
    df: 0.0,
    dk_in_plane: 3.5,
    anisotropy_ratio: 1.0,
  };

  return {
    name: "microstrip",
    structure: "microstrip",
    frequency: 1e10,
    n_signals: 1,
    bounds: [-1.2e-3, 1.42e-3, 1.2e-3, 1.645e-3],
    conductors: [trace, plane],
    dielectrics: [prepreg, mask],
    stackup: {
      name: "board",
      total_thickness: 1.62e-3,
      copper_count: 8,
      layers: [],
      notes: [],
    },
    warnings: [],
  };
}

const options: RenderOptions = {
  exaggeration: 6,
  unit: "um",
  showAnnotations: true,
  showGrid: true,
};

let host: HTMLElement;

beforeEach(() => {
  host = document.createElement("div");
  Object.defineProperty(host, "clientWidth", { value: 900, configurable: true });
  Object.defineProperty(host, "clientHeight", { value: 400, configurable: true });
  document.body.replaceChildren(host);
});

describe("renderCrossSection", () => {
  it("emits one polygon per region", () => {
    renderCrossSection(host, sampleData(), options);
    // 2 conductors + 2 dielectrics
    expect(host.querySelectorAll("polygon")).toHaveLength(4);
  });

  it("paints dielectrics first so conductors stay visible on top", () => {
    renderCrossSection(host, sampleData(), options);
    const groups = [...host.querySelectorAll("g")].map((g) => g.getAttribute("class"));

    const dielectricIndex = groups.indexOf("layer-dielectrics");
    const referenceIndex = groups.indexOf("layer-references");
    const signalIndex = groups.indexOf("layer-signals");

    expect(dielectricIndex).toBeGreaterThanOrEqual(0);
    expect(dielectricIndex).toBeLessThan(referenceIndex);
    expect(referenceIndex).toBeLessThan(signalIndex);
  });

  it("preserves all four vertices of a trapezoidal trace", () => {
    renderCrossSection(host, sampleData(), options);
    const signal = host.querySelector(".layer-signals polygon");
    const points = signal?.getAttribute("points")?.trim().split(/\s+/) ?? [];
    expect(points).toHaveLength(4);
  });

  it("draws the trace narrower at the top, matching the etch taper", () => {
    renderCrossSection(host, sampleData(), options);
    const points = host
      .querySelector(".layer-signals polygon")!
      .getAttribute("points")!
      .trim()
      .split(/\s+/)
      .map((pair) => pair.split(",").map(Number) as [number, number]);

    // SVG y grows downward, so the smaller y values are the top of the trace.
    const sorted = [...points].sort((a, b) => a[1] - b[1]);
    const topPair = sorted.slice(0, 2).map((p) => p[0]);
    const bottomPair = sorted.slice(2).map((p) => p[0]);

    const topWidth = Math.abs(topPair[0]! - topPair[1]!);
    const bottomWidth = Math.abs(bottomPair[0]! - bottomPair[1]!);
    expect(topWidth).toBeLessThan(bottomWidth);
  });

  it("draws both scale bars, because the two axes have different scales", () => {
    renderCrossSection(host, sampleData(), options);
    const bars = host.querySelector(".scale-bars");
    expect(bars).not.toBeNull();

    const lines = [...bars!.querySelectorAll("line")];
    const horizontal = lines.filter(
      (line) =>
        line.getAttribute("y1") === line.getAttribute("y2") &&
        line.getAttribute("x1") !== line.getAttribute("x2"),
    );
    const vertical = lines.filter(
      (line) =>
        line.getAttribute("x1") === line.getAttribute("x2") &&
        line.getAttribute("y1") !== line.getAttribute("y2"),
    );
    expect(horizontal.length).toBeGreaterThan(0);
    expect(vertical.length).toBeGreaterThan(0);
  });

  it("states the vertical exaggeration on the drawing", () => {
    renderCrossSection(host, sampleData(), options);
    const text = host.textContent ?? "";
    expect(text).toMatch(/vertical exaggeration 6\.0x/);
  });

  it("says 'true scale' when nothing is exaggerated", () => {
    renderCrossSection(host, sampleData(), { ...options, exaggeration: 1 });
    expect(host.textContent).toMatch(/true scale/);
  });

  it("puts the region details in a tooltip, including the etch taper", () => {
    renderCrossSection(host, sampleData(), options);
    const titles = [...host.querySelectorAll("title")].map((t) => t.textContent ?? "");

    const signalTitle = titles.find((text) => text.startsWith("signal"));
    expect(signalTitle).toContain("bottom width 177.00 µm");
    expect(signalTitle).toContain("top width    149.00 µm");
    expect(signalTitle).toMatch(/etch taper\s+28\.00 µm \(15\.8% of width\)/);
  });

  it("reports anisotropy in the dielectric tooltip only when present", () => {
    renderCrossSection(host, sampleData(), options);
    const titles = [...host.querySelectorAll("title")].map((t) => t.textContent ?? "");

    const prepreg = titles.find((text) => text.startsWith("dielectric 1"));
    expect(prepreg).toContain("in-plane Dk 4.5900");

    const mask = titles.find((text) => text.startsWith("F.Mask"));
    expect(mask).not.toContain("in-plane");
  });

  it("flags a non-causal roughness model in the tooltip", () => {
    const data = sampleData();
    data.conductors[0]!.is_causal_roughness = false;
    data.conductors[0]!.roughness = "HammerstadJensen";

    renderCrossSection(host, data, options);
    const titles = [...host.querySelectorAll("title")].map((t) => t.textContent ?? "");
    expect(titles.some((text) => text.includes("NOT causal"))).toBe(true);
  });

  it("omits annotations and grid when switched off", () => {
    renderCrossSection(host, sampleData(), {
      ...options,
      showAnnotations: false,
      showGrid: false,
    });
    expect(host.querySelector(".annotations")).toBeNull();
    expect(host.querySelector(".grid")).toBeNull();
    // Scale bars are never optional.
    expect(host.querySelector(".scale-bars")).not.toBeNull();
  });

  it("annotates both faces and the thickness of the signal conductor", () => {
    renderCrossSection(host, sampleData(), options);
    const dimensions = [...host.querySelectorAll(".dimension")];
    // bottom width, top width, thickness
    expect(dimensions.length).toBeGreaterThanOrEqual(3);

    const labels = dimensions.map((node) => node.querySelector("text")?.textContent);
    expect(labels).toContain("177.00 µm");
    expect(labels).toContain("149.00 µm");
    expect(labels).toContain("60.00 µm");
  });

  it("does not annotate reference planes, which would only add clutter", () => {
    renderCrossSection(host, sampleData(), options);
    const labels = [...host.querySelectorAll(".dimension text")].map((n) => n.textContent);
    expect(labels).not.toContain("2400.00 µm");
  });

  it("re-renders cleanly rather than accumulating drawings", () => {
    renderCrossSection(host, sampleData(), options);
    renderCrossSection(host, sampleData(), options);
    expect(host.querySelectorAll("svg")).toHaveLength(1);
    expect(host.querySelectorAll("polygon")).toHaveLength(4);
  });

  it("shades dielectrics by permittivity", () => {
    renderCrossSection(host, sampleData(), options);
    const fills = [...host.querySelectorAll(".layer-dielectrics polygon")].map((node) =>
      node.getAttribute("fill"),
    );
    // Two different Dk values must produce two different fills.
    expect(new Set(fills).size).toBe(2);
  });

  it("switches display units throughout", () => {
    renderCrossSection(host, sampleData(), { ...options, unit: "mil" });
    const labels = [...host.querySelectorAll(".dimension text")].map((n) => n.textContent);
    // 177 µm is 6.97 mil.
    expect(labels.some((text) => text?.includes("mil"))).toBe(true);
    expect(labels).toContain("6.97 mil");
  });

  it("carries an accessible label", () => {
    renderCrossSection(host, sampleData(), options);
    const svg = host.querySelector("svg");
    expect(svg?.getAttribute("role")).toBe("img");
    expect(svg?.getAttribute("aria-label")).toContain("microstrip");
  });
});
