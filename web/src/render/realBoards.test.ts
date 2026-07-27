/**
 * Renderer tests against **real board data**.
 *
 * The fixtures are the exact JSON the Python API produces for two boards from the
 * user's own projects — an 8-layer KiCad board and a 4-layer Altium one — captured by
 * calling `/api/stackup`. Synthetic fixtures test the renderer against my own
 * assumptions; these test it against what the backend actually sends, including the
 * awkward parts: 17 layers with a 24:1 thickness spread, a 10 µm solder mask, and
 * Altium's long generated dielectric names.
 *
 * Regenerate them with:
 *
 *     python -c "..."   # see the commit that added this file
 */

import { describe, expect, it, beforeEach } from "vitest";
import { renderStackupElevation } from "./stackupElevation";
import type { StackupResponse } from "../api";
import jetson from "./__fixtures__/jetson-stackup.json";
import commsV4 from "./__fixtures__/comms-v4-stackup.json";

const boards: [string, StackupResponse][] = [
  ["jetson 8-layer (KiCad)", jetson as StackupResponse],
  ["comms-v4 4-layer (Altium)", commsV4 as StackupResponse],
];

let host: HTMLElement;

beforeEach(() => {
  host = document.createElement("div");
  document.body.replaceChildren(host);
});

describe.each(boards)("%s", (_name, stackup) => {
  const options = { unit: "um" as const, height: 700, highlightLayer: null };

  it("draws every layer the importer produced", () => {
    renderStackupElevation(host, stackup, options);
    expect(host.querySelectorAll("rect.band")).toHaveLength(stackup.layers.length);
  });

  it("keeps a single true scale across the whole real stackup", () => {
    renderStackupElevation(host, stackup, options);
    const rects = [...host.querySelectorAll("rect.band")];

    const scales = rects.map((rect, index) => {
      const height = Number(rect.getAttribute("height"));
      return height / stackup.layers[index]!.thickness;
    });
    const first = scales[0]!;
    for (const scale of scales) {
      expect(scale / first).toBeCloseTo(1, 6);
    }
  });

  it("reproduces the real total thickness in drawn pixels", () => {
    renderStackupElevation(host, stackup, options);
    const total = [...host.querySelectorAll("rect.band")]
      .map((rect) => Number(rect.getAttribute("height")))
      .reduce((sum, value) => sum + value, 0);
    expect(total).toBeCloseTo(700, 2);
  });

  it("tiles from the real y coordinates without gaps", () => {
    renderStackupElevation(host, stackup, options);
    const rects = [...host.querySelectorAll("rect.band")].map((rect) => ({
      y: Number(rect.getAttribute("y")),
      height: Number(rect.getAttribute("height")),
    }));
    for (let index = 0; index < rects.length - 1; index += 1) {
      expect(rects[index]!.y + rects[index]!.height).toBeCloseTo(rects[index + 1]!.y, 3);
    }
  });

  it("keeps every label inside the drawing and in order", () => {
    renderStackupElevation(host, stackup, options);
    const svg = host.querySelector("svg")!;
    const svgHeight = Number(svg.getAttribute("height"));

    const labelYs = [...host.querySelectorAll(".elevation-labels text")]
      .filter((node) => node.getAttribute("text-anchor") === "end")
      .map((node) => Number(node.getAttribute("y")));

    expect(labelYs).toHaveLength(stackup.layers.length);
    for (const y of labelYs) {
      expect(y).toBeGreaterThanOrEqual(0);
      expect(y).toBeLessThanOrEqual(svgHeight);
    }
    // Order preserved means leader lines never cross.
    expect(labelYs).toEqual([...labelYs].sort((a, b) => a - b));
  });

  it("makes exactly the copper layers selectable", () => {
    renderStackupElevation(host, stackup, {
      ...options,
      onSelectLayer: () => {},
    });
    expect(host.querySelectorAll("rect.band.selectable")).toHaveLength(
      stackup.copper_count,
    );
  });

  it("declares its scale convention", () => {
    renderStackupElevation(host, stackup, options);
    expect(host.textContent).toContain("vertical: true relative scale");
    expect(host.textContent).toContain("horizontal: not to scale");
  });

  it("stays legible at the smallest offered drawing height", () => {
    renderStackupElevation(host, stackup, { ...options, height: 300 });
    const heights = [...host.querySelectorAll("rect.band")].map((rect) =>
      Number(rect.getAttribute("height")),
    );
    // Even the thinnest real layer must be drawn, not collapsed away.
    expect(Math.min(...heights)).toBeGreaterThan(0.5);
  });
});

describe("real-board specifics", () => {
  it("draws the jetson board's 10 um mask about 4 px tall at 700 px", () => {
    // 10 µm of 1620 µm is 0.62%, the worst case among the reference boards. It must
    // come out genuinely thin rather than clamped up to something comfortable.
    renderStackupElevation(host, jetson as StackupResponse, {
      unit: "um",
      height: 700,
      highlightLayer: null,
    });
    const rects = [...host.querySelectorAll("rect.band")];
    const mask = rects.find((rect) =>
      rect.querySelector("title")?.textContent?.startsWith("F.Mask"),
    )!;
    const height = Number(mask.getAttribute("height"));
    expect(height).toBeGreaterThan(3.5);
    expect(height).toBeLessThan(5.5);
  });

  it("handles Altium's long generated dielectric names without dropping labels", () => {
    // The Altium importer names dielectrics after the layers they separate, e.g.
    // "L2-GND/L3-3.3V-GND FR370HR", which is far longer than a KiCad name.
    const stackup = commsV4 as StackupResponse;
    renderStackupElevation(host, stackup, {
      unit: "um",
      height: 700,
      highlightLayer: null,
    });
    const names = [...host.querySelectorAll(".elevation-labels text")]
      .filter((node) => node.getAttribute("text-anchor") === "end")
      .map((node) => node.textContent);

    expect(names).toHaveLength(stackup.layers.length);
    expect(names.some((name) => name!.includes("/"))).toBe(true);
  });

  it("shows the 45.6 mil core dominating the comms-v4 board", () => {
    const stackup = commsV4 as StackupResponse;
    renderStackupElevation(host, stackup, {
      unit: "mil",
      height: 700,
      highlightLayer: null,
    });
    const rects = [...host.querySelectorAll("rect.band")];
    const heights = rects.map((rect) => Number(rect.getAttribute("height")));
    const tallest = Math.max(...heights);

    // The core is 1158 µm of a 1527 µm board, so it must occupy about three
    // quarters of the drawing.
    expect(tallest / 700).toBeGreaterThan(0.7);
  });
});
