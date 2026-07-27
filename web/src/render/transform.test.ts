/**
 * Tests for the coordinate transform and display formatting.
 *
 * The rendering itself is verified by eye, but the arithmetic under it is not: a
 * flipped y axis draws the board upside down (invisible for a symmetric stripline),
 * and a unit slip of 25.4 looks entirely plausible on screen. Both are pinned here.
 */

import { describe, expect, it } from "vitest";
import { Transform, boundsFromTuple, padBounds } from "./transform";
import {
  formatFieldValue,
  formatFrequency,
  formatLength,
  fromUnit,
  niceScaleValue,
  toUnit,
} from "../format";

const viewport = { width: 1000, height: 400, padding: 50 };

// A realistic microstrip extent: 2.4 mm wide, 0.225 mm tall.
const bounds = { xMin: -1.2e-3, yMin: 1.42e-3, xMax: 1.2e-3, yMax: 1.645e-3 };

describe("Transform", () => {
  it("fills the available width", () => {
    const transform = Transform.fit(bounds, viewport, 1);
    expect(transform.screenX(bounds.xMin)).toBeCloseTo(viewport.padding, 6);
    expect(transform.screenX(bounds.xMax)).toBeCloseTo(viewport.width - viewport.padding, 6);
  });

  it("flips the y axis, because the solver measures y upward and SVG measures it down", () => {
    const transform = Transform.fit(bounds, viewport, 1);
    const topOfBoard = transform.screenY(bounds.yMax);
    const bottomOfBoard = transform.screenY(bounds.yMin);

    expect(topOfBoard).toBeLessThan(bottomOfBoard);
    expect(topOfBoard).toBeCloseTo(viewport.padding, 6);
  });

  it("applies exaggeration to y only", () => {
    const plain = Transform.fit(bounds, viewport, 1);
    const stretched = Transform.fit(bounds, viewport, 8);

    expect(stretched.xScale).toBeCloseTo(plain.xScale, 9);
    expect(stretched.yScale).toBeCloseTo(plain.yScale * 8, 6);
    expect(stretched.appliedExaggeration).toBeCloseTo(8, 6);
  });

  it("is true to scale at exaggeration 1", () => {
    const transform = Transform.fit(bounds, viewport, 1);
    expect(transform.appliedExaggeration).toBeCloseTo(1, 9);
  });

  it("round-trips model coordinates through screen space", () => {
    const transform = Transform.fit(bounds, viewport, 6);
    for (const x of [bounds.xMin, 0, 3.1e-4, bounds.xMax]) {
      expect(transform.modelX(transform.screenX(x))).toBeCloseTo(x, 12);
    }
    for (const y of [bounds.yMin, 1.5e-3, bounds.yMax]) {
      expect(transform.modelY(transform.screenY(y))).toBeCloseTo(y, 12);
    }
  });

  it("reports the exaggeration that would fill the viewport", () => {
    const exaggeration = Transform.exaggerationToFill(bounds, viewport);
    const transform = Transform.fit(bounds, viewport, exaggeration);
    const size = transform.drawnSize;

    expect(size.height).toBeCloseTo(viewport.height, 6);
    // A 10:1 extent in a 2.5:1 viewport needs meaningful stretching.
    expect(exaggeration).toBeGreaterThan(1);
  });

  it("survives a degenerate span without dividing by zero", () => {
    const flat = { xMin: 0, xMax: 0, yMin: 0, yMax: 0 };
    const transform = Transform.fit(flat, viewport, 4);
    expect(Number.isFinite(transform.screenX(0))).toBe(true);
    expect(Number.isFinite(transform.screenY(0))).toBe(true);
    expect(Transform.exaggerationToFill(flat, viewport)).toBe(1);
  });

  it("emits SVG points in screen space", () => {
    const transform = Transform.fit(bounds, viewport, 1);
    const points = transform.polygonPoints([
      [bounds.xMin, bounds.yMin],
      [bounds.xMax, bounds.yMin],
    ]);
    const parts = points.split(" ");
    expect(parts).toHaveLength(2);
    expect(Number(parts[0]!.split(",")[0])).toBeCloseTo(viewport.padding, 1);
  });
});

describe("padBounds", () => {
  it("expands symmetrically by a fraction of the span", () => {
    const padded = padBounds({ xMin: 0, xMax: 10, yMin: 0, yMax: 4 }, 0.1);
    expect(padded.xMin).toBeCloseTo(-1, 9);
    expect(padded.xMax).toBeCloseTo(11, 9);
    expect(padded.yMin).toBeCloseTo(-0.4, 9);
    expect(padded.yMax).toBeCloseTo(4.4, 9);
  });
});

describe("boundsFromTuple", () => {
  it("maps the API tuple in the documented order", () => {
    expect(boundsFromTuple([1, 2, 3, 4])).toEqual({
      xMin: 1,
      yMin: 2,
      xMax: 3,
      yMax: 4,
    });
  });
});

describe("length formatting", () => {
  it("converts metres to each display unit correctly", () => {
    expect(formatLength(35e-6, "um")).toBe("35.00 µm");
    expect(formatLength(1.6e-3, "mm", 3)).toBe("1.600 mm");
    // 5 mil is exactly 127 µm; a factor-of-25.4 slip would be caught here.
    expect(formatLength(127e-6, "mil")).toBe("5.00 mil");
  });

  it("round-trips through toUnit and fromUnit", () => {
    for (const unit of ["mm", "um", "mil"] as const) {
      for (const metres of [35e-6, 127e-6, 1.6e-3]) {
        expect(fromUnit(toUnit(metres, unit), unit)).toBeCloseTo(metres, 15);
      }
    }
  });

  it("agrees with the exact inch definition", () => {
    expect(toUnit(25.4e-6, "mil")).toBeCloseTo(1, 12);
    expect(fromUnit(1000, "mil")).toBeCloseTo(0.0254, 15);
  });
});

describe("frequency formatting", () => {
  it("picks an engineering prefix and trims trailing zeros", () => {
    expect(formatFrequency(1e9)).toBe("1 GHz");
    expect(formatFrequency(2.5e9)).toBe("2.5 GHz");
    expect(formatFrequency(1e8)).toBe("100 MHz");
    expect(formatFrequency(1e6)).toBe("1 MHz");
    expect(formatFrequency(1e3)).toBe("1 kHz");
    expect(formatFrequency(50)).toBe("50 Hz");
  });
});

describe("niceScaleValue", () => {
  it("returns 1, 2 or 5 times a power of ten so a scale bar can be counted", () => {
    expect(niceScaleValue(13.7)).toBe(10);
    expect(niceScaleValue(0.0000137)).toBe(0.00001);
    expect(niceScaleValue(3)).toBe(2);
    expect(niceScaleValue(6)).toBe(5);
    expect(niceScaleValue(9)).toBe(10);
    expect(niceScaleValue(1)).toBe(1);
  });

  it("never returns zero or a non-finite value", () => {
    for (const input of [0, -5, NaN, Infinity]) {
      const value = niceScaleValue(input);
      expect(Number.isFinite(value)).toBe(true);
      expect(value).toBeGreaterThan(0);
    }
  });
});

describe("formatFieldValue", () => {
  it("strips binary floating-point noise from form values", () => {
    // Regression: the CPWG gap field displayed "152.39999999999998" because
    // 152.4e-6 metres does not round-trip cleanly through micrometres.
    expect(formatFieldValue(toUnit(152.4e-6, "um"))).toBe("152.4");
    expect(formatFieldValue(toUnit(127e-6, "um"))).toBe("127");
    expect(formatFieldValue(toUnit(0.5e-6, "um"))).toBe("0.5");
  });

  it("keeps values that are genuinely precise", () => {
    expect(formatFieldValue(2.5)).toBe("2.5");
    expect(formatFieldValue(34.798)).toBe("34.798");
  });

  it("returns an empty string for non-finite input", () => {
    expect(formatFieldValue(NaN)).toBe("");
    expect(formatFieldValue(Infinity)).toBe("");
  });
});
