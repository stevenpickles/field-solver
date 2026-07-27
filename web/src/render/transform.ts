/**
 * Coordinate transform from the solver's cross-section frame to screen space.
 *
 * Two things make this non-trivial enough to unit test.
 *
 * **Independent x and y scaling is mandatory, not a convenience.** A realistic
 * cross-section is around 2.4 mm wide and 0.2 mm tall — a 12:1 aspect ratio — and
 * within it the copper is 35 µm thick, another 7:1 down. Drawn to a single isotropic
 * scale the conductors collapse to invisible slivers. So the vertical axis is
 * exaggerated, and because the two axes then differ, **both need their own scale
 * bar** or the picture is actively misleading.
 *
 * **The y axis flips.** The solver has y increasing upward, as physics does; SVG has
 * y increasing downward. Getting this wrong renders the board upside down, which is
 * obvious for a microstrip and not at all obvious for a symmetric stripline.
 */

export interface Bounds {
  xMin: number;
  yMin: number;
  xMax: number;
  yMax: number;
}

export interface Viewport {
  width: number;
  height: number;
  padding: number;
}

export class Transform {
  readonly xScale: number;
  readonly yScale: number;

  private constructor(
    readonly bounds: Bounds,
    readonly viewport: Viewport,
    xScale: number,
    yScale: number,
  ) {
    this.xScale = xScale;
    this.yScale = yScale;
  }

  /**
   * Fit `bounds` to the viewport width, exaggerating the vertical axis.
   *
   * The x axis always fills the available width. The y scale is then `exaggeration`
   * times the x scale, so `exaggeration === 1` is a true-to-scale drawing and larger
   * values stretch the vertical so thin copper becomes visible. Height is whatever
   * results — the caller sizes its SVG from {@link drawnSize} and scrolls if needed,
   * which is preferable to silently clamping and quietly changing the aspect ratio
   * the scale bars are reporting.
   */
  static fit(bounds: Bounds, viewport: Viewport, exaggeration = 1): Transform {
    const spanX = bounds.xMax - bounds.xMin;
    const usableWidth = Math.max(viewport.width - 2 * viewport.padding, 1);

    // A degenerate span would divide by zero; fall back to a unit scale.
    const xScale = spanX > 0 ? usableWidth / spanX : 1;
    const yScale = xScale * Math.max(exaggeration, Number.MIN_VALUE);

    return new Transform(bounds, viewport, xScale, yScale);
  }

  /**
   * The exaggeration that would make the drawing exactly fill the viewport in both
   * directions — a sensible default for a first look.
   */
  static exaggerationToFill(bounds: Bounds, viewport: Viewport): number {
    const spanX = bounds.xMax - bounds.xMin;
    const spanY = bounds.yMax - bounds.yMin;
    if (!(spanX > 0) || !(spanY > 0)) {
      return 1;
    }
    const usableWidth = Math.max(viewport.width - 2 * viewport.padding, 1);
    const usableHeight = Math.max(viewport.height - 2 * viewport.padding, 1);
    return usableHeight / spanY / (usableWidth / spanX);
  }

  /** Vertical exaggeration actually applied, as the ratio of the two scales. */
  get appliedExaggeration(): number {
    return this.yScale / this.xScale;
  }

  /** Model x [m] to screen x [px]. */
  screenX(x: number): number {
    return this.viewport.padding + (x - this.bounds.xMin) * this.xScale;
  }

  /**
   * Model y [m] to screen y [px], flipping the axis.
   *
   * The solver's y increases upward; SVG's increases downward.
   */
  screenY(y: number): number {
    const drawnHeight = (this.bounds.yMax - this.bounds.yMin) * this.yScale;
    return this.viewport.padding + drawnHeight - (y - this.bounds.yMin) * this.yScale;
  }

  /** Screen x [px] back to model x [m]. */
  modelX(screenX: number): number {
    return this.bounds.xMin + (screenX - this.viewport.padding) / this.xScale;
  }

  /** Screen y [px] back to model y [m]. */
  modelY(screenY: number): number {
    const drawnHeight = (this.bounds.yMax - this.bounds.yMin) * this.yScale;
    return (
      this.bounds.yMin + (this.viewport.padding + drawnHeight - screenY) / this.yScale
    );
  }

  /** Total drawn size in pixels, for sizing the SVG canvas. */
  get drawnSize(): { width: number; height: number } {
    return {
      width: (this.bounds.xMax - this.bounds.xMin) * this.xScale + 2 * this.viewport.padding,
      height:
        (this.bounds.yMax - this.bounds.yMin) * this.yScale + 2 * this.viewport.padding,
    };
  }

  /** Convert a polygon's model vertices into an SVG `points` attribute. */
  polygonPoints(vertices: [number, number][]): string {
    return vertices
      .map(([x, y]) => `${this.screenX(x).toFixed(2)},${this.screenY(y).toFixed(2)}`)
      .join(" ");
  }
}

/** Expand bounds by a fractional margin so nothing is drawn flush to the edge. */
export function padBounds(bounds: Bounds, fraction = 0.02): Bounds {
  const spanX = bounds.xMax - bounds.xMin;
  const spanY = bounds.yMax - bounds.yMin;
  return {
    xMin: bounds.xMin - spanX * fraction,
    xMax: bounds.xMax + spanX * fraction,
    yMin: bounds.yMin - spanY * fraction,
    yMax: bounds.yMax + spanY * fraction,
  };
}

/** Bounds from the API's `[xMin, yMin, xMax, yMax]` tuple. */
export function boundsFromTuple(
  tuple: [number, number, number, number],
): Bounds {
  const [xMin, yMin, xMax, yMax] = tuple;
  return { xMin, yMin, xMax, yMax };
}
