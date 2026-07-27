/**
 * Display formatting for SI quantities.
 *
 * The single place where metres become millimetres or mils. Kept isolated and unit
 * tested because a factor-of-25.4 slip here would look entirely plausible on screen.
 */

const MIL_PER_METRE = 1 / 25.4e-6;

export type LengthUnit = "mm" | "um" | "mil";

/** Format a length given in metres, in the requested display unit. */
export function formatLength(metres: number, unit: LengthUnit = "um", digits = 2): string {
  switch (unit) {
    case "mm":
      return `${(metres * 1e3).toFixed(digits)} mm`;
    case "um":
      return `${(metres * 1e6).toFixed(digits)} µm`;
    case "mil":
      return `${(metres * MIL_PER_METRE).toFixed(digits)} mil`;
  }
}

/** Convert metres to the numeric value in a display unit, without a suffix. */
export function toUnit(metres: number, unit: LengthUnit): number {
  switch (unit) {
    case "mm":
      return metres * 1e3;
    case "um":
      return metres * 1e6;
    case "mil":
      return metres * MIL_PER_METRE;
  }
}

/** Parse a display-unit value back into metres. */
export function fromUnit(value: number, unit: LengthUnit): number {
  switch (unit) {
    case "mm":
      return value * 1e-3;
    case "um":
      return value * 1e-6;
    case "mil":
      return value / MIL_PER_METRE;
  }
}

/** Format a frequency in Hz with an engineering prefix. */
export function formatFrequency(hertz: number, digits = 3): string {
  const scales: [number, string][] = [
    [1e9, "GHz"],
    [1e6, "MHz"],
    [1e3, "kHz"],
    [1, "Hz"],
  ];
  for (const entry of scales) {
    const [scale, suffix] = entry;
    if (hertz >= scale) {
      const value = hertz / scale;
      // Trim a trailing ".000" so 1 GHz does not read as "1.000 GHz".
      return `${Number(value.toFixed(digits))} ${suffix}`;
    }
  }
  return `${hertz} Hz`;
}

/**
 * Choose a round number near `target` for a scale bar: 1, 2 or 5 times a power of ten.
 *
 * A scale bar reading "13.7 µm" is useless; one reading "10 µm" can be counted.
 */
export function niceScaleValue(target: number): number {
  if (!(target > 0) || !Number.isFinite(target)) {
    return 1;
  }
  const exponent = Math.floor(Math.log10(target));
  const power = Math.pow(10, exponent);
  const mantissa = target / power;

  let chosen: number;
  if (mantissa < 1.5) chosen = 1;
  else if (mantissa < 3.5) chosen = 2;
  else if (mantissa < 7.5) chosen = 5;
  else chosen = 10;

  return chosen * power;
}

/**
 * Render a number for a form field without binary floating-point noise.
 *
 * `toUnit(152.4e-6, "um")` is 152.39999999999998, which is correct and unreadable.
 * Twelve significant digits is far more precision than any fabrication input
 * carries, and rounds the artefact away without hiding a real value.
 */
export function formatFieldValue(value: number): string {
  if (!Number.isFinite(value)) return "";
  return String(Number(value.toPrecision(12)));
}
