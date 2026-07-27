import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    // happy-dom gives the renderer tests a real DOM to build SVG into, so the
    // drawing code is verified rather than only the arithmetic beneath it.
    environment: "happy-dom",
  },
});
