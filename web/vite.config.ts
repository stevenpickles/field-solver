import { defineConfig } from "vite";

export default defineConfig({
  server: {
    port: 5173,
    // Proxy the API so the dev server and FastAPI look like one origin,
    // matching how the built SPA is served from the backend in production.
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: "dist",
    sourcemap: true,
  },
});
