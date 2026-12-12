// Vite root is artifact/. Dev: /api goes to the Python API (src/app/server.py).
// Build: artifact/dist, relative paths so the same files publish as the claude.ai artifact.
import { defineConfig } from "vite";

const apiPort = process.env.VVQA_API_PORT || "8765";

export default defineConfig({
  base: "./",
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: { "/api": { target: `http://127.0.0.1:${apiPort}`, changeOrigin: true } },
  },
  build: { outDir: "dist", emptyOutDir: true },
});
