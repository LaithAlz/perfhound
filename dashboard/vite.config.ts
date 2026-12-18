import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the API (`uv run perfhound serve`) runs on 127.0.0.1:8765; Vite forwards
// /api there, so the browser sees one address and no cross-origin rules get in the way.
export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:8765" },
  },
});
