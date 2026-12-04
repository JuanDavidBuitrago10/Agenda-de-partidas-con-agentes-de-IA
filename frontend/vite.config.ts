import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The build goes to ../web, the folder `qa serve` already serves (QA_DIR_WEB), so the
// API does not change. In development (`pnpm dev`) the API routes go to `qa serve`.
const API = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: { outDir: "../web", emptyOutDir: true },
  server: {
    proxy: Object.fromEntries(
      ["/stories", "/meetings", "/conversations", "/chat"].map((path) => [path, API]),
    ),
  },
});
