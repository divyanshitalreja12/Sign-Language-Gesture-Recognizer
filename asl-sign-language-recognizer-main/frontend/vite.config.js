import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  build: {
    commonjsOptions: {
      strictRequires: true,
    },
  },
  server: {
    host: "127.0.0.1",
    port: 5134,
    strictPort: true,
    proxy: {
      "/api": "http://127.0.0.1:8010",
    },
  },
  preview: {
    host: "127.0.0.1",
    port: 5134,
    strictPort: true,
  },
});
