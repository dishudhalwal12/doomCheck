import { defineConfig } from "vite";

// Tauri v2 dev server: fixed port 5173 (tauri.conf devUrl), HMR over the
// Tauri webview. Host 0.0.0.0 lets a physical phone load the dev server
// over LAN for quick UI iteration (backend calls still go through Rust).
export default defineConfig({
  clearScreen: false,
  server: {
    port: 5173,
    strictPort: true,
    host: "0.0.0.0",
    hmr: {
      protocol: "ws",
      host: "localhost",
      port: 5174,
    },
  },
  envPrefix: ["VITE_", "TAURI_ENV_*"],
  build: {
    target: "es2022",
    sourcemap: false,
  },
});
