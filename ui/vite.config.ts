import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");

  const apiTarget =
    env.PLUGRAG_API_PROXY_TARGET?.trim() ||
    "http://127.0.0.1:18001";

  return {
    plugins: [react()],

    server: {
      host: "127.0.0.1",
      port: 5173,
      strictPort: true,

      proxy: {
        "/health": {
          target: apiTarget,
          changeOrigin: true
        },
        "/ready": {
          target: apiTarget,
          changeOrigin: true
        },
        "/v1": {
          target: apiTarget,
          changeOrigin: true
        }
      }
    },

    preview: {
      host: "127.0.0.1",
      port: 4173,
      strictPort: true
    },

    build: {
      outDir: "dist",
      emptyOutDir: true,
      sourcemap: false
    },

    test: {
      globals: true,
      environment: "jsdom",
      setupFiles: ["./src/test/setup.ts"],
      restoreMocks: true,
      clearMocks: true,
      mockReset: true,
      css: true
    }
  };
});
