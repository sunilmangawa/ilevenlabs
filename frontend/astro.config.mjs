import { defineConfig } from "astro/config";

export default defineConfig({
  site: "http://127.0.0.1:8000",
  output: "static",
  compressHTML: true,
  build: {
    inlineStylesheets: "always",
    assets: "_astro",
  },
  server: {
    host: "127.0.0.1",
    port: 4321,
  },
  vite: {
    build: {
      target: "es2022",
      cssMinify: true,
      minify: "esbuild",
    },
    server: {
      proxy: {
        "/api": "http://127.0.0.1:8000",
        "/media": "http://127.0.0.1:8000",
      },
    },
  },
});
