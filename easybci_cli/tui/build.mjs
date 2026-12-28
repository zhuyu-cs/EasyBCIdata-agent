import esbuild from "esbuild";
import { copyFileSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const outFile = resolve(__dirname, "dist/entry.js");
const wheelOutFile = resolve(__dirname, "../tui_dist/entry.js");
mkdirSync(dirname(outFile), { recursive: true });
mkdirSync(dirname(wheelOutFile), { recursive: true });

// Ink optionally imports react-devtools-core only when DEV=true; stub it out so
// the single-file production bundle stays small and zero-warning.
const devtoolsStubPlugin = {
  name: "stub-react-devtools-core",
  setup(build) {
    build.onResolve({ filter: /^react-devtools-core$/ }, () => ({
      path: "react-devtools-core",
      namespace: "devtools-stub",
    }));
    build.onLoad({ filter: /.*/, namespace: "devtools-stub" }, () => ({
      contents: "export default { connectToDevTools() {} };",
      loader: "js",
    }));
  },
};

await esbuild.build({
  entryPoints: [resolve(__dirname, "src/entry.tsx")],
  outfile: outFile,
  bundle: true,
  platform: "node",
  format: "esm",
  target: "node20",
  jsx: "automatic",
  minify: false,
  sourcemap: false,
  define: {
    "process.env.DEV": '"false"',
  },
  banner: {
    js: [
      "#!/usr/bin/env node",
      "import { createRequire as __easybciCreateRequire } from 'node:module';",
      "const require = __easybciCreateRequire(import.meta.url);",
    ].join("\n"),
  },
  plugins: [devtoolsStubPlugin],
});

// Mirror single-file production bundle into easybci_cli/tui_dist/entry.js for wheel packaging
copyFileSync(outFile, wheelOutFile);
