import { existsSync } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";

const files = {
  "/": ["index.html", "text/html"],
  "/style.css": ["style.css", "text/css"],
  "/config.js": ["config.js", "text/javascript"],
  "/app.js": ["app.js", "text/javascript"],
};
// The site files live in the project root; an older layout kept them in public/.
const source = existsSync("public/index.html") ? "public/" : "";
const assets = Object.fromEntries(await Promise.all(Object.entries(files).map(async ([path, [file, type]]) => [
  path, { type: type + "; charset=utf-8", body: await readFile(source + file, "utf8") },
])));
await mkdir("dist/server", { recursive: true });
const worker = await readFile("worker/index.mjs", "utf8");
await writeFile("dist/server/index.js", "const assets = " + JSON.stringify(assets) + ";\n" + worker);
