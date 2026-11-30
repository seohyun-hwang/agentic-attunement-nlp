import { createServer } from "node:http";
import { Readable } from "node:stream";
import app from "../dist/server/index.js";

const host = "localhost";
const port = Number(process.env.PORT || 8000);
const origin = "http://" + host + ":" + port;

createServer(async (incoming, outgoing) => {
  try {
    const method = incoming.method;
    const hasBody = method !== "GET" && method !== "HEAD";
    const url = new URL(origin);
    const target = new URL(incoming.url, origin);
    url.pathname = target.pathname;
    url.search = target.search;
    const request = new Request(url, {
      method,
      headers: incoming.headers,
      ...(hasBody ? { body: Readable.toWeb(incoming), duplex: "half" } : {}),
    });
    const response = await app.fetch(request, process.env);
    outgoing.writeHead(response.status, Object.fromEntries(response.headers));
    if (response.body && method !== "HEAD") {
      Readable.fromWeb(response.body).pipe(outgoing);
    } else {
      outgoing.end();
    }
  } catch {
    outgoing.writeHead(500, { "content-type": "application/json" });
    outgoing.end(JSON.stringify({ error: "The local server could not process the request." }));
  }
}).listen(port, host, () => console.log("Frame of Mind is running at " + origin));
