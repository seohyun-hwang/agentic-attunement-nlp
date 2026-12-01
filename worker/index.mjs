const imageTypes = new Set(["image/jpeg", "image/png", "image/webp"]);
const maxImageSize = 10 * 1024 * 1024;

function reply(error, status) {
  return Response.json({ error }, { status });
}

function base64(bytes) {
  let binary = "";
  for (let offset = 0; offset < bytes.length; offset += 8192) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + 8192));
  }
  return btoa(binary);
}

async function analyze(request, env) {
  if (request.method !== "POST") return reply("Use POST to submit a photo.", 405);
  if (request.headers.get("origin") !== new URL(request.url).origin) {
    return reply("Submit the photo from this site.", 403);
  }
  if (!env.OPENAI_API_KEY) {
    return reply("The built-in model needs an API key configured on the server. You can also add a working endpoint in Connection.", 503);
  }
  if (Number(request.headers.get("content-length")) > maxImageSize + 32768) {
    return reply("Choose a photo up to 10 MB.", 413);
  }
  let form;
  try {
    const reader = request.body.getReader();
    const chunks = [];
    let size = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > maxImageSize + 32768) {
        await reader.cancel();
        return reply("Choose a photo up to 10 MB.", 413);
      }
      chunks.push(value);
    }
    form = await new Response(new Blob(chunks), {
      headers: { "content-type": request.headers.get("content-type") || "" },
    }).formData();
  } catch {
    return reply("Submit a multipart form with a prompt and photo.", 400);
  }
  const prompt = form.get("prompt");
  const image = form.get("image");
  if (typeof prompt !== "string" || !prompt.trim() || prompt.length > 3000) {
    return reply("Enter a prompt of up to 3,000 characters.", 400);
  }
  if (!(image instanceof File) || !imageTypes.has(image.type) || !image.size || image.size > maxImageSize) {
    return reply("Choose a JPEG, PNG, or WebP photo up to 10 MB.", 400);
  }

  try {
    const data = base64(new Uint8Array(await image.arrayBuffer()));
    const result = await fetch("https://api.openai.com/v1/responses", {
      method: "POST",
      headers: {
        authorization: "Bearer " + env.OPENAI_API_KEY,
        "content-type": "application/json",
      },
      signal: AbortSignal.timeout(35000),
      body: JSON.stringify({
        model: env.OPENAI_MODEL || "gpt-4.1-mini",
        store: false,
        instructions: "Answer the user's prompt directly. Use visible expression or body language as context when relevant. Describe observable cues such as a smile or raised eyebrows. If you mention a possible emotion, present it as uncertain, never as fact. Return an empty emotions array when no cues are clear.",
        input: [{ role: "user", content: [
          { type: "input_text", text: prompt.trim() },
          { type: "input_image", image_url: "data:" + image.type + ";base64," + data, detail: "auto" },
        ] }],
        text: { format: {
          type: "json_schema", name: "photo_reply", strict: true,
          schema: {
            type: "object", additionalProperties: false,
            properties: { response: { type: "string" }, emotions: { type: "array", items: { type: "string" }, description: "Short labels for visible expression cues." } },
            required: ["response", "emotions"],
          },
        } },
        max_output_tokens: 800,
      }),
    });
    if (result.status === 401 || result.status === 403) return reply("The server’s model credentials were rejected.", 502);
    if (result.status === 429) return reply("The model is at its usage limit. Try again shortly or check its quota.", 429);
    if (!result.ok) return reply("The model could not process this request. Try another photo.", 502);
    const payload = await result.json();
    const content = payload.output?.flatMap((item) => item.content || []) || [];
    const text = content.filter((part) => part.type === "output_text").map((part) => part.text).join("");
    if (!text) {
      const refusal = content.find((part) => part.type === "refusal");
      return reply(refusal?.refusal || "The model did not return a reply.", 502);
    }
    const parsed = JSON.parse(text);
    if (typeof parsed.response !== "string" || !parsed.response.trim() || !Array.isArray(parsed.emotions)) {
      return reply("The model returned an incomplete response.", 502);
    }
    return Response.json(parsed, { headers: { "cache-control": "no-store" } });
  } catch (error) {
    if (error.name === "TimeoutError") return reply("The model took too long. Try again.", 504);
    return reply("Couldn’t get a response from the model. Try again.", 502);
  }
}

export default {
  fetch(request, env) {
    const path = new URL(request.url).pathname;
    if (path === "/api/analyze") return analyze(request, env);
    const asset = Object.hasOwn(assets, path) ? assets[path] : null;
    if (!asset) return new Response("Not found", { status: 404 });
    return new Response(asset.body, { headers: { "content-type": asset.type } });
  },
};
