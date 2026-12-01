"use strict";

const byId = (id) => document.getElementById(id);
const promptInput = byId("prompt");
const video = byId("camera");
const preview = byId("preview");
const settings = byId("settings");
let endpoint = window.FRAME_OF_MIND_ENDPOINT || "";
try {
  endpoint = localStorage.getItem("frame-of-mind-endpoint") ?? endpoint;
} catch {
  // The configured endpoint still works when storage is unavailable.
}

let stream = null;
let photo = null;
let previewUrl = null;
let openingCamera = false;
let requestInProgress = false;

function showStatus(message = "") {
  byId("status").textContent = message;
}

function refreshControls() {
  byId("photo-state").textContent = stream ? "Camera on" : photo ? "Photo ready" : "";
  byId("empty").hidden = Boolean(stream || photo);
  video.hidden = !stream;
  preview.hidden = Boolean(stream) || !photo;
  byId("start").hidden = Boolean(stream);
  byId("start").disabled = openingCamera || requestInProgress;
  byId("start").textContent = openingCamera ? "Waiting for camera…" : photo ? "Retake photo" : "Open camera";
  byId("capture").hidden = !stream;
  byId("capture").disabled = !video.videoWidth || openingCamera;
  byId("stop").hidden = !stream;
  byId("remove").hidden = !photo || Boolean(stream);
  byId("remove").disabled = openingCamera || requestInProgress;
  byId("upload").hidden = Boolean(stream);
  byId("upload").disabled = openingCamera || requestInProgress;
  byId("settings-button").disabled = requestInProgress;
  byId("submit").disabled = openingCamera || Boolean(stream) || requestInProgress;
  byId("submit").firstChild.textContent = requestInProgress ? "Getting response… " : "Get response ";
}

function stopCamera() {
  stream?.getTracks().forEach((track) => track.stop());
  stream = null;
  video.srcObject = null;
  refreshControls();
}

function setPhoto(file) {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  photo = file;
  previewUrl = file ? URL.createObjectURL(file) : null;
  if (previewUrl) preview.src = previewUrl;
  else preview.removeAttribute("src");
  refreshControls();
}

byId("start").addEventListener("click", async () => {
  showStatus();
  if (!navigator.mediaDevices?.getUserMedia) {
    showStatus("Camera access requires HTTPS or localhost. You can upload a photo instead.");
    return;
  }

  openingCamera = true;
  refreshControls();
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
    });
    const [track] = stream.getVideoTracks();
    track.addEventListener("ended", () => {
      stopCamera();
      showStatus("The camera disconnected. Reopen it or upload a photo.");
    });
    video.srcObject = stream;
    await video.play();
  } catch (error) {
    stopCamera();
    showStatus(error.name === "NotAllowedError"
      ? "Camera permission was denied. Allow access in your browser or upload a photo."
      : "Couldn’t open the camera. You can upload a photo instead.");
  } finally {
    openingCamera = false;
    refreshControls();
    if (stream) byId("capture").focus();
  }
});

video.addEventListener("loadedmetadata", refreshControls);
byId("stop").addEventListener("click", () => {
  stopCamera();
  byId("start").focus();
});
window.addEventListener("pagehide", stopCamera);

byId("capture").addEventListener("click", () => {
  if (!stream || !video.videoWidth) return;
  const canvas = document.createElement("canvas");
  const scale = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  openingCamera = true;
  stopCamera();
  canvas.toBlob((blob) => {
    openingCamera = false;
    if (blob) {
      setPhoto(new File([blob], "camera.jpg", { type: "image/jpeg" }));
      byId("submit").focus();
    } else {
      refreshControls();
      showStatus("Couldn’t capture that frame. Try again or upload a photo.");
    }
  }, "image/jpeg", 0.88);
});

byId("upload").addEventListener("click", () => byId("file").click());
byId("file").addEventListener("change", ({ target }) => {
  const [file] = target.files;
  target.value = "";
  if (!file) return;
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type) || file.size > 10 * 1024 * 1024) {
    showStatus("Choose a JPEG, PNG, or WebP photo up to 10 MB.");
    return;
  }
  showStatus();
  setPhoto(file);
});
preview.addEventListener("error", () => {
  setPhoto(null);
  showStatus("Couldn’t open that photo. Choose another image.");
});
byId("remove").addEventListener("click", () => {
  setPhoto(null);
  byId("start").focus();
});

function updateCount() {
  byId("count").textContent = promptInput.value.length + " / 3000";
}
promptInput.addEventListener("input", updateCount);
byId("example").addEventListener("click", () => {
  promptInput.value = "I’m about to present my project. Can you help me find an opening line?";
  updateCount();
  promptInput.focus();
});

byId("settings-button").addEventListener("click", () => {
  byId("endpoint").value = endpoint;
  byId("connection-error").textContent = "";
  settings.showModal();
});
byId("close").addEventListener("click", () => settings.close());
byId("connection").addEventListener("submit", (event) => {
  event.preventDefault();
  const value = byId("endpoint").value.trim();
  if (value) {
    try {
      const url = new URL(value, window.location.href);
      const local = ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
      if (url.username || url.password || (url.protocol !== "https:" && !(url.protocol === "http:" && local))) {
        throw new Error("Unsupported URL");
      }
    } catch {
      byId("connection-error").textContent = "Use an HTTPS URL or a localhost HTTP URL without credentials.";
      return;
    }
  }
  endpoint = value;
  try {
    localStorage.setItem("frame-of-mind-endpoint", endpoint);
  } catch {
    showStatus("This browser will remember the endpoint until you reload.");
  }
  settings.close();
  refreshControls();
});

async function getResponse(prompt) {
  const body = new FormData();
  body.append("prompt", prompt);
  body.append("image", photo, photo.name);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 120000);
  try {
    const result = await fetch(endpoint || "/api/analyze", { method: "POST", body, signal: controller.signal });

    let payload;
    try {
      payload = await result.json();
    } catch (error) {
      if (error.name === "AbortError") throw error;
      throw new Error(result.ok ? "The backend response wasn’t valid JSON." : "The backend returned HTTP " + result.status + ".");
    }
    if (!result.ok) throw new Error(typeof payload?.error === "string" ? payload.error : "The backend returned HTTP " + result.status + ".");
    if (typeof payload?.response !== "string" || !payload.response.trim()) {
      throw new Error("The backend JSON must include a nonempty response string.");
    }
    return payload;
  } catch (error) {
    if (error.name === "AbortError") throw new Error("The backend took too long to respond. Try again.");
    if (error instanceof TypeError) throw new Error("Couldn’t reach the backend. Check the endpoint and its CORS settings.");
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

function renderResult(payload) {
  const expressions = byId("expressions");
  expressions.replaceChildren();
  for (const estimate of Array.isArray(payload.emotions) ? payload.emotions : []) {
    const label = typeof estimate === "string" ? estimate : estimate?.label;
    if (typeof label !== "string" || !label.trim()) continue;
    const item = document.createElement("li");
    const confidence = estimate?.confidence;
    item.textContent = Number.isFinite(confidence) && confidence >= 0 && confidence <= 1
      ? label + " · " + Math.round(confidence * 100) + "%"
      : label;
    expressions.append(item);
  }
  expressions.hidden = !expressions.children.length;
  byId("result-label").textContent = expressions.hidden ? "" : "Visible expression cues";
  byId("response").textContent = payload.response;
  byId("response").hidden = false;

  // Render ONNX latency + agentic draft/critique log
  const panel = byId("agent-panel");
  const summary = byId("agent-summary");
  const traceContainer = byId("agent-trace");
  if (!panel || !summary || !traceContainer) return;

  traceContainer.replaceChildren();
  const telemetry = payload.telemetry;
  if (telemetry && Array.isArray(telemetry.trace)) {
    const msText = Number.isFinite(telemetry.onnx_ms)
      ? `ONNX Vision: ${telemetry.onnx_ms} ms`
      : "";
    const stepsText = `${telemetry.iterations} agent ${telemetry.iterations === 1 ? "pass" : "passes"}`;
    summary.textContent = `Behind the scenes · ${msText}${msText ? " · " : ""}${stepsText}`;

    for (const entry of telemetry.trace) {
      const block = document.createElement("div");
      block.className = "trace-step";

      const heading = document.createElement("strong");
      heading.textContent = `Pass ${entry.step}${entry.approved ? " (Approved)" : " (Refined)"}`;

      const draftEl = document.createElement("p");
      draftEl.className = "trace-draft";
      draftEl.textContent = "Draft: " + entry.draft;

      const critiqueEl = document.createElement("p");
      critiqueEl.className = "trace-critique";
      critiqueEl.textContent = "Critique: " + entry.critique;

      block.append(heading, draftEl, critiqueEl);
      traceContainer.append(block);
    }
    panel.open = false;
    panel.hidden = false;
  } else {
    panel.hidden = true;
  }
}

byId("composer").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (requestInProgress || openingCamera || stream) return;
  const prompt = promptInput.value.trim();
  if (!prompt || !photo) {
    showStatus(!prompt ? "Enter a prompt first." : "Take or upload a photo first.");
    (!prompt ? promptInput : byId("start")).focus();
    return;
  }
  requestInProgress = true;
  promptInput.readOnly = true;
  byId("example").disabled = true;
  refreshControls();
  showStatus();
  try {
    byId("response").hidden = true;
    byId("expressions").hidden = true;
    const agentPanel = byId("agent-panel");
    if (agentPanel) agentPanel.hidden = true;
    byId("result-label").textContent = "Preparing your response…";
    renderResult(await getResponse(prompt));
  } catch (error) {
    byId("result-label").textContent = "Response unavailable";
    showStatus(error.message);
  } finally {
    requestInProgress = false;
    promptInput.readOnly = false;
    byId("example").disabled = false;
    refreshControls();
  }
});

refreshControls();