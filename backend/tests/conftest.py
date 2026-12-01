import io
import json
import sys
from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from attunement.config import Settings  # noqa: E402


def make_image(fmt="JPEG", size=(320, 240), blur=0, colour=(200, 180, 160)) -> bytes:
    image = Image.new("RGB", size, colour)
    draw = ImageDraw.Draw(image)
    for i in range(0, size[0], 16):  # crisp edges so the sharpness score is high
        draw.line([(i, 0), (size[0] - i, size[1])], fill=(20, 40, 60), width=2)
        draw.rectangle([i, i % size[1], i + 6, (i % size[1]) + 6], fill=(250, 250, 250))
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(blur))
    out = io.BytesIO()
    image.save(out, format=fmt)
    return out.getvalue()


class FakeOllama:
    """Stands in for the Ollama HTTP API and records every chat request."""

    def __init__(self):
        self.models = {"llama3:latest": ["completion"], "llava:latest": ["completion", "vision"]}
        self.vision_reply = {"face_visible": True, "emotions": [{"label": "Anxious", "confidence": 0.72},
                                                                  {"label": "tired", "confidence": 0.2}],
                             "cues": ["furrowed brow"]}
        self.answer = "Take a breath. Open with one clear sentence about the problem you solved."
        self.chats: list[dict] = []
        self.down = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("refused")
        path = request.url.path
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": n} for n in self.models]})
        body = json.loads(request.content)
        if path == "/api/show":
            if body["model"] not in self.models:
                return httpx.Response(404, json={"error": "not found"})
            return httpx.Response(200, json={"capabilities": self.models[body["model"]]})
        if path == "/api/chat":
            self.chats.append(body)
            text = json.dumps(self.vision_reply) if body["messages"][-1].get("images") else self.answer
            return httpx.Response(200, json={"message": {"role": "assistant", "content": text}})
        return httpx.Response(404)

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler))


@pytest.fixture
def fake():
    return FakeOllama()


@pytest.fixture
def settings():
    return Settings(frontend_dir=None)
