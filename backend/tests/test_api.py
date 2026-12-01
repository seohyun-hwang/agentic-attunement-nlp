import dataclasses

import httpx
from conftest import make_image
from fastapi.testclient import TestClient

from attunement.server import create_app


def client_for(settings, fake, emotion_client=None):
    return TestClient(create_app(settings, ollama_client=fake.client(), emotion_client=emotion_client))


def post(client, prompt="Help me open my presentation.", image=None, content_type="image/jpeg", **data):
    files = {"image": ("camera.jpg", make_image() if image is None else image, content_type)}
    return client.post("/api/analyze", data={"prompt": prompt, **data}, files=files)


def test_full_pipeline(settings, fake):
    with client_for(settings, fake) as client:
        result = post(client)
        assert result.status_code == 200, result.text
        body = result.json()
        assert body["response"] == fake.answer
        assert body["emotions"] == [{"label": "anxious", "confidence": 0.72}, {"label": "tired", "confidence": 0.2}]
        assert body["meta"]["llm_model"] == "llama3:latest"
        assert body["meta"]["emotion_source"] == "ollama:llava:latest"
        vision, chat = fake.chats
        assert vision["model"] == "llava:latest" and vision["messages"][-1]["images"]
        final = chat["messages"][-1]["content"]
        assert "anxious (72%)" in final and "furrowed brow" in final
        assert final.endswith("User message: Help me open my presentation.")
        assert chat["messages"][0]["role"] == "system" and "images" not in chat["messages"][-1]


def test_memory_follows_the_session_cookie(settings, fake):
    with client_for(settings, fake) as client:
        first = post(client, "My name is Sam.")
        assert "fom_session" in first.cookies
        post(client, "What is my name?")
        messages = fake.chats[-1]["messages"]
        assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
        assert "My name is Sam." in messages[1]["content"]
        assert client.post("/api/reset").json() == {"ok": True}
        post(client, "And now?", session_id=first.json()["meta"]["session_id"])
        assert len(fake.chats[-1]["messages"]) == 2


def test_validation(settings, fake):
    with client_for(settings, fake) as client:
        assert post(client, prompt="   ").status_code == 400
        assert post(client, prompt="x" * 3001).status_code == 400
        assert post(client, content_type="image/gif").status_code == 400
        assert client.post("/api/analyze", data={"prompt": "hi"}).status_code == 400
        assert client.post("/api/analyze", content=b"{}", headers={"content-type": "application/json"}).status_code == 400
        blurry = post(client, image=make_image(blur=6))
        assert blurry.status_code == 422 and "blurry" in blurry.json()["error"]
        assert post(client, image=b"junk").status_code == 422
        assert client.get("/api/analyze").status_code == 405
        assert "error" in client.get("/api/analyze").json()
        assert client.get("/api/nope").status_code == 404
        assert fake.chats == []


def test_custom_http_emotion_service(settings, fake):
    seen = {}

    def service(request: httpx.Request) -> httpx.Response:
        seen["body"] = request.content
        return httpx.Response(200, json={"emotion": "happy", "confidence": 0.93})

    settings = dataclasses.replace(settings, emotion_api_url="http://emotion.test/predict")
    emotion_client = httpx.AsyncClient(transport=httpx.MockTransport(service))
    with client_for(settings, fake, emotion_client) as client:
        body = post(client).json()
        assert body["emotions"] == [{"label": "happy", "confidence": 0.93}]
        assert body["meta"]["emotion_source"] == "http"
        assert b'name="image"' in seen["body"]
        assert len(fake.chats) == 1  # the vision model was not needed


def test_broken_emotion_service_falls_back_to_vision(settings, fake):
    settings = dataclasses.replace(settings, emotion_api_url="http://emotion.test/predict")
    broken = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    with client_for(settings, fake, broken) as client:
        body = post(client).json()
        assert body["emotions"][0]["label"] == "anxious"
        assert body["meta"]["warnings"]


def test_python_emotion_hook(settings, fake, monkeypatch):
    import types, sys
    module = types.ModuleType("fake_emotion_model")
    module.predict = lambda image_bytes: {"surprise": 0.8, "neutral": 0.15} if image_bytes[:2] == b"\xff\xd8" else None
    monkeypatch.setitem(sys.modules, "fake_emotion_model", module)
    settings = dataclasses.replace(settings, emotion_provider="python", emotion_python="fake_emotion_model:predict")
    with client_for(settings, fake) as client:
        body = post(client).json()
        assert [e["label"] for e in body["emotions"]] == ["surprise", "neutral"]
        assert body["meta"]["emotion_source"] == "python"


def test_reply_survives_without_any_emotion_reading(settings, fake):
    fake.models = {"llama3:latest": ["completion"]}  # no vision model installed
    with client_for(settings, fake) as client:
        body = post(client).json()
        assert body["response"] == fake.answer and body["emotions"] == []
        assert "no clear expression" in fake.chats[-1]["messages"][-1]["content"]
    fake.models["llava:latest"] = ["completion", "vision"]
    fake.vision_reply = {"face_visible": False, "emotions": [], "cues": []}
    with client_for(settings, fake) as client:
        assert post(client).json()["emotions"] == []


def test_model_fallback_and_ollama_down(settings, fake):
    fake.models = {"mistral:latest": ["completion"], "llava:latest": ["completion", "vision"]}
    with client_for(settings, fake) as client:
        body = post(client).json()
        assert body["meta"]["llm_model"] == "mistral:latest" and body["meta"]["warnings"]
        health = client.get("/api/health").json()
        assert health["ok"] and health["llm_model_is_preferred"] is False and health["vision_model"] == "llava:latest"
    fake.down = True
    with client_for(settings, fake) as client:
        result = post(client)
        assert result.status_code == 503 and "ollama serve" in result.json()["error"]
        assert client.get("/api/health").status_code == 503


def test_serves_frontend_and_cors(settings, fake, tmp_path):
    (tmp_path / "index.html").write_text("<h1>hi</h1>")
    (tmp_path / "secret.txt").write_text("no")
    settings = dataclasses.replace(settings, frontend_dir=tmp_path)
    with client_for(settings, fake) as client:
        assert client.get("/").text == "<h1>hi</h1>"
        assert client.get("/secret.txt").status_code == 404
        assert client.get("/../secret.txt").status_code == 404
        preflight = client.options("/api/analyze", headers={
            "origin": "http://localhost:5173", "access-control-request-method": "POST"})
        assert preflight.headers["access-control-allow-origin"] == "*"


def test_broken_python_hook_falls_back(settings, fake):
    settings = dataclasses.replace(settings, emotion_provider="python", emotion_python="no_such_module_xyz:predict")
    with client_for(settings, fake) as client:
        body = post(client).json()
        assert body["emotions"][0]["label"] == "anxious" and "no_such_module_xyz" in body["meta"]["warnings"][0]
