"""HTTP API: the same /api/analyze contract the frontend already speaks.

POST /api/analyze   multipart: prompt (text), image (JPEG/PNG/WebP <= 10 MB), optional session_id
                    -> {"response": str, "emotions": [{"label", "confidence"}], "meta": {...}}
POST /api/reset     forget this session's conversation memory
GET  /api/health    which models and emotion provider are in use
GET  /              the frontend, when it is found next to this folder
"""
from __future__ import annotations

import asyncio
import logging
import re
import secrets
import time
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.datastructures import UploadFile

from .config import Settings, load_settings
from .emotion import EmotionReading, read_emotion
from .memory import SessionMemory, Turn
from .ollama import LLMError, Ollama
from .prompting import build_messages, combine, describe_emotion, tidy, tone_for
from .quality import PhotoError, prepare_photo

log = logging.getLogger("attunement")

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_PROMPT_CHARS = 3000
IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
SESSION_COOKIE = "fom_session"
_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
STATIC_FILES = {
    "/": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/config.js": ("config.js", "text/javascript"),
    "/app.js": ("app.js", "text/javascript"),
}


def fail(message: str, status: int) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status, headers={"cache-control": "no-store"})


def create_app(
    settings: Settings | None = None,
    *,
    ollama_client: httpx.AsyncClient | None = None,
    emotion_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.ollama = Ollama(settings.ollama_url, ollama_client)
        app.state.http = emotion_client or httpx.AsyncClient()
        warming = asyncio.create_task(warm_up(app.state.ollama)) if settings.warm_up else None
        yield
        if warming:
            warming.cancel()
        await app.state.ollama.close()
        await app.state.http.aclose()

    async def warm_up(ollama: Ollama) -> None:
        """Load the models in the background so the first request isn't a cold start."""
        wanted = [(settings.llm_model, "completion")]
        if settings.emotion_provider in ("auto", "ollama") and not (
                settings.emotion_provider == "auto" and (settings.emotion_api_url or settings.emotion_python)):
            wanted.append((settings.vision_model, "vision"))
        for preferred, capability in wanted:
            try:
                model, _ = await ollama.pick_model(preferred, capability)
                await ollama.warm(model)
                log.info("%s model ready: %s", capability, model)
            except LLMError as error:
                log.warning("warm-up skipped (%s): %s", capability, error)

    app = FastAPI(title="Frame of Mind backend", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.settings = settings
    app.state.memory = SessionMemory(settings.memory_turns)
    wildcard = "*" in settings.cors_origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if wildcard else list(settings.cors_origins),
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        allow_credentials=not wildcard,
    )

    def session_of(request: Request, form_value: Any = None) -> tuple[str, bool]:
        """Return (session id, whether it is new). A form field wins over the cookie."""
        for candidate in (form_value, request.cookies.get(SESSION_COOKIE)):
            if isinstance(candidate, str) and _SESSION_RE.match(candidate):
                return candidate, False
        return secrets.token_urlsafe(18), True

    @app.post("/api/analyze")
    async def analyze(request: Request) -> Response:
        started = time.perf_counter()
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > MAX_IMAGE_BYTES + 32768:
            return fail("Choose a photo up to 10 MB.", 413)
        try:
            form = await request.form(max_part_size=MAX_IMAGE_BYTES + 1024)
        except Exception:
            return fail("Submit a multipart form with a prompt and photo.", 400)
        prompt, image = form.get("prompt"), form.get("image")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT_CHARS:
            return fail("Enter a prompt of up to 3,000 characters.", 400)
        if not isinstance(image, UploadFile) or image.content_type not in IMAGE_TYPES:
            return fail("Choose a JPEG, PNG, or WebP photo up to 10 MB.", 400)
        data = await image.read(MAX_IMAGE_BYTES + 1)
        if not data or len(data) > MAX_IMAGE_BYTES:
            return fail("Choose a JPEG, PNG, or WebP photo up to 10 MB.", 413 if data else 400)
        prompt = prompt.strip()

        try:
            photo = await asyncio.to_thread(prepare_photo, data, settings.blur_threshold)
        except PhotoError as error:
            return fail(str(error), 422)

        ollama: Ollama = request.app.state.ollama
        memory: SessionMemory = request.app.state.memory
        session_id, new_session = session_of(request, form.get("session_id"))

        seen = time.perf_counter()
        reading: EmotionReading = await read_emotion(settings, ollama, request.app.state.http, photo.jpeg)
        emotion_seconds = time.perf_counter() - seen

        try:
            model, preferred = await ollama.pick_model(settings.llm_model, "completion")
            messages = build_messages(prompt, reading, memory.history(session_id))
            thought = time.perf_counter()
            answer = tidy(await ollama.chat(model, messages, timeout=settings.llm_timeout)) or "…"
            llm_seconds = time.perf_counter() - thought
        except LLMError as error:
            return fail(str(error), error.status)

        summary = describe_emotion(reading) if reading.emotions else ""
        memory.remember(session_id, Turn(prompt, answer, summary))
        warnings = [w for w in (
            reading.warning,
            "" if preferred else "“" + settings.llm_model + "” isn’t installed, so " + model + " answered.",
        ) if w]
        log.info("answered with %s; emotion via %s: %s", model, reading.source, summary or "none")
        response = JSONResponse({
            "response": answer,
            "emotions": [emotion.as_json() for emotion in reading.emotions],
            "meta": {
                "session_id": session_id,
                "llm_model": model,
                "emotion_source": reading.source,
                "emotion_summary": summary,
                "cues": reading.cues,
                "tone": tone_for(reading),
                "combined_prompt": combine(prompt, reading),
                "remembered_turns": len(memory.history(session_id)),
                "photo": {"width": photo.width, "height": photo.height, "sharpness": photo.sharpness},
                "seconds": {
                    "emotion": round(emotion_seconds, 2),
                    "llm": round(llm_seconds, 2),
                    "total": round(time.perf_counter() - started, 2),
                },
                "warnings": warnings,
            },
        }, headers={"cache-control": "no-store"})
        if new_session:
            response.set_cookie(SESSION_COOKIE, session_id, max_age=3600, httponly=True, samesite="lax")
        return response

    @app.post("/api/reset")
    async def reset(request: Request) -> Response:
        session_id = None
        try:
            if "json" in request.headers.get("content-type", ""):
                body = await request.json()
                session_id = body.get("session_id") if isinstance(body, dict) else None
        except Exception:
            return fail("Send JSON such as {\"session_id\": \"…\"} or no body.", 400)
        session_id, _ = session_of(request, session_id)
        request.app.state.memory.forget(session_id)
        response = JSONResponse({"ok": True})
        response.delete_cookie(SESSION_COOKIE)
        return response

    @app.get("/api/health")
    async def health(request: Request) -> Response:
        ollama: Ollama = request.app.state.ollama
        status: dict[str, Any] = {
            "ok": True,
            "ollama_url": settings.ollama_url,
            "emotion_provider": settings.emotion_provider,
            "emotion_api_url": settings.emotion_api_url or None,
            "emotion_python": settings.emotion_python or None,
            "memory_turns": settings.memory_turns,
            "blur_threshold": settings.blur_threshold,
            "frontend": bool(settings.frontend_dir),
        }
        try:
            status["installed_models"] = await ollama.models()
            status["llm_model"], status["llm_model_is_preferred"] = await ollama.pick_model(
                settings.llm_model, "completion")
        except LLMError as error:
            status.update(ok=False, error=str(error))
            return JSONResponse(status, status_code=503)
        if settings.emotion_provider in ("auto", "ollama"):
            try:
                status["vision_model"], _ = await ollama.pick_model(settings.vision_model, "vision")
            except LLMError as error:
                status["vision_model"] = None
                status["vision_note"] = str(error)
        return JSONResponse(status, headers={"cache-control": "no-store"})

    @app.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def unknown_api(rest: str) -> Response:
        if rest in ("analyze", "reset"):
            return fail("Use POST for this route.", 405)
        return fail("Unknown API route. Use POST /api/analyze.", 404)

    @app.get("/{path:path}")
    async def frontend(path: str) -> Response:
        entry = STATIC_FILES.get("/" + path)
        if not entry or not settings.frontend_dir:
            if not path and not settings.frontend_dir:
                return JSONResponse({"service": "Frame of Mind backend", "analyze": "POST /api/analyze"})
            return Response("Not found", status_code=404, media_type="text/plain")
        name, media_type = entry
        return FileResponse(settings.frontend_dir / name, media_type=media_type + "; charset=utf-8",
                            headers={"cache-control": "no-cache"})

    return app


app = create_app()
