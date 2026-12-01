"""Emotion recognition providers and the normaliser that makes their outputs uniform.

Any recogniser can plug in, as an HTTP service or a Python function, and return
whichever of these shapes is convenient:

    "happy"
    ["happy", "surprised"]
    {"emotion": "happy", "confidence": 0.91}
    {"happy": 0.91, "sad": 0.04}
    {"emotions": [{"label": "happy", "confidence": 0.91}], "cues": ["smiling"]}
    [{"dominant_emotion": "happy", "emotion": {"happy": 91.2, "sad": 4.0}}]   # DeepFace style
"""
from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import logging
import math
import numbers
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx

from .config import Settings
from .ollama import LLMError, Ollama

log = logging.getLogger("attunement.emotion")

MAX_EMOTIONS = 3
MIN_CONFIDENCE = 0.1
_LABEL_KEYS = ("label", "emotion", "dominant_emotion", "name", "class", "prediction", "result")
_SCORE_KEYS = ("confidence", "score", "probability", "prob")
_LIST_KEYS = ("emotions", "predictions", "scores", "probabilities", "results", "result", "emotion")
_CUE_KEYS = ("cues", "observations", "description")
# Numeric fields that sit beside the scores in some outputs and are not emotions.
_NOT_EMOTIONS = ("latency", "time", "duration", "elapsed", "ms", "faces", "count", "num", "id", "index",
                 "age", "width", "height", "box", "region", "x", "y", "w", "h", "top", "left", "right", "bottom")


class EmotionError(RuntimeError):
    pass


@dataclass(frozen=True)
class Emotion:
    label: str
    confidence: float | None = None

    def as_json(self) -> dict[str, Any]:
        return {"label": self.label} if self.confidence is None else {
            "label": self.label, "confidence": round(self.confidence, 3)}


@dataclass(frozen=True)
class EmotionReading:
    emotions: list[Emotion] = field(default_factory=list)
    cues: list[str] = field(default_factory=list)
    source: str = "none"
    warning: str = ""


def _score(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):  # Real also covers numpy scalars
        return None
    value = float(value)
    return value if math.isfinite(value) and value >= 0 else None


def _clean(label: Any) -> str:
    return " ".join(str(label).replace("_", " ").split()).lower()[:40] if isinstance(label, str) else ""


def _collect(raw: Any, out: list[tuple[str, float | None]], cues: list[str]) -> None:
    if not isinstance(raw, (str, bytes, dict, list, tuple)) and callable(getattr(raw, "tolist", None)):
        raw = raw.tolist()  # numpy arrays and scalars
    if isinstance(raw, str):
        if _clean(raw):
            out.append((_clean(raw), None))
    elif isinstance(raw, (list, tuple)):
        if len(raw) == 2 and isinstance(raw[0], str) and _score(raw[1]) is not None:
            out.append((_clean(raw[0]), _score(raw[1])))  # ("happy", 0.9)
        else:
            for item in raw:
                _collect(item, out, cues)
    elif isinstance(raw, dict):
        for key in _CUE_KEYS:
            value = raw.get(key)
            for cue in [value] if isinstance(value, str) else value if isinstance(value, list) else []:
                if isinstance(cue, str) and cue.strip():
                    cues.append(" ".join(cue.split())[:120])
        nested = next((raw[k] for k in _LIST_KEYS if isinstance(raw.get(k), (list, dict))), None)
        if nested is not None:
            before = len(out)
            _collect(nested, out, cues)
            if len(out) > before:
                return  # otherwise it held nothing usable (e.g. a bare probability vector): try the label
        label = next((raw[k] for k in _LABEL_KEYS if isinstance(raw.get(k), str)), None)
        if label is not None:
            score = next((_score(raw[k]) for k in _SCORE_KEYS if _score(raw.get(k)) is not None), None)
            out.append((_clean(label), score))
            return
        for key, value in raw.items():  # {"happy": 0.9, "sad": 0.1}
            if (isinstance(key, str) and _score(value) is not None and key not in _SCORE_KEYS
                    and not any(part in _NOT_EMOTIONS for part in key.lower().replace("-", "_").split("_"))):
                out.append((_clean(key), _score(value)))


def normalize(raw: Any, source: str = "custom") -> EmotionReading:
    """Convert any supported recogniser output into a ranked, de-duplicated reading."""
    found: list[tuple[str, float | None]] = []
    cues: list[str] = []
    _collect(raw, found, cues)
    scores = [s for _, s in found if s is not None]
    if scores and max(scores) > 1:  # percentages
        found = [(label, None if s is None else s / 100) for label, s in found]
    best: dict[str, float | None] = {}
    for label, score in found:
        if not label:
            continue
        score = None if score is None else min(score, 1.0)
        if label not in best or (score or 0) > (best[label] or 0):
            best[label] = score
    ranked = sorted(best.items(), key=lambda item: -(item[1] if item[1] is not None else 0.5))
    kept = [Emotion(label, score) for i, (label, score) in enumerate(ranked)
            if i == 0 or score is None or score >= MIN_CONFIDENCE][:MAX_EMOTIONS]
    return EmotionReading(kept, list(dict.fromkeys(cues))[:4], source)


# --- Providers -------------------------------------------------------------------------------

async def from_http(settings: Settings, client: httpx.AsyncClient, jpeg: bytes) -> EmotionReading:
    try:
        response = await client.post(
            settings.emotion_api_url,
            files={settings.emotion_api_field: ("photo.jpg", jpeg, "image/jpeg")},
            timeout=settings.emotion_timeout,
            follow_redirects=True,
        )
        response.raise_for_status()
        return normalize(response.json(), "http")
    except (httpx.HTTPError, ValueError) as error:
        raise EmotionError("emotion service failed: " + type(error).__name__) from error


def load_callable(spec: str) -> Callable[[bytes], Any]:
    module_name, _, attribute = spec.partition(":")
    try:
        function = getattr(importlib.import_module(module_name), attribute or "predict")
    except Exception as error:  # a model module can fail on import in any way (missing weights, bad spec)
        raise EmotionError("could not import EMOTION_PYTHON=" + spec + ": "
                           + type(error).__name__ + ": " + str(error)) from error
    if not callable(function):
        raise EmotionError("EMOTION_PYTHON=" + spec + " is not callable")
    return function


async def from_python(settings: Settings, jpeg: bytes) -> EmotionReading:
    function = load_callable(settings.emotion_python)
    try:
        if inspect.iscoroutinefunction(function):
            result = await function(jpeg)
        else:
            result = await asyncio.to_thread(function, jpeg)
    except Exception as error:  # a teammate's model can fail in any way
        raise EmotionError("emotion function failed: " + type(error).__name__ + ": " + str(error)) from error
    return normalize(result, "python")


VISION_SCHEMA = {
    "type": "object",
    "properties": {
        "face_visible": {"type": "boolean"},
        "emotions": {"type": "array", "maxItems": 3, "items": {
            "type": "object",
            "properties": {"label": {"type": "string"}, "confidence": {"type": "number"}},
            "required": ["label", "confidence"],
        }},
        "cues": {"type": "array", "maxItems": 3, "items": {"type": "string"}},
    },
    "required": ["face_visible", "emotions", "cues"],
}
VISION_PROMPT = (
    "Look at the person in this photo and estimate the emotion their facial expression and body language "
    "suggest. Reply with JSON only. `face_visible`: whether a person's face can be seen. `emotions`: up to "
    "three single-word labels (for example happy, sad, angry, anxious, surprised, tired, confused, neutral) "
    "with a confidence from 0 to 1, most likely first. `cues`: up to three short observable cues that "
    "support the estimate, such as \"slight smile\" or \"furrowed brow\". If no face is visible, return "
    "empty lists. Describe only what is visible; do not guess identity, age, or other personal traits."
)


async def from_ollama(settings: Settings, ollama: Ollama, jpeg: bytes) -> EmotionReading:
    try:
        model, _ = await ollama.pick_model(settings.vision_model, "vision")
        text = await ollama.chat(
            model, [{"role": "user", "content": VISION_PROMPT}], images=[jpeg], schema=VISION_SCHEMA,
            temperature=0.1, max_tokens=250, timeout=settings.emotion_timeout,
        )
        payload = json.loads(text)
    except (LLMError, ValueError) as error:
        raise EmotionError("vision model failed: " + str(error)) from error
    if not isinstance(payload, dict) or payload.get("face_visible") is False:
        return EmotionReading(source="ollama:" + model, warning="No face was visible in the photo.")
    reading = normalize(payload, "ollama:" + model)
    return reading


async def read_emotion(settings: Settings, ollama: Ollama, client: httpx.AsyncClient, jpeg: bytes) -> EmotionReading:
    """Run the configured provider. Recognition is best-effort: on failure the reply still goes out."""
    provider = settings.emotion_provider
    if provider == "none":
        return EmotionReading()
    chain: list[str] = []
    if provider in ("auto", "http") and settings.emotion_api_url:
        chain.append("http")
    if provider in ("auto", "python") and settings.emotion_python:
        chain.append("python")
    chain.append("ollama")  # the default, and the fallback when a custom recogniser is down

    problems: list[str] = []
    for name in chain:
        try:
            if name == "http":
                reading = await from_http(settings, client, jpeg)
            elif name == "python":
                reading = await from_python(settings, jpeg)
            else:
                reading = await from_ollama(settings, ollama, jpeg)
        except EmotionError as error:
            log.warning("%s", error)
            problems.append(str(error))
            continue
        if problems and not reading.warning:
            reading = EmotionReading(reading.emotions, reading.cues, reading.source, "; ".join(problems))
        return reading
    return EmotionReading(warning="; ".join(problems) or "Emotion recognition is unavailable.")
