import time
import urllib.request  # Keeps hsemotion-onnx download working
import cv2
import numpy as np
import requests
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from hsemotion_onnx.facial_emotions import HSEmotionRecognizer

app = FastAPI()

# 1. Load models once at startup
fer = HSEmotionRecognizer(model_name="enet_b0_8_best_afew")
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Local LLM settings (Ollama default)
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2"
MAX_ITERATIONS = 2  # Fast enough for live demos while showing refinement


def detect_emotion(image_bytes: bytes) -> tuple[str, float, float]:
    np_arr = np.frombuffer(image_bytes, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Could not decode image.")

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        face_bgr = img_bgr[y : y + h, x : x + w]
    else:
        face_bgr = img_bgr

    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)

    # Measure ONNX inference latency in milliseconds
    t0 = time.perf_counter()
    emotion, scores = fer.predict_emotions(face_rgb, logits=False)
    onnx_ms = (time.perf_counter() - t0) * 1000.0

    confidence = float(np.max(scores))
    return emotion.lower(), confidence, round(onnx_ms, 1)


def call_ollama(system_prompt: str, user_message: str) -> str:
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


def query_local_llm(
    user_prompt: str, emotion: str, confidence: float
) -> tuple[str, list[dict]]:
    emotion_context = (
        f"[REMINDER - User's Detected Facial Emotion: {emotion} "
        f"(Confidence: {confidence:.0%})]"
    )

    writer_system = (
        "You are a warm, emotionally attuned human conversationalist. "
        "Subtly match your tone, empathy, and pacing to the user's detected emotion. "
        "Avoid robotic phrasing, bullet-point dumps, or generic AI cliches. "
        "Never explicitly mention that you scanned or detected their face unless asked."
    )

    critic_system = (
        "You are a strict editor checking whether an AI draft sounds genuinely human "
        "and properly attuned to the user's emotional state. "
        "If the draft is natural, warm, human-sounding, and fits the user's emotion, "
        "reply with ONLY the single word: APPROVED\n"
        "Otherwise, give 1-2 short, specific sentences explaining what sounds robotic "
        "or emotionally off so it can be rewritten."
        "The AI SHOULD NOT express textual details of actual intentions of the AI itself regarding body or sound; those will just come across as insanely uncanny."
        "For example, \"(slightly slower and more empathetic tone)\" does not work at all."
    )

    trace = []

    # Step 1: Initial draft
    draft = call_ollama(
        writer_system,
        f"{emotion_context}\n\nUser Prompt: {user_prompt}",
    )

    # Step 2: Agentic self-critique & refinement loop
    for attempt in range(MAX_ITERATIONS):
        critique = call_ollama(
            critic_system,
            (
                f"{emotion_context}\n"
                f"User Prompt: {user_prompt}\n\n"
                f"Draft Response:\n{draft}\n\n"
                "Does this sound completely human and emotionally attuned? "
                "Reply APPROVED or give brief feedback."
            ),
        )

        approved = critique.upper().startswith("APPROVED")
        trace.append(
            {
                "step": attempt + 1,
                "draft": draft,
                "critique": critique,
                "approved": approved,
            }
        )
        print(f"[Agent Loop {attempt + 1}] Critique: {critique}")

        if approved:
            break

        # Step 3: Rewrite using the critique, reminding it of the emotion again
        draft = call_ollama(
            writer_system,
            (
                f"{emotion_context}\n"
                f"User Prompt: {user_prompt}\n\n"
                f"Previous Draft:\n{draft}\n\n"
                f"Feedback to fix:\n{critique}\n\n"
                "Rewrite the response to sound completely natural and human while "
                "staying attuned to the user's emotion. Output ONLY the rewritten response."
            ),
        )

    return draft, trace


@app.post("/api/analyze")
async def analyze(prompt: str = Form(...), image: UploadFile = File(...)):
    try:
        image_bytes = await image.read()
        emotion, confidence, onnx_ms = detect_emotion(image_bytes)
        llm_reply, trace = query_local_llm(prompt.strip(), emotion, confidence)

        return {
            "response": llm_reply,
            "emotions": [{"label": emotion, "confidence": confidence}],
            "telemetry": {
                "onnx_ms": onnx_ms,
                "iterations": len(trace),
                "trace": trace,
            },
        }
    except requests.RequestException as e:
        return JSONResponse(
            {"error": f"Could not reach the local LLM: {e}"}, status_code=502
        )
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# 2. Serve the teammates' frontend at http://localhost:8000
app.mount("/", StaticFiles(directory="public", html=True), name="public")