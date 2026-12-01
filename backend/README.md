# Backend: emotion-aware local LLM pipeline

This folder is the part of Frame of Mind that sits between the photo and the reply. It takes the
user's message and photo, gets an emotion estimate, turns that estimate into text, combines it with
the message into one prompt, runs the prompt through a local LLM (Llama 3 via Ollama), and returns
the reply. Nothing leaves the machine.

```
browser ──prompt + photo──▶ POST /api/analyze
                              1. check the photo (readable, not too dark or blurry)
                              2. emotion recognition  ◀── plug in your model here
                              3. emotion → text + tone guidance
                              4. combine with the user's message (and recent turns)
                              5. local LLM (Ollama, llama3)
browser ◀─response + emotions─┘
```

It speaks the same `/api/analyze` contract as the frontend, and also serves the frontend itself, so
one command runs the whole app.

## Run

Requires Python 3.10+ and [Ollama](https://ollama.com).

```bash
ollama pull llama3          # the model that writes replies
./backend/run.sh            # first run creates backend/.venv and installs requirements
```

Open http://localhost:8000. `GET /api/health` shows which models and emotion provider are in use.

Settings are optional environment variables; copy `backend/.env.example` to `backend/.env` to change
them. If `llama3` is not installed, the first installed chat model answers and the reply says so in
`meta.warnings`.

## Plugging in the emotion model

Out of the box, emotion recognition uses any Ollama vision model that is installed (`ollama pull
llava` if there is none) so the app works end to end. To use the team's own recogniser, pick one:

**As a REST service.** Set `EMOTION_API_URL`. The backend POSTs the photo as multipart field `image`
(JPEG, at most 1024 px on the long side; change the field name with `EMOTION_API_FIELD`).

```bash
EMOTION_API_URL=http://localhost:5000/predict ./backend/run.sh
```

**As a Python function.** Set `EMOTION_PYTHON=package.module:function`. The function receives the
JPEG bytes and may be sync or async. `run.sh` puts the repo root on the import path, so a package
folder at the top of the repo works as is. Install the model's own packages into `backend/.venv`
(`backend/.venv/bin/pip install …`).

```python
# emotion_model/predict.py
def predict_emotion(image_bytes: bytes):
    ...
    return {"happy": 0.91, "sad": 0.04}
```

```bash
EMOTION_PYTHON=emotion_model.predict:predict_emotion ./backend/run.sh
```

Either way, return whichever shape is easiest. All of these are understood:

```python
"happy"
["happy", "surprised"]
{"emotion": "happy", "confidence": 0.91}
{"happy": 0.91, "sad": 0.04}                        # scores per label; 0–1 or 0–100
{"emotions": [{"label": "happy", "confidence": 0.91}], "cues": ["smiling"]}
[{"dominant_emotion": "happy", "emotion": {"happy": 91.2, "sad": 4.0}}]   # DeepFace output
```

numpy values are fine. The top three labels are kept. If the recogniser fails or times out, the backend falls back to the
vision model, and if that is unavailable too it still answers from the words alone.

## API

`POST /api/analyze` takes multipart fields `prompt` (up to 3,000 characters) and `image` (JPEG, PNG,
or WebP up to 10 MB), plus an optional `session_id`.

```json
{
  "response": "Presenting can be nerve-racking. Try opening with…",
  "emotions": [{ "label": "anxious", "confidence": 0.78 }],
  "meta": {
    "session_id": "…",
    "llm_model": "llama3:latest",
    "emotion_source": "ollama:llava:latest",
    "emotion_summary": "appears anxious (78%); visible cues: furrowed brow",
    "tone": "calm and reassuring. …",
    "combined_prompt": "[Private note …]\n\nUser message: …",
    "seconds": { "emotion": 4.1, "llm": 3.4, "total": 7.5 },
    "warnings": []
  }
}
```

Errors are `{"error": "message"}` with a 4xx or 5xx status; the message is written for the user.
A blurry, dark, or unreadable photo returns 422.

`POST /api/reset` forgets the conversation. `GET /api/health` reports status.

**Memory.** The last six exchanges per browser session are included in the prompt, so follow-up
questions work. The session is tracked with a cookie when the page is served by this backend; a
client on another origin can send the `meta.session_id` it received as the `session_id` field.
Memory lives in process and is gone on restart.

## Layout

| File | Role |
| --- | --- |
| `attunement/server.py` | HTTP routes, validation, sessions, serving the frontend |
| `attunement/quality.py` | Photo decoding, blur and brightness checks, resizing |
| `attunement/emotion.py` | Emotion providers (HTTP, Python, Ollama vision) and output normaliser |
| `attunement/prompting.py` | Emotion → text, tone guidance, combined prompt, system prompt |
| `attunement/ollama.py` | Local LLM client |
| `attunement/memory.py` | Per-session conversation memory |

## Tests

```bash
backend/.venv/bin/pip install -r backend/requirements-dev.txt
backend/.venv/bin/python -m pytest backend/tests
```

The tests use a stand-in for Ollama, so they run without any model installed.
