"""Turn an emotion reading into text and combine it with the user's message."""
from __future__ import annotations

from .emotion import EmotionReading
from .memory import Turn

SYSTEM_PROMPT = """You are Frame of Mind, a warm, perceptive assistant. Each user message comes with a \
private note in square brackets: an automated, uncertain estimate of the user's facial expression as they \
wrote, plus the tone to use. Use it the way an attentive friend uses a glance at someone's face.

Rules:
1. Answer the user's actual request directly and fully in this reply. Give a concrete answer now; ask a \
clarifying question only if answering is impossible without it.
2. Follow the tone given in the note. It changes how you say things, never what was asked.
3. The note is private. Never quote it or refer to it, and never say how the user looks or appears \
("you look…", "you're looking…", "I can see…", "you seem…", "you're feeling…"). Never mention photos, cameras, percentages, or \
the note itself. Never comment on appearance. Speak about the situation, not their face.
4. If the user's words and the note disagree, trust the words.
5. Be concise: a short paragraph or a few short lines. Plain text only: no markdown, no asterisks, no \
headings. For a list, put each item on its own line starting with "- "."""

# Step 4 of the pipeline: an emotion label becomes plain-language guidance for the LLM.
# Each family lists the labels it covers (checked as substrings) and the tone that fits.
TONE_GUIDE: list[tuple[tuple[str, ...], str]] = [
    (("anxi", "nervous", "fear", "afraid", "scared", "worr", "stress", "tense", "overwhelm", "panic"),
     "calm and reassuring. Open with one short sentence acknowledging that the situation can be "
     "nerve-racking, then give the answer in small, concrete, doable steps and end on encouragement"),
    (("sad", "down", "unhappy", "depress", "disappoint", "hurt", "lonely", "grief", "upset"),
     "gentle and kind. Open with one short sentence acknowledging that this sounds hard, keep the answer "
     "simple and supportive, and do not be falsely cheerful"),
    (("ang", "frustrat", "annoy", "irritat", "mad", "disgust", "contempt"),
     "steady, direct, and practical. Open with one short sentence acknowledging that the situation is "
     "frustrating, then get straight to the most useful fix without filler or cheerleading"),
    (("happy", "happi", "joy", "excit", "delight", "amus", "smil", "cheer", "proud", "enthusias"),
     "upbeat and energetic. Match their good mood, be playful where it fits, and build on their momentum"),
    (("surpris", "shock", "amaze", "astonish"),
     "grounding and clear. Orient them first with the single most important point, then the details"),
    (("tired", "sleep", "exhaust", "fatigue", "bored", "drain"),
     "soft and brief. Keep it short and low-effort to read: the essential answer first, at most three points"),
    (("confus", "puzzl", "uncertain", "unsure", "doubt", "skeptic", "thinking", "focus", "concentrat"),
     "patient and clear. Explain simply, one idea at a time, with a concrete example"),
    (("neutral", "calm", "relax", "content", "serious", "composed"),
     "friendly, clear, and to the point"),
]
DEFAULT_TONE = "friendly, clear, and to the point"
WEAK_SIGNAL = 0.45


def tone_for(reading: EmotionReading) -> str:
    """Pick tone guidance from the strongest emotion. A weak signal keeps the neutral default."""
    if not reading.emotions:
        return DEFAULT_TONE
    top = reading.emotions[0]
    if top.confidence is not None and top.confidence < WEAK_SIGNAL:
        return DEFAULT_TONE
    for keys, tone in TONE_GUIDE:
        if any(key in top.label for key in keys):
            return tone
    return "warm and attentive, fitting someone who feels " + top.label


def tidy(text: str) -> str:
    """Small models still emit markdown; the page shows plain text, so strip the markup."""
    lines = []
    for line in text.replace("**", "").replace("__", "").splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("* ", "• ", "+ ")):
            line = line[: len(line) - len(stripped)] + "- " + stripped[2:].lstrip()
        elif stripped.startswith("#"):
            line = stripped.lstrip("#").strip()
        lines.append(line.rstrip())
    return "\n".join(lines).strip()


def _percent(confidence: float | None) -> str:
    return "" if confidence is None else " (" + str(round(confidence * 100)) + "%)"


def describe_emotion(reading: EmotionReading) -> str:
    """One sentence stating the reading, e.g. 'appears anxious (72%), possibly also tired (18%)'."""
    if not reading.emotions:
        return "no clear expression was detected"
    first, *rest = reading.emotions
    text = "appears " + first.label + _percent(first.confidence)
    if first.confidence is not None and first.confidence < 0.45:
        text = "may be " + first.label + _percent(first.confidence) + ", though the signal is weak"
    if rest:
        text += ", possibly also " + " or ".join(e.label + _percent(e.confidence) for e in rest)
    if reading.cues:
        text += "; visible cues: " + ", ".join(reading.cues)
    return text


def emotion_context(reading: EmotionReading) -> str:
    if not reading.emotions:
        return ("[Private note: no clear expression was detected, so respond to the words alone. "
                "Tone to use: " + DEFAULT_TONE + ".]")
    return ("[Private note (automated estimate, uncertain): the user " + describe_emotion(reading)
            + ". Tone to use: " + tone_for(reading) + ".]")


def combine(message: str, reading: EmotionReading) -> str:
    """The single prompt handed to the LLM for this turn: expression context plus the user's words."""
    return emotion_context(reading) + "\n\nUser message: " + message.strip()


def build_messages(message: str, reading: EmotionReading, history: list[Turn] | None = None) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history or []:
        context = "[Private note at the time: the user " + turn.emotion + ".]\n\n" if turn.emotion else ""
        messages.append({"role": "user", "content": context + "User message: " + turn.user})
        messages.append({"role": "assistant", "content": turn.assistant})
    messages.append({"role": "user", "content": combine(message, reading)})
    return messages
