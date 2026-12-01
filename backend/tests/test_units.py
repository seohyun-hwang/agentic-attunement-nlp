import pytest
from conftest import make_image

from attunement.emotion import Emotion, EmotionReading, normalize
from attunement.memory import SessionMemory, Turn
from attunement.ollama import Ollama
from attunement.prompting import DEFAULT_TONE, build_messages, combine, describe_emotion, tidy, tone_for
from attunement.quality import PhotoError, prepare_photo, sharpness_score


def labels(raw):
    return [(e.label, e.confidence) for e in normalize(raw).emotions]


@pytest.mark.parametrize("raw, expected", [
    ("Happy", [("happy", None)]),
    (["happy", "surprised"], [("happy", None), ("surprised", None)]),
    ({"emotion": "sad", "confidence": 0.8}, [("sad", 0.8)]),
    ({"label": "angry", "score": 0.6}, [("angry", 0.6)]),
    ({"happy": 0.7, "sad": 0.2, "angry": 0.05}, [("happy", 0.7), ("sad", 0.2)]),
    ({"emotions": [{"label": "fear", "confidence": 0.5}, {"label": "neutral", "confidence": 0.4}]},
     [("fear", 0.5), ("neutral", 0.4)]),
    ({"predictions": {"happy": 91.0, "sad": 4.0}}, [("happy", 0.91)]),
    ([{"dominant_emotion": "happy", "emotion": {"happy": 88.0, "neutral": 11.0, "sad": 1.0}}],
     [("happy", 0.88), ("neutral", 0.11)]),
    ([("surprise", 0.9), ("fear", 0.3)], [("surprise", 0.9), ("fear", 0.3)]),
    ({"face_visible": True, "emotions": [], "cues": []}, []),
    ({"emotion": "happy", "probabilities": [0.02, 0.9, 0.08]}, [("happy", None)]),
    ({"result": "happy", "confidence": 0.9}, [("happy", 0.9)]),
    ({"happy": 0.91, "sad": 0.04, "latency_ms": 35, "faces": 1}, [("happy", 0.91)]),
    ([[{"label": "joy", "score": 0.9}, {"label": "anger", "score": 0.05}]], [("joy", 0.9)]),
    (None, []), (42, []), ({}, []),
])
def test_normalize_accepts_many_shapes(raw, expected):
    assert labels(raw) == expected


def test_normalize_ranks_dedupes_and_caps():
    reading = normalize({"a": 0.2, "b": 0.9, "c": 0.5, "d": 0.4, "B": 0.3}, "x")
    assert [e.label for e in reading.emotions] == ["b", "c", "d"]
    assert reading.source == "x"
    assert normalize({"emotion": "calm", "cues": ["relaxed jaw", "relaxed jaw"]}).cues == ["relaxed jaw"]


def test_describe_and_combine():
    reading = EmotionReading([Emotion("anxious", 0.72), Emotion("tired", 0.2)], ["furrowed brow"])
    assert describe_emotion(reading) == "appears anxious (72%), possibly also tired (20%); visible cues: furrowed brow"
    prompt = combine("  Help me start my talk. ", reading)
    assert prompt.endswith("User message: Help me start my talk.")
    assert "anxious (72%)" in prompt and "uncertain" in prompt
    assert "weak" in describe_emotion(EmotionReading([Emotion("sad", 0.3)]))
    assert "no clear expression" in combine("hi", EmotionReading())


def test_tone_follows_the_strongest_emotion():
    def tone(label, confidence=0.8):
        return tone_for(EmotionReading([Emotion(label, confidence)]))
    assert "reassuring" in tone("anxious") and "reassuring" in tone("fearful") and "reassuring" in tone("nervous")
    assert "gentle" in tone("sad") and "practical" in tone("angry") and "upbeat" in tone("happy")
    assert "brief" in tone("tired") and "patient" in tone("confused")
    assert tone("neutral") == DEFAULT_TONE and tone_for(EmotionReading()) == DEFAULT_TONE
    assert tone("anxious", 0.3) == DEFAULT_TONE  # weak signal: do not over-read it
    assert "reassuring" in tone("anxious", None)
    assert "wistful" in tone("wistful")
    assert "Tone to use: calm and reassuring" in combine("hi", EmotionReading([Emotion("anxious", 0.8)]))


def test_tidy_strips_markdown():
    assert tidy("# Title\n**Bold** start\n* one\n  * two\n- three\n") == "Title\nBold start\n- one\n  - two\n- three"


def test_build_messages_includes_history_in_order():
    history = [Turn("first question", "first answer", "appears happy (90%)")]
    messages = build_messages("second question", EmotionReading([Emotion("sad")]), history)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert "first question" in messages[1]["content"] and "happy" in messages[1]["content"]
    assert messages[2]["content"] == "first answer"
    assert "second question" in messages[3]["content"]


def test_photo_checks():
    sharp, blurry = make_image(), make_image(blur=6)
    photo = prepare_photo(sharp, blur_threshold=12)
    assert photo.jpeg[:2] == b"\xff\xd8" and max(photo.width, photo.height) <= 1024
    assert photo.sharpness > 12
    with pytest.raises(PhotoError, match="blurry"):
        prepare_photo(blurry, blur_threshold=12)
    assert prepare_photo(blurry, blur_threshold=0).sharpness < 12  # check can be disabled
    with pytest.raises(PhotoError, match="dark"):
        prepare_photo(make_image(colour=(0, 0, 0), blur=30))
    with pytest.raises(PhotoError, match="read"):
        prepare_photo(b"not an image")
    with pytest.raises(PhotoError):
        prepare_photo(make_image("GIF"))
    assert prepare_photo(make_image("PNG")).width == 320 and prepare_photo(make_image("WEBP")).width == 320
    assert prepare_photo(make_image(size=(3000, 1500))).width == 1024


def test_memory_caps_and_forgets():
    memory = SessionMemory(max_turns=2, max_sessions=2)
    for i in range(3):
        memory.remember("s1", Turn(f"q{i}", f"a{i}"))
    assert [t.user for t in memory.history("s1")] == ["q1", "q2"]
    memory.remember("s2", Turn("q", "a"))
    memory.remember("s3", Turn("q", "a"))
    assert memory.history("s1") == []  # oldest session evicted
    memory.forget("s2")
    assert memory.history("s2") == []
    off = SessionMemory(max_turns=0)
    off.remember("s", Turn("q", "a"))
    assert off.history("s") == []


def test_model_matching():
    installed = ["llama3:latest", "gemma:7b"]
    assert Ollama.match("llama3", installed) == "llama3:latest"
    assert Ollama.match("gemma", installed) == "gemma:7b"
    assert Ollama.match("gemma:7b", installed) == "gemma:7b"
    assert Ollama.match("mistral", installed) is None


def test_normalize_accepts_numpy_like_values():
    class Scalar(float):  # stands in for numpy.float32, which is a numbers.Real but not a float subclass
        pass

    class Array:
        def tolist(self):
            return [{"dominant_emotion": "happy", "emotion": {"happy": 91.2, "sad": 4.0}}]

    assert labels({"happy": Scalar(0.9)}) == [("happy", 0.9)]
    assert [l for l, _ in labels(Array())] == ["happy"]


def test_unusual_photo_formats():
    import io
    from PIL import Image
    out = io.BytesIO()
    Image.effect_noise((200, 200), 60).convert("I").point(lambda v: v * 256).convert("I;16").save(out, format="PNG")
    assert prepare_photo(out.getvalue()).width == 200
    out = io.BytesIO()
    Image.new("L", (7000, 6000)).save(out, format="PNG")
    with pytest.raises(PhotoError, match="megapixels"):
        prepare_photo(out.getvalue())
