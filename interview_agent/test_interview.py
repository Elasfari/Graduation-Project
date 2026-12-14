import base64
import json
import os
import tempfile
from unittest.mock import patch

os.environ.setdefault("OPENAI_API_KEY", "test")
os.environ.setdefault("DEEPFACE_HOME", tempfile.gettempdir())

import pytest

from interview_agent import emotion
from interview_agent.emotion import analyze_emotional_state, infer_confidence, infer_stress
from interview_agent.pixtral import analyze_with_pixtral_model, format_messages
from interview_agent.technical_depth_analysis import calculate_grade, run_exam_pipeline


def test_calculate_grade_empty():
    assert calculate_grade([]) == 0.0


def test_calculate_grade_mixed_verdicts():
    evaluations = [
        {"evaluation": {"verdict": "Correct"}},
        {"evaluation": {"verdict": "Partially Correct"}},
        {"evaluation": {"verdict": "Incorrect"}},
    ]
    assert calculate_grade(evaluations) == 50.0


def test_calculate_grade_case_and_whitespace():
    evaluations = [
        {"evaluation": {"verdict": "  partially correct "}},
        {"evaluation": {"verdict": "  CORRECT  "}},
        {"evaluation": {"verdict": "INCORRECT"}},
        {"evaluation": {"verdict": "Not Correct"}},
    ]
    assert calculate_grade(evaluations) == 37.5


def test_run_exam_pipeline_length_mismatch_raises_value_error():
    with pytest.raises(ValueError):
        run_exam_pipeline(["q1", "q2"], ["g1"], ["a1"])


def test_infer_confidence():
    assert infer_confidence({"happy": 45, "neutral": 35, "fear": 5, "sad": 5}) == "High confidence"
    assert infer_confidence({"happy": 10, "neutral": 20, "fear": 25, "sad": 20}) == "Low confidence"
    assert infer_confidence({"happy": 30, "neutral": 30, "fear": 15, "sad": 15}) == "Moderate confidence"


def test_infer_stress():
    assert infer_stress({"fear": 20, "angry": 20, "sad": 15, "happy": 25, "neutral": 20}) == "High stress"
    assert infer_stress({"fear": 5, "angry": 5, "sad": 5, "happy": 35, "neutral": 35}) == "Relaxed"
    assert infer_stress({"fear": 15, "angry": 10, "sad": 15, "happy": 25, "neutral": 25}) == "Mildly stressed"


def test_pixtral_format_messages_attaches_images(tmp_path):
    img_bytes = b"\xff\xd8\xff\xe0fakejpeg"
    img_path = tmp_path / "snap.jpg"
    img_path.write_bytes(img_bytes)

    metadata = {
        "emotion_distribution": {"happy": 80.0, "neutral": 20.0},
        "confidence_inference": "High confidence",
        "stress_inference": "Relaxed",
        "snapshots": {
            "fear_over_50_frame": "not_found",
            "peak_happy_frame": 10,
            "peak_stress_frame": 20,
        },
    }
    messages = format_messages(metadata, [str(img_path)])
    assert messages[0]["role"] == "system"
    user_content = messages[1]["content"]
    assert isinstance(user_content, list)
    assert user_content[0]["type"] == "text"
    expected_url = f"data:image/jpeg;base64,{base64.b64encode(img_bytes).decode('utf-8')}"
    assert user_content[1] == {"type": "image_url", "image_url": expected_url}


def test_pixtral_missing_report_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        analyze_with_pixtral_model(str(tmp_path))


def test_analyze_emotional_state_records_fear_frame_and_returns_result(tmp_path):
    class FakeFrame:
        def copy(self):
            return self

    class FakeCap:
        def __init__(self, n_frames):
            self.n = n_frames
            self.i = 0

        def get(self, prop):
            return self.n

        def isOpened(self):
            return self.i <= self.n

        def read(self):
            if self.i < self.n:
                self.i += 1
                return True, FakeFrame()
            return False, None

        def release(self):
            pass

    analyses = [
        [{"dominant_emotion": "fear", "emotion": {"fear": 75.0, "happy": 5.0, "angry": 10.0, "sad": 10.0}}],
        [{"dominant_emotion": "happy", "emotion": {"fear": 5.0, "happy": 80.0, "angry": 5.0, "sad": 10.0}}],
        [{"dominant_emotion": "neutral", "emotion": {"fear": 5.0, "happy": 20.0, "angry": 5.0, "sad": 5.0}}],
    ]
    written = []

    with (
        patch.object(emotion.cv2, "VideoCapture", return_value=FakeCap(3)),
        patch.object(emotion.cv2, "imwrite", side_effect=lambda p, f: written.append(p) or True),
        patch.object(emotion.DeepFace, "analyze", side_effect=analyses),
    ):
        output_dir = str(tmp_path / "out")
        result = analyze_emotional_state("dummy.mp4", frame_interval=1, output_dir=output_dir)

    assert result["snapshots"]["fear_over_50_frame"] == "frame_0"
    assert result["snapshots"]["peak_happy_frame"] == 1
    assert result["snapshots"]["peak_stress_frame"] == 0
    saved = json.loads((tmp_path / "out" / "confidence_stress_analysis.json").read_text())
    assert saved == result
    assert any(p.startswith(output_dir) and "fear_over_50_frame_0.jpg" in p for p in written)



def test_sentiment_fallback_builds_and_makes_no_verdict():
    from interview_agent.sentiment_analysis import create_fallback_analysis

    result = create_fallback_analysis("hello")
    assert "Not assessed" in result.hiring_recommendation
    assert result.confidence_in_recommendation == 0.0
