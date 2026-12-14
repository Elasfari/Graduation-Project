# Run from chatbot_agent/:  python -m pytest test_apis.py
from apis import build_questions_payload


def test_mcq_and_true_false_are_parsed():
    gen = {
        "questions": ["Pick one\nA) red\nB) blue", "The sky is blue."],
        "answers": ["B) blue", "True."],
        "types": ["mcq", "true_false"],
        "difficulties": ["easy", "easy"],
        "domains": ["python", "python"],
    }
    mcq, tf = build_questions_payload(gen)
    assert mcq["type"] == "multiple_choice"
    assert mcq["content"] == "Pick one"
    assert mcq["options"] == ["red", "blue"]
    assert mcq["correctAnswer"] == 1
    assert tf["correctAnswer"] == 0
    assert (tf["points"], tf["timeLimit"]) == (5, 2)
