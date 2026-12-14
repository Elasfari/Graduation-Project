# Run from the repo root:  python -m pytest cv_agent
import os

os.environ.setdefault("OPENAI_API_KEY", "test")  # clients are built at import; no network is used
os.environ.setdefault("PINECONE_API_KEY", "test")

from cv_agent.agent import pick_candidate  # noqa: E402

RESUMES = [{"ID": "a1", "filename": "ali.pdf", "score": 0.82}, {"ID": "b2", "filename": "bo.pdf", "score": 0.4}]


def test_known_id_returns_its_similarity_score():
    out = pick_candidate({"best_candidate_id": "b2", "reason": "fits"}, RESUMES)
    assert out["confidence_score"] == 0.4
    assert out["best_candidate_name"] == "bo.pdf"  # falls back to the file name


def test_made_up_id_is_an_error_not_a_crash():
    assert "error" in pick_candidate({"best_candidate_id": "zz"}, RESUMES)
