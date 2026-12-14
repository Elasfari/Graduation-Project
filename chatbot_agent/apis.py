import os
import re

import requests

SUPABASE_URL = os.getenv("SUPABASE_URL")  # the PostgREST base, e.g. https://<project>.supabase.co/rest/v1
API_KEY = os.getenv("SUPABASE_API_KEY")
PANTHEON_API_URL = os.getenv("PANTHEON_API_URL", "http://localhost:8000")
TIMEOUT = (5, 120)  # connect, read seconds: the agents call LLMs, so reads can be slow

HEADERS = {
    "apikey": API_KEY,
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
    # Ask Supabase to return the created row, so we get its id without a second lookup.
    "Prefer": "return=representation",
}


def get_job_supabase(job_title: str) -> list:
    """Jobs whose title matches exactly (empty list if none)."""
    resp = requests.get(f"{SUPABASE_URL}/jobs", headers=HEADERS,
                        params={"title": f"eq.{job_title}", "select": "*"}, timeout=TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def _insert(table: str, row: dict) -> dict:
    resp = requests.post(f"{SUPABASE_URL}/{table}", headers=HEADERS, json=row, timeout=TIMEOUT)
    resp.raise_for_status()
    return resp.json()[0]


def create_job_supabase(job_data: dict) -> dict:
    """Insert a job and return the created row."""
    return _insert("jobs", job_data)


def create_assessment_supabase(assessment_data: dict) -> dict:
    """Insert an assessment and return the created row."""
    return _insert("assessments", assessment_data)


DEFAULT_PT = {
    "multiple_choice": (10, 5),
    "true_false":      (5,  2),
    "coding":          (15, 10),
    "essay":           (20, 10),
}

# exam agent "types" -> Supabase question type
TYPE_MAP = {"mcq": "multiple_choice"}


def generate_questions(job_description: str, num_questions: int) -> dict:
    """Call the exam-generation agent and return its raw JSON."""
    resp = requests.post(f"{PANTHEON_API_URL}/exam-generation-agent/generate-questions",
                         json={"job_description": job_description, "num_questions": num_questions},
                         timeout=TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def build_questions_payload(gen: dict) -> list:
    """
    Takes the raw {'questions', 'answers', 'types', 'difficulties', 'domains'}
    and returns a list of fully-formed question objects ready for Supabase.
    """
    out = []
    for i, (q_text, ans, t, diff, dom) in enumerate(zip(
        gen["questions"], gen["answers"], gen["types"], gen["difficulties"], gen["domains"]
    )):
        qtype = TYPE_MAP.get(t, t)
        qobj = {
            "id": f"q{i+1}",
            "type": qtype,
            "content": q_text,
            "difficulty": diff,
            "domain": dom,
            "answer": ans,
        }

        if t == "mcq":
            lines = q_text.split("\n")
            qobj["content"] = lines[0]
            # option lines look like 'A) foo'; the answer looks like 'B) ...'
            qobj["options"] = [ln.split(") ", 1)[1] for ln in lines[1:] if re.match(r"^[A-Z]\) ", ln)]
            letter = re.match(r"^([A-Z])\)", ans)
            qobj["correctAnswer"] = ord(letter.group(1)) - ord("A") if letter else 0
        elif t == "true_false":
            qobj["options"] = ["True", "False"]
            qobj["correctAnswer"] = 0 if ans.strip().split(".")[0].lower() == "true" else 1

        qobj["points"], qobj["timeLimit"] = DEFAULT_PT.get(qtype, (10, 5))
        out.append(qobj)
    return out


def choose_best_resume(job_description: str) -> dict:
    resp = requests.post(f"{PANTHEON_API_URL}/cv-agent/choose_best_resume/",
                         json={"job_description": job_description}, timeout=TIMEOUT)
    if resp.ok:
        return resp.json()
    return {"error": f"{resp.status_code}: {resp.text}"}
