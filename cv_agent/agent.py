import os
from typing import List, Optional

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import JsonOutputParser
from langchain_openai import ChatOpenAI

from cv_agent.cv_processor import index, namespace

llm = ChatOpenAI(model_name="gpt-4.1-mini", temperature=0.2, api_key=os.getenv("OPENAI_API_KEY"))
parser = JsonOutputParser()  # tolerates ```json fences in LLM replies

# === Step 1: Retrieve top-K resumes ===
def search_resumes(job_description: str, top_k: int = 3, filters: Optional[dict] = None) -> List[dict]:
    """Search resumes in Pinecone using a job description as the query."""
    results = index.search(
        namespace=namespace,
        query={
            "inputs": {"text": job_description},
            "top_k": top_k,
            "filter": filters or {}
        },
        fields=["filename", "file_content", "ID"]
    )

    resumes = []
    seen = set()
    for hit in results["result"]["hits"]:
        row = hit["fields"]
        content = row.get("file_content", "")
        if content not in seen:
            seen.add(content)
            resumes.append({
                "ID": hit["_id"],
                "filename": row.get("filename", "Unnamed"),
                "content": content,
                "score": hit["_score"]
            })

    return resumes

# === Step 2: Compare and Summarize ===
def generate_summary(job_description: str, resumes: list):
    resume_texts = "\n\n".join([
        f"Candidate ID: {res['ID']}\n\nResume Content:\n{res['content']}"
        for res in resumes
    ])

    prompt = f"""
You are a smart hiring assistant AI designed to evaluate candidates based on job fit.

INSTRUCTIONS:
- Carefully read the provided job description.
- Review the resumes of each candidate.
- Determine the candidate who is the best overall match.
- Justify your choice clearly based on alignment with required skills, relevant experience, and educational background.

JOB DESCRIPTION:
{job_description}

CANDIDATE RESUMES:
{resume_texts}

OUTPUT FORMAT (JSON):
{{
  "best_candidate_id": "(insert ID of candidate)",
  "best_candidate_name": "(insert name of candidate)" infer it from the resume,
  "reason": "Brief but clear explanation why this candidate is the best match for the job, including specific skills, experience, or education that align with the job description.",
  "email": "(insert email of candidate if available)"
}}
"""
    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content


def choose_best_candiate(job_description: str, top_k: int = 3) -> dict:
    """Main function to search resumes and generate a summary."""
    top_resumes = search_resumes(job_description, top_k=top_k)
    if not top_resumes:
        return {"error": "No resumes found matching the job description."}

    parsed_output = parser.parse(generate_summary(job_description, top_resumes))
    return pick_candidate(parsed_output, top_resumes)


def pick_candidate(parsed_output: dict, top_resumes: List[dict]) -> dict:
    """Match the LLM's pick to a retrieved resume; never trust an ID it made up."""
    target_id = str(parsed_output.get("best_candidate_id", ""))
    result = next((item for item in top_resumes if item["ID"] == target_id), None)
    if result is None:
        return {"error": f"The model picked an unknown candidate ID: {target_id!r}."}
    return {
        "best_candidate_id": target_id,
        "best_candidate_name": parsed_output.get("best_candidate_name") or result["filename"],
        "reason": parsed_output.get("reason", ""),
        "confidence_score": result["score"],  # Pinecone similarity of this resume to the job
        "email": parsed_output.get("email", "Unknown")
    }


def generate_job_detailss(job_title: str, department: str, employment_type: str, experience_level: str) -> dict:
    prompt = (
        f"Create a job description and list of responsibilities and requirements for the following role:\n\n"
        f"Job Title: {job_title}\n"
        f"Department: {department}\n"
        f"Employment Type: {employment_type}\n"
        f"Experience Level: {experience_level}\n\n"
        f"Return the result strictly in the following JSON format:\n\n"
        f"""{{
  "job_description": "...",
  "responsibilities": ["...", "...", "..."],
  "requirements": "..."
}}"""
f"Be as detailed as possible, including specific skills, qualifications, and any other relevant information."
    )

    content = llm.invoke([HumanMessage(content=prompt)]).content
    try:
        return parser.parse(content)
    except Exception:
        raise ValueError("LLM did not return valid JSON. Raw output:\n" + content)

