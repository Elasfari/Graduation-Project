import os
from typing import List, Literal, Optional

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from apis import (build_questions_payload, choose_best_resume, create_assessment_supabase,
                  create_job_supabase, generate_questions, get_job_supabase)
from prompts import prompt

load_dotenv()

FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:3000")


@tool
def create_job(
    job_name: str,
    location: str,
    job_type: Literal["full-time", "part-time"],
    salary: int,
    experience_level: Literal["entry-level", "mid-level", "senior-level"],
    responsibility: Optional[str] = None,
    job_description: Optional[str] = None,
    currency: str = "USD",
    department: str = "Engineering and Computer Science",
    skills: Optional[List[str]] = None,
    requirements: Optional[List[str]] = None,
) -> str:
    """
    Creates a new job listing in the database.

    Required: job_name, location, job_type ("full-time" or "part-time"), salary,
    experience_level ("entry-level", "mid-level" or "senior-level").
    Optional: responsibility and job_description (generate them if the user gives none),
    currency (default "USD"), department, skills and requirements (you can infer these).
    """
    job = create_job_supabase({
        "title": job_name,
        "location": location,
        "type": job_type,
        "responsibilities": responsibility,
        "salary_min": salary,
        "salary_max": salary + 1000,  # the form takes one number; store a small range around it
        "salary_currency": currency,
        "description": job_description or "Generated description based on provided details.",
        "status": "draft",
        "department": department,
        "created_by": None,
        "skills": skills or [],
        "requirements": requirements or [],
        "benefits": "401k",
        "experience_level": experience_level,
    })
    return f"Job '{job_name}' created with id '{job['id']}'. View it at {FRONTEND_URL}/recruiter/jobs/{job['id']}"


@tool
def create_exam(job_name: str, num_questions: int = 5, candidate_id: Optional[str] = None) -> str:
    """
    Creates an exam with questions generated from an existing job's description.

    Parameters:
    - job_name: exact title of an existing job
    - num_questions: number of questions (default 5)
    - candidate_id: optional id of the candidate the exam is assigned to
    """
    jobs = get_job_supabase(job_name)
    if not jobs:
        return f"No job found with name '{job_name}'. Create the job first or check the name."
    job = jobs[0]
    questions = build_questions_payload(generate_questions(job["description"], num_questions))
    assessment = create_assessment_supabase({
        "title": f"{job_name} Exam (AI generated)",
        "description": job["description"],
        "duration": 60,  # minutes
        "passing_score": 70,
        "instructions": "Answer all questions to the best of your ability.",
        "questions": questions,
        "type": "technical",
        "status": "scheduled",
        "candidate_id": candidate_id,
    })
    return (f"Exam for '{job_name}' created with {len(questions)} questions. "
            f"View it at {FRONTEND_URL}/recruiter/assessments/{assessment['id']}")


@tool
def select_best_candidate(job_name: str) -> str:
    """
    Selects the best candidate for the given job.
    Returns the candidate's name, id, email and the reason for the choice.
    """
    jobs = get_job_supabase(job_name)
    if not jobs:
        return f"No job found with name '{job_name}'. Please check the job name and try again."
    best = choose_best_resume(jobs[0]["description"])
    if "error" in best:
        return f"Could not pick a candidate: {best['error']}"
    return (f"The best candidate for '{job_name}' is {best['best_candidate_name']} "
            f"(ID {best['best_candidate_id']}, email {best['email']}). Reason: {best['reason']}")


tools = [select_best_candidate, create_job, create_exam]

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.4, api_key=os.getenv("OPENAI_API_KEY"))

# Prebuilt ReAct graph: the LLM decides which tool to call, LangGraph runs it and loops.
agent_executor = create_react_agent(llm, tools, prompt=prompt)
