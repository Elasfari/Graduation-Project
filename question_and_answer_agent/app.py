from fastapi import APIRouter
from pydantic import BaseModel, Field

from question_and_answer_agent.search_and_filter_agent import generate_questions

router = APIRouter()


class QuestionRequest(BaseModel):
    job_description: str = Field(..., min_length=1)
    num_questions: int = Field(1, ge=1, le=50)  # capped: each question costs Pinecone + LLM calls


@router.post("/generate-questions")
def generate_question(body: QuestionRequest):
    return generate_questions(body.job_description, body.num_questions)
