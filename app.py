import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from cv_agent.app import router as cv_router
from question_and_answer_agent.app import router as exam_router
from interview_agent.app import router as interview_router
from Test_Cheating_Detection.app import router as proctor_router
from candidate_agent.app import router as candidate_router

app = FastAPI(title="Pantheon AI Hiring Agents")

# Only the frontend may call the API from a browser; set ALLOWED_ORIGINS="https://a.com,https://b.com" in prod.
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(cv_router, prefix="/cv-agent")
app.include_router(exam_router, prefix="/exam-generation-agent")
app.include_router(interview_router, prefix="/interview-agent")
app.include_router(proctor_router, prefix="/proctor-agent")
app.include_router(candidate_router, prefix="/candidate-agent")

if __name__ == "__main__":
    import uvicorn

    # Localhost by default: the API has no login, so don't expose it to the network by accident.
    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))
