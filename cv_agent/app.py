import os
import tempfile

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from cv_agent.agent import choose_best_candiate, generate_job_detailss
from cv_agent.cv_processor import extract_text_from_pdf, index_resume_to_pinecone

# Plain `def` endpoints: FastAPI runs them in a thread pool, so slow LLM calls don't block the server.
router = APIRouter()

@router.post("/upload-resume_to_pinecone/")
def upload_pdf(
    file: UploadFile = File(...),
    id_key: str = Form(...)  # Form field required
):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Never build file paths from user input
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(file.file.read())
        temp_path = tmp.name

    try:
        text = extract_text_from_pdf(temp_path)
        if not text.strip():
            raise HTTPException(status_code=400, detail="PDF has no extractable text.")

        doc_id = index_resume_to_pinecone(doc_id=id_key, filename=file.filename, text=text)

        return JSONResponse(content={
            "message": "Resume uploaded and indexed successfully.",
            "pinecone_id": doc_id
        })

    finally:
        os.remove(temp_path)


@router.post("/choose_best_resume/")
def choose_best_resume(request_body: dict):
    job_description = request_body.get("job_description")
    if not job_description:
        raise HTTPException(status_code=400, detail="Job description is required")
    summary = choose_best_candiate(job_description)

    return JSONResponse(content=
        summary
    )

@router.post("/generate_job_details/")
def generate_job_details(request_body: dict):
    try:
        job_title = request_body.get("job_title")
        department = request_body.get("department")
        employment_type = request_body.get("employment_type")
        experience_level = request_body.get("experience_level")

        if not all([job_title, department, employment_type, experience_level]):
            raise HTTPException(status_code=400, detail="Missing required fields")

        result = generate_job_detailss(
            job_title=job_title,
            department=department,
            employment_type=employment_type,
            experience_level=experience_level
        )
        return JSONResponse(content=result)
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))
