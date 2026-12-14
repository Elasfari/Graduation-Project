import logging
import os
import tempfile
from fastapi import APIRouter, Request, File, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from interview_agent.technical_depth_analysis import run_exam_pipeline
from interview_agent.speech_to_text import synthesize_and_encode_audio, transcribe_mp3
from interview_agent.emotion import analyze_emotional_state
from interview_agent.pixtral import analyze_with_pixtral_model
from interview_agent.report import analyze_video_workflow

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/transcribe-audio")
async def transcribe_audio(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1] or ".mp3"
    contents = await file.read()
    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = os.path.join(tmpdir, f"audio{ext}")
        with open(audio_path, "wb") as f:
            f.write(contents)
        text = await run_in_threadpool(transcribe_mp3, audio_path)

    return {"transcription": text}


@router.post("/text-to-speech")
async def text_to_speech(request: Request):
    data = await request.json()
    text = data.get("text")
    if not text or not isinstance(text, str):
        return JSONResponse(
            status_code=400,
            content={"error": "A valid 'text' field is required."}
        )
    audio_bytes = await run_in_threadpool(synthesize_and_encode_audio, text)
    return JSONResponse(
        content={"audio": audio_bytes}
    )


@router.post("/evaluate-exam")
async def evaluate(request: Request):
    data = await request.json()

    question_list = data.get("question_list")
    answer_list = data.get("answer_list")
    golden_answer_list = data.get("golden_answer_list")

    # Basic validation
    if not all(isinstance(lst, list) for lst in [question_list, answer_list, golden_answer_list]):
        return JSONResponse(
            status_code=400,
            content={"error": "All inputs must be lists of strings."}
        )

    if not (len(question_list) == len(answer_list) == len(golden_answer_list)):
        return JSONResponse(
            status_code=400,
            content={"error": "All lists must have the same length."}
        )

    if len(question_list) == 0:
        return JSONResponse(
            status_code=400,
            content={"error": "Input lists must not be empty."}
        )

    result = await run_in_threadpool(
        run_exam_pipeline,
        question_list=question_list,
        golden_answers_list=golden_answer_list,
        candidate_answers=answer_list,
    )

    return JSONResponse(content=result)


@router.post("/emotional-analysis")
async def emotional_analysis(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1] or ".mp4"
    contents = await file.read()
    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = os.path.join(tmpdir, f"video{ext}")
        output_dir = os.path.join(tmpdir, "output")
        with open(video_path, "wb") as f:
            f.write(contents)
        metrics = await run_in_threadpool(analyze_emotional_state, video_path, 2, output_dir)
        # Pixtral only writes the summary, so a Mistral outage must not lose the measured emotions.
        try:
            result = await run_in_threadpool(analyze_with_pixtral_model, output_dir)
        except Exception as e:
            logger.error(f"Pixtral summary unavailable: {e}")
            result = None

    return JSONResponse(content={
        "message": "Emotional analysis completed successfully.",
        "result": result,
        "metrics": metrics,
    })


@router.post("/interview-analysis")
async def interview_analysis(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1] or ".mp4"
    contents = await file.read()
    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = os.path.join(tmpdir, f"video{ext}")
        output_dir = os.path.join(tmpdir, "output")
        with open(video_path, "wb") as f:
            f.write(contents)
        result = await run_in_threadpool(analyze_video_workflow, video_path, output_dir)

    return JSONResponse(content={
        "message": "Interview analysis completed successfully.",
        "result": result
    })
