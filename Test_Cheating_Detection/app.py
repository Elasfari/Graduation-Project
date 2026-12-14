import os
import tempfile

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from Test_Cheating_Detection.detection import process_candidate_exam
from Test_Cheating_Detection.generate_pics_from_videos import extract_frames

router = APIRouter()

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def _analyze(video_bytes: bytes, ext: str, candidate_name: str) -> dict:
    # A private temp folder per request, so two uploads never share files.
    with tempfile.TemporaryDirectory() as work_dir:
        video_path = os.path.join(work_dir, "exam" + ext)
        frames_dir = os.path.join(work_dir, "frames")
        with open(video_path, "wb") as f:
            f.write(video_bytes)
        # Sample one frame every 2 seconds, then run YOLO + MediaPipe on each frame
        extract_frames(video_path, frames_dir, 2)
        return process_candidate_exam(candidate_name, frames_dir)


@router.post("/check-cheating/")
async def upload_video(file: UploadFile = File(...), candidate_name: str = Form(...)):
    ext = os.path.splitext(file.filename or "")[-1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported video format.")
    # Heavy CPU work runs off the event loop so other requests keep being served.
    return await run_in_threadpool(_analyze, await file.read(), ext, candidate_name)
