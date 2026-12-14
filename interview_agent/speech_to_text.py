import base64
import os
import whisper
from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs

load_dotenv()
Eleven_API_KEY = os.getenv("ELEVEN_API_KEY")
model = whisper.load_model("base")  # or "small", "medium", "large"


def transcribe_mp3(video_path: str) -> str:
    result = model.transcribe(video_path)
    return result["text"]


client = ElevenLabs(api_key=Eleven_API_KEY)

def synthesize_and_encode_audio(
    text: str,
    voice_id: str = "ThT5KcBeYPX3keUQqHPh",
    model_id: str = "eleven_multilingual_v2",
    output_format: str = "mp3_44100_128",
) -> str:
    audio = client.text_to_speech.convert(
        text=text,
        voice_id=voice_id,
        model_id=model_id,
        output_format=output_format,
    )
    audio_bytes = b''.join(audio)
    encoded_audio = base64.b64encode(audio_bytes).decode("utf-8")
    return encoded_audio