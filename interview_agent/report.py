import logging
import os
from openai import OpenAI
from interview_agent.speech_to_text import transcribe_mp3
from interview_agent.emotion import analyze_emotional_state
from interview_agent.pixtral import analyze_with_pixtral_model
from interview_agent.sentiment_analysis import format_analysis_report, analyze_interview_advanced

logger = logging.getLogger(__name__)


def beautify_analysis_with_llm(raw_sentiment: str, raw_pixtral: str) -> str:
    """
    Uses OpenAI to clean and structure sentiment and pixtral analysis results.
    Returns a polished, professional unified report string.
    """
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    prompt = f"""
You are a professional technical writer. Your task is to take a raw interview analysis report (formatted in markdown-style text, with \\n line breaks, metrics, and noise) and turn it into a beautiful, structured, readable executive report.

### Guidelines:
- Keep all major sections and subheadings, but format them clearly and professionally.
- Use appropriate emojis for headings (📊, 😌, 🧠, ✅, ⚠, 🔁, ❓, etc.) for visual clarity.
- Convert bullet points into paragraphs or bullet sections cleanly.
- Rephrase any percentages into context-aware insights.
- Remove markdown noise: *, **, hashtags, stray punctuation, etc.
- Ensure smooth transitions and formal tone suitable for a hiring manager or executive.

### Raw INTERVIEW REPORT:
{raw_sentiment}

### Raw PIXTRAL INSIGHTS:
{raw_pixtral}
"""

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": "You are a professional report formatter."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.5,
    )

    return response.choices[0].message.content.strip()


def analyze_video_workflow(video_path: str, output_dir: str) -> str:
    """
    Perform a complete analysis on a video.

    Workflow:
    1. Transcribe video audio using transcribe_mp3.
    2. Analyze sentiment from the transcribed text.
    3. Analyze emotional state from the video.
    """
    transcript = transcribe_mp3(video_path)
    sentiment_result = analyze_interview_advanced(transcript)
    analyze_emotional_state(video_path, 2, output_dir)
    raw_sentiment = format_analysis_report(sentiment_result)
    # The LLM steps only summarise and polish, so an outage returns the raw report instead of nothing.
    try:
        raw_pixtral = analyze_with_pixtral_model(output_dir)
    except Exception as e:
        logger.error(f"Pixtral summary unavailable: {e}")
        raw_pixtral = ""
    try:
        return beautify_analysis_with_llm(raw_sentiment, raw_pixtral)
    except Exception as e:
        logger.error(f"Report polishing unavailable: {e}")
        return f"{raw_sentiment}\n\n{raw_pixtral}".strip()