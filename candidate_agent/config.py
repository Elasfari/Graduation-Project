import os
from dotenv import load_dotenv

load_dotenv()

# Missing key only disables the LLM explanation; the score still works, so don't block startup.
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY") or "missing"
