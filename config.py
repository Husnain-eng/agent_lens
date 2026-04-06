"""config.py — AgentLens centralized configuration"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── OpenAI ────────────────────────────────────────────────────────────────────
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o")

# ── Ollama ────────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# ── App ───────────────────────────────────────────────────────────────────────
APP_TITLE: str = "AgentLens 🔭"
MAX_HISTORY: int = 10
CACHE_TTL: int = 300  # seconds

# ── Structured output schema (injected into prompt) ───────────────────────────
OUTPUT_SCHEMA: str = """
Return ONLY a valid JSON array. No markdown. No explanation. No code fences.
Schema per item:
{
  "name": "<model name>",
  "description": "<one sentence>",
  "parameters": "<param count or range, e.g. 7B / 70B / unknown>",
  "features": ["<feature1>", "<feature2>"],
  "tool_support": "<yes | no | partial>",
  "provider": "<e.g. OpenAI | Anthropic | Meta | Mistral | Google | open-source>",
  "cost": "<e.g. free | $X/1M tokens | open-source>",
  "suitability_score": <integer 1-10>
}
"""

# ── Prompt template ───────────────────────────────────────────────────────────
SYSTEM_PROMPT: str = (
    "You are an expert AI systems analyst. "
    "When given a query about an agentic AI workflow, "
    "use web search to find the 5–8 best LLMs for that use case as of today. "
    "Always return structured JSON only.\n\n"
    + OUTPUT_SCHEMA
)
