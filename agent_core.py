"""agent_core.py — OpenAI Responses API + web search core engine"""

import json
import re
import time
from functools import lru_cache
from typing import Any

import openai

from config import OPENAI_API_KEY, OPENAI_MODEL, SYSTEM_PROMPT

client = openai.OpenAI(api_key=OPENAI_API_KEY)


# ── Response parsing ──────────────────────────────────────────────────────────

def _extract_json(text: str) -> list[dict]:
    """Extract JSON array from raw model output robustly."""
    # Strip code fences if present
    text = re.sub(r"```(?:json)?", "", text).strip()
    # Find first [ ... ] block
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        return json.loads(match.group())
    raise ValueError("No JSON array found in response")


def _validate_item(item: dict) -> dict:
    """Ensure all required keys exist with sensible defaults."""
    defaults = {
        "name": "Unknown Model",
        "description": "No description available.",
        "parameters": "unknown",
        "features": [],
        "tool_support": "unknown",
        "provider": "unknown",
        "cost": "unknown",
        "suitability_score": 5,
    }
    return {**defaults, **item}


def _parse_response(raw: str) -> list[dict]:
    try:
        items = _extract_json(raw)
        return [_validate_item(i) for i in items if isinstance(i, dict)]
    except (json.JSONDecodeError, ValueError):
        # Fallback: return single error card
        return [_validate_item({
            "name": "Parse Error",
            "description": f"Could not parse model response. Raw: {raw[:200]}",
        })]


# ── API call ──────────────────────────────────────────────────────────────────

def _call_responses_api(query: str) -> str:
    """Call OpenAI Responses API with web_search tool enabled."""
    response = client.responses.create(
        model=OPENAI_MODEL,
        tools=[{"type": "web_search_preview"}],
        instructions=SYSTEM_PROMPT,
        input=f"Agentic workflow query: {query}",
    )
    # Extract text output from response
    for block in response.output:
        if hasattr(block, "content"):
            for part in block.content:
                if hasattr(part, "text"):
                    return part.text
        if hasattr(block, "text"):
            return block.text
    return str(response.output)


# ── Public API ────────────────────────────────────────────────────────────────

def get_llm_recommendations(query: str, retries: int = 2) -> list[dict]:
    """
    Main entry point. Returns list of LLM recommendation dicts.
    Retries on rate limit with exponential backoff.
    """
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not set in .env")

    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            raw = _call_responses_api(query)
            results = _parse_response(raw)
            if results:
                return results
        except openai.RateLimitError as e:
            last_error = e
            wait = 2 ** attempt * 5
            time.sleep(wait)
        except openai.APIConnectionError as e:
            raise ConnectionError(f"OpenAI API unreachable: {e}") from e
        except openai.AuthenticationError as e:
            raise ValueError(f"Invalid OpenAI API key: {e}") from e
        except Exception as e:
            last_error = e
            time.sleep(2)

    raise RuntimeError(f"Failed after {retries} retries: {last_error}")


def check_openai_connection() -> bool:
    """Quick connectivity check without burning tokens."""
    try:
        if not OPENAI_API_KEY:
            return False
        client.models.list()
        return True
    except Exception:
        return False
