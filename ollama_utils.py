"""ollama_utils.py — Local Ollama model utilities"""

from __future__ import annotations

import re
import requests

from config import OLLAMA_BASE_URL

# ── Connectivity ──────────────────────────────────────────────────────────────

def is_ollama_running() -> bool:
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


# ── Model listing ─────────────────────────────────────────────────────────────

def _parse_size(size_bytes: int | None) -> str:
    if not size_bytes:
        return "unknown"
    gb = size_bytes / 1e9
    return f"{gb:.1f} GB"


def _infer_family(name: str) -> str:
    name_lower = name.lower()
    families = {
        "llama": "LLaMA",
        "mistral": "Mistral",
        "qwen": "Qwen",
        "gemma": "Gemma",
        "phi": "Phi",
        "deepseek": "DeepSeek",
        "codellama": "CodeLlama",
        "falcon": "Falcon",
        "vicuna": "Vicuna",
        "orca": "Orca",
    }
    for key, family in families.items():
        if key in name_lower:
            return family
    return "Unknown"


def _extract_params(name: str) -> str:
    """Extract parameter count from model name string."""
    match = re.search(r"(\d+\.?\d*)[bB]", name)
    return f"{match.group(1)}B" if match else "unknown"


def list_local_models() -> list[dict]:
    """Return list of locally installed Ollama models with metadata."""
    if not is_ollama_running():
        return []
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        r.raise_for_status()
        models = r.json().get("models", [])
        result = []
        for m in models:
            raw_name: str = m.get("name", "")
            base_name = raw_name.split(":")[0]
            result.append({
                "name": raw_name,
                "family": _infer_family(base_name),
                "parameters": _extract_params(raw_name),
                "size": _parse_size(m.get("size")),
                "provider": "local (Ollama)",
                "cost": "free",
                "privacy": "full",
                "latency": "low",
            })
        return result
    except Exception:
        return []


# ── Suitability scoring ───────────────────────────────────────────────────────

_AGENTIC_KEYWORDS: list[str] = [
    "code", "tool", "agent", "function", "instruct", "chat",
    "llama", "mistral", "qwen", "deepseek", "phi",
]


def score_local_model(model: dict, query: str) -> int:
    """Simple keyword-based suitability score 1-10 for a local model vs query."""
    score = 5
    name_lower = model["name"].lower()
    query_lower = query.lower()

    for kw in _AGENTIC_KEYWORDS:
        if kw in name_lower:
            score += 1
        if kw in query_lower and kw in name_lower:
            score += 1

    # Larger models generally more capable
    try:
        param_num = float(model["parameters"].replace("B", ""))
        if param_num >= 30:
            score += 1
    except Exception:
        pass

    return min(score, 10)


def enrich_local_models(models: list[dict], query: str) -> list[dict]:
    """Add suitability_score to each local model relative to the query."""
    for m in models:
        m["suitability_score"] = score_local_model(m, query)
    return sorted(models, key=lambda x: x["suitability_score"], reverse=True)


# ── Optional: test prompt ─────────────────────────────────────────────────────

def test_model_prompt(model_name: str, prompt: str) -> str:
    """Send a test prompt to an Ollama model and return the response."""
    try:
        r = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={"model": model_name, "prompt": prompt, "stream": False},
            timeout=60,
        )
        r.raise_for_status()
        return r.json().get("response", "No response")
    except Exception as e:
        return f"Error: {e}"
