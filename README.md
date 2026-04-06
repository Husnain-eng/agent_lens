# 🔭 AgentLens — AI-Powered LLM Discovery for Agentic Workflows

> Mid-Term Project | SAI AI Engineering | NAVTTC · Corvit Systems · Digital Pakistan

AgentLens accepts a natural language description of an agentic AI workflow and returns structured LLM recommendations — powered by OpenAI Responses API with real-time web search, enriched with local Ollama model data.

---

## Project Structure

```
AgentLens/
├── app.py            # Streamlit UI
├── agent_core.py     # OpenAI Responses API engine
├── ollama_utils.py   # Local Ollama model utilities
├── config.py         # Settings & constants
├── requirements.txt  # Dependencies
├── .env.example      # Environment variable template
└── README.md
```

---

## Setup

### 1. Clone & create virtual environment
```bash
git clone https://github.com/YOUR_USERNAME/AgentLens.git
cd AgentLens
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Install & start Ollama
```bash
# Install from https://ollama.com
ollama serve
ollama pull llama3.2
ollama pull mistral
ollama pull qwen2.5
```

### 4. Run the app
```bash
streamlit run app.py
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | Your OpenAI API key (required) |
| `OPENAI_MODEL` | `gpt-4o` | Model used for recommendations |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |

---

## Example Queries

1. `I'm building a marketing automation agent for campaign creation, A/B testing and reporting. Recommend the best LLMs.`
2. `Best models for a customer support agentic workflow with tool calling and long context.`
3. `Which LLMs support function calling for a coding agent that writes and executes code?`

---

## Features

- **OpenAI Responses API** with `web_search_preview` — real-time LLM discovery
- **Structured JSON output** — name, description, parameters, features, tool support, cost, suitability score
- **Ollama integration** — lists local models with metadata and suitability scoring
- **Streamlit UI** — card layout, comparison table, sidebar status, search history
- **Bonus**: test any local Ollama model with a custom prompt directly in the UI
- **CSV export** of full comparison table

---

## Tech Stack

| Component | Technology |
|---|---|
| AI Engine | OpenAI Python SDK — Responses API + `web_search_preview` |
| Local Models | Ollama (llama3.2, mistral, qwen2.5) |
| UI | Streamlit |
| Data | Pandas |
| Config | python-dotenv |
| Language | Python 3.10+ |

---

## Author

**Muhammad Husnain** — Mechatronics & Control Engineering, UET Lahore  
GitHub: [github.com/Husnain-eng](https://github.com/Husnain-eng)
# agent_lens
