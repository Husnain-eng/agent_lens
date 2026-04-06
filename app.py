"""app.py — AgentLens Streamlit UI"""

import pandas as pd
import streamlit as st

from agent_core import check_openai_connection, get_llm_recommendations
from config import APP_TITLE, MAX_HISTORY
from ollama_utils import (
    enrich_local_models,
    is_ollama_running,
    list_local_models,
    test_model_prompt,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🔭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session state ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history: list[str] = []
if "last_results" not in st.session_state:
    st.session_state.last_results: list[dict] = []
if "last_query" not in st.session_state:
    st.session_state.last_query: str = ""

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.llm-card {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid #0f3460;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 16px;
    color: #e0e0e0;
}
.llm-card h3 { color: #4cc9f0; margin: 0 0 8px 0; }
.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
    margin: 2px;
}
.badge-green { background: #1a4a1a; color: #4ade80; border: 1px solid #4ade80; }
.badge-yellow { background: #3a3a0a; color: #facc15; border: 1px solid #facc15; }
.badge-red { background: #4a1a1a; color: #f87171; border: 1px solid #f87171; }
.badge-blue { background: #0a2a4a; color: #60a5fa; border: 1px solid #60a5fa; }
.score-bar {
    background: #0f3460;
    border-radius: 4px;
    height: 8px;
    margin-top: 6px;
}
.score-fill {
    background: linear-gradient(90deg, #4cc9f0, #4361ee);
    border-radius: 4px;
    height: 8px;
}
.status-ok { color: #4ade80; font-weight: 600; }
.status-err { color: #f87171; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _tool_badge(tool_support: str) -> str:
    ts = tool_support.lower()
    if ts == "yes":
        return '<span class="badge badge-green">✓ Tool Calling</span>'
    elif ts == "partial":
        return '<span class="badge badge-yellow">⚡ Partial</span>'
    return '<span class="badge badge-red">✗ No Tool Calling</span>'


def _score_badge(score: int) -> str:
    color = "badge-green" if score >= 8 else "badge-yellow" if score >= 5 else "badge-red"
    return f'<span class="badge {color}">Score: {score}/10</span>'


def _render_llm_card(model: dict) -> None:
    features_html = "".join(
        f'<span class="badge badge-blue">{f}</span>'
        for f in model.get("features", [])[:5]
    )
    score = model.get("suitability_score", 5)
    fill_pct = score * 10

    st.markdown(f"""
    <div class="llm-card">
        <h3>🤖 {model.get('name', 'Unknown')}</h3>
        <p style="color:#a0aec0; margin:4px 0 10px 0;">{model.get('description', '')}</p>
        <div>
            {_tool_badge(model.get('tool_support', 'unknown'))}
            {_score_badge(score)}
            <span class="badge badge-blue">📐 {model.get('parameters', '?')}</span>
            <span class="badge badge-blue">🏢 {model.get('provider', '?')}</span>
            <span class="badge badge-green">💰 {model.get('cost', '?')}</span>
        </div>
        <div style="margin-top:10px;">{features_html}</div>
        <div class="score-bar" style="margin-top:12px;">
            <div class="score-fill" style="width:{fill_pct}%;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def _build_comparison_df(cloud: list[dict], local: list[dict]) -> pd.DataFrame:
    rows = []
    for m in cloud:
        rows.append({
            "Name": m.get("name", ""),
            "Provider": m.get("provider", ""),
            "Parameters": m.get("parameters", ""),
            "Tool Support": m.get("tool_support", ""),
            "Cost": m.get("cost", ""),
            "Suitability": m.get("suitability_score", 0),
            "Source": "☁️ Cloud",
        })
    for m in local:
        rows.append({
            "Name": m.get("name", ""),
            "Provider": "local (Ollama)",
            "Parameters": m.get("parameters", ""),
            "Tool Support": "partial",
            "Cost": "free",
            "Suitability": m.get("suitability_score", 0),
            "Source": "💻 Local",
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Suitability", ascending=False).reset_index(drop=True)
    return df


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🔭 AgentLens")
    st.markdown("---")

    # Status checks
    st.subheader("System Status")
    openai_ok = check_openai_connection()
    ollama_ok = is_ollama_running()

    if openai_ok:
        st.markdown('<p class="status-ok">✅ OpenAI Connected</p>', unsafe_allow_html=True)
    else:
        st.markdown('<p class="status-err">❌ OpenAI Disconnected</p>', unsafe_allow_html=True)
        st.caption("Check OPENAI_API_KEY in .env")

    if ollama_ok:
        local_count = len(list_local_models())
        st.markdown(f'<p class="status-ok">✅ Ollama Running ({local_count} models)</p>', unsafe_allow_html=True)
    else:
        st.markdown('<p class="status-err">⚠️ Ollama Not Running</p>', unsafe_allow_html=True)
        st.caption("Run: `ollama serve`")

    st.markdown("---")

    # Search history
    st.subheader("Search History")
    if st.session_state.history:
        for i, h in enumerate(reversed(st.session_state.history[-MAX_HISTORY:])):
            if st.button(f"↩ {h[:40]}...", key=f"hist_{i}", use_container_width=True):
                st.session_state.last_query = h
    else:
        st.caption("No searches yet.")

    st.markdown("---")
    st.markdown("""
    **How it works**
    1. Describe your agentic workflow
    2. OpenAI Responses API searches the web
    3. Get structured LLM recommendations
    4. Compare with local Ollama models
    """)


# ── Main UI ───────────────────────────────────────────────────────────────────

st.title("🔭 AgentLens")
st.markdown("*AI-powered LLM discovery for agentic workflows*")
st.markdown("---")

# Input area
query = st.text_area(
    "Describe your agentic workflow:",
    value=st.session_state.last_query,
    height=100,
    placeholder=(
        "e.g. I'm building a marketing automation agent that handles "
        "campaign creation, A/B testing and report generation. Recommend the best LLMs."
    ),
)

col1, col2, col3 = st.columns([1, 1, 4])
with col1:
    search_btn = st.button("🔍 Search LLMs", type="primary", use_container_width=True)
with col2:
    clear_btn = st.button("🗑 Clear", use_container_width=True)

if clear_btn:
    st.session_state.last_results = []
    st.session_state.last_query = ""
    st.rerun()

# ── Search execution ──────────────────────────────────────────────────────────

if search_btn and query.strip():
    if not openai_ok:
        st.error("❌ OpenAI API not connected. Check your .env file.")
    else:
        with st.spinner("🌐 Searching web for best LLMs..."):
            try:
                results = get_llm_recommendations(query)
                st.session_state.last_results = results
                st.session_state.last_query = query
                if query not in st.session_state.history:
                    st.session_state.history.append(query)
            except ValueError as e:
                st.error(f"Configuration error: {e}")
            except ConnectionError as e:
                st.error(f"Connection error: {e}")
            except RuntimeError as e:
                st.error(f"API error: {e}")

elif search_btn:
    st.warning("Please enter a query first.")

# ── Results display ───────────────────────────────────────────────────────────

if st.session_state.last_results:
    cloud_results = st.session_state.last_results
    local_models = enrich_local_models(list_local_models(), st.session_state.last_query)

    # ── Cloud LLM cards
    st.markdown("## ☁️ Cloud LLM Recommendations")
    st.markdown(f"*Found **{len(cloud_results)}** models for your workflow*")

    cols = st.columns(2)
    for i, model in enumerate(cloud_results):
        with cols[i % 2]:
            _render_llm_card(model)

    # ── Local models section
    st.markdown("---")
    st.markdown("## 💻 Local Models (Ollama)")

    if not ollama_ok:
        st.warning("⚠️ Ollama is not running. Start it with `ollama serve`")
    elif not local_models:
        st.info("No local models found. Pull some with `ollama pull llama3.2`")
    else:
        st.markdown(f"*{len(local_models)} local models available*")
        loc_cols = st.columns(3)
        for i, m in enumerate(local_models):
            with loc_cols[i % 3]:
                score = m.get("suitability_score", 5)
                color = "#4ade80" if score >= 7 else "#facc15" if score >= 5 else "#f87171"
                st.markdown(f"""
                <div class="llm-card" style="border-color:{color}33;">
                    <h3 style="color:{color}; font-size:15px;">💻 {m['name']}</h3>
                    <div>
                        <span class="badge badge-blue">{m['family']}</span>
                        <span class="badge badge-blue">{m['parameters']}</span>
                        <span class="badge badge-green">free</span>
                    </div>
                    <p style="color:#a0aec0; font-size:13px; margin-top:8px;">
                        Size: {m['size']} | Privacy: {m['privacy']} | Latency: {m['latency']}
                    </p>
                    {_score_badge(score)}
                </div>
                """, unsafe_allow_html=True)

        # Bonus: test prompt
        with st.expander("🧪 Test a local model"):
            model_names = [m["name"] for m in local_models]
            selected_model = st.selectbox("Select model", model_names)
            test_prompt = st.text_input("Test prompt", value="What are your key strengths for agentic tasks?")
            if st.button("Run Test"):
                with st.spinner(f"Running {selected_model}..."):
                    response = test_model_prompt(selected_model, test_prompt)
                st.text_area("Response", value=response, height=150)

    # ── Comparison table
    st.markdown("---")
    st.markdown("## 📊 Full Comparison Table")
    df = _build_comparison_df(cloud_results, local_models)
    if not df.empty:
        st.dataframe(
            df.style.background_gradient(subset=["Suitability"], cmap="Blues"),
            use_container_width=True,
            hide_index=True,
        )
        # Download
        csv = df.to_csv(index=False)
        st.download_button("⬇ Download CSV", csv, "agentlens_results.csv", "text/csv")
    else:
        st.info("No data for comparison table.")
