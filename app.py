"""
BridgeIQ — Streamlit Web Interface
Run with: streamlit run app.py
"""

import os
import base64
from pathlib import Path

# Load .env file if present — populates os.environ for the session.
# Other users without a .env file are unaffected; they enter their key in the UI.
try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=Path(__file__).parent / ".env", override=False)
except ImportError:
    pass  # python-dotenv not installed; env vars from shell still work

import streamlit as st

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="BridgeIQ — Bridge Infrastructure Assistant",
    page_icon="🌉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Sidebar — configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🌉 BridgeIQ")
    st.caption("U.S. National Bridge Inventory Analytics")
    st.divider()

    provider = st.selectbox(
        "LLM Provider",
        ["Anthropic", "OpenAI"],
        help="Anthropic (Claude) or OpenAI (GPT-4o)",
    )

    # Pre-fill from .env / environment; other users see an empty field
    if provider == "Anthropic":
        default_key = os.environ.get("ANTHROPIC_API_KEY", "")
        key_label = "Anthropic API Key"
        key_help = "Your Anthropic key (sk-ant-...)"
    else:
        default_key = os.environ.get("OPENAI_API_KEY", "")
        key_label = "OpenAI API Key"
        key_help = "Your OpenAI key (sk-proj-...)"

    api_key = st.text_input(
        key_label,
        type="password",
        value=default_key,
        help=key_help,
    )

    # Data file
    data_path = st.text_input(
        "NBI Dataset Path",
        value="data/nbi_2022.csv",
        help="Path to your NBI CSV file",
    )
    show_reasoning = st.toggle("Show agent reasoning", value=True)

    st.divider()

    # Load data button
    if st.button("🔄 Load / Reload Dataset", use_container_width=True):
        st.session_state.pop("agent", None)
        st.session_state.pop("dataset_loaded", None)
        st.session_state.pop("dataset_info", None)
        st.rerun()

    # Dataset info panel
    if st.session_state.get("dataset_info"):
        info = st.session_state["dataset_info"]
        st.divider()
        st.markdown("**Dataset loaded ✅**")
        st.metric("Bridges", f"{info['rows']:,}")
        st.metric("Structurally Deficient", f"{info.get('sd', 'N/A')}")
        st.metric("Columns", info["columns"])

    st.divider()
    st.markdown(
        "**Example queries:**\n"
        "- Which is the riskiest bridge in Georgia?\n"
        "- Top 10 highest-risk bridges on a map\n"
        "- Top 10 safest bridges\n"
        "- Structurally deficient bridges with highest traffic\n"
        "- Chart of condition by material type\n"
        "- How does bridge age affect condition?\n"
        "- Plot a risk map of Georgia bridges\n"
        "- Plan a route from Atlanta to Savannah\n"
        "- Compare 2022 and 2023 bridge conditions\n"
        "- Do some exploratory analysis"
    )

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state["messages"] = []
        if "agent" in st.session_state:
            st.session_state["agent"].clear_memory()
        st.rerun()


# ---------------------------------------------------------------------------
# Initialise session state
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state["messages"] = []

if "agent" not in st.session_state:
    st.session_state["agent"] = None

if "dataset_loaded" not in st.session_state:
    st.session_state["dataset_loaded"] = False


# ---------------------------------------------------------------------------
# Helper: create / reuse agent
# ---------------------------------------------------------------------------
def get_agent():
    if st.session_state.get("agent") is not None:
        return st.session_state["agent"]

    if not api_key:
        return None

    if provider == "OpenAI":
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
    else:
        from anthropic import Anthropic
        client = Anthropic(api_key=api_key)

    from bridge_assistant import BridgeInfrastructureAgent
    agent = BridgeInfrastructureAgent(llm_client=client, max_iterations=20, verbose=False)
    st.session_state["agent"] = agent
    return agent


def auto_load_dataset(agent):
    """Load the NBI dataset on first run."""
    if st.session_state.get("dataset_loaded"):
        return
    if not Path(data_path).exists():
        return

    with st.spinner(f"Loading NBI dataset from `{data_path}`…"):
        result = agent.run(f"Load the NBI dataset from {data_path}")

    if result["status"] == "success":
        st.session_state["dataset_loaded"] = True
        # Parse dataset info from load result
        from bridge_assistant.tools.dataset import _DATASET_STORE
        if "bridges" in _DATASET_STORE:
            df = _DATASET_STORE["bridges"]
            sd = int(df["is_structurally_deficient"].sum()) if "is_structurally_deficient" in df.columns else "N/A"
            st.session_state["dataset_info"] = {
                "rows": len(df),
                "columns": len(df.columns),
                "sd": sd,
            }
        st.session_state["messages"].append({
            "role": "assistant",
            "content": result["answer"],
            "visualizations": [],
            "reasoning": [],
        })
    else:
        st.error(f"Failed to load dataset: {result.get('error_message')}")


# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------
st.title("🌉 BridgeIQ — Bridge Infrastructure Analytics Assistant")
st.caption("Powered by the 2022 National Bridge Inventory (NBI) Dataset · Georgia")

# Show existing messages
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Show reasoning steps
        if show_reasoning and msg.get("reasoning"):
            with st.expander(f"🧠 Agent reasoning ({len(msg['reasoning'])} steps)", expanded=False):
                for step in msg["reasoning"]:
                    st.markdown(f"**Iteration {step['iteration']}**")
                    st.info(f"💭 **Thought:** {step['thought']}")
                    st.code(f"Action: {step['action']}\nParams: {step['parameters']}", language="json")
                    if step.get("result_preview"):
                        st.success(f"📊 Result: {step['result_preview']}")
                    st.divider()

        # Show charts
        for viz in msg.get("visualizations", []):
            fp = viz.get("filepath")
            if fp and Path(fp).exists():
                st.image(fp, caption=viz.get("query", "Chart"), use_container_width=True)


# ---------------------------------------------------------------------------
# Handle new user input
# ---------------------------------------------------------------------------
if prompt := st.chat_input("Ask anything about Georgia bridges…"):

    # Validate setup
    if not api_key:
        st.error(f"Please enter your {provider} API key in the sidebar.")
        st.stop()

    if not Path(data_path).exists():
        st.error(f"Dataset not found at `{data_path}`. Check the path in the sidebar.")
        st.stop()

    # Get agent and auto-load data
    agent = get_agent()
    auto_load_dataset(agent)

    # Add user message to history
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Run agent
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            result = agent.run(prompt)

        is_clarification = result.get("status") == "clarification_needed"
        answer = result.get("answer", result.get("error_message", "Something went wrong."))

        if is_clarification:
            st.info(f"**Clarification needed:** {answer}")
        else:
            st.markdown(answer)

        # Build reasoning trace
        reasoning = []
        for turn in result.get("conversation_history", []):
            result_data = turn.get("result", {})
            result_preview = ""
            if isinstance(result_data, dict):
                r = result_data.get("result", "")
                result_preview = str(r)[:300] + ("…" if len(str(r)) > 300 else "")
            reasoning.append({
                "iteration": turn["iteration"],
                "thought": turn["thought"],
                "action": turn["action"],
                "parameters": turn["parameters"],
                "result_preview": result_preview,
            })

        # Show reasoning expander
        if show_reasoning and reasoning:
            with st.expander(f"🧠 Agent reasoning ({len(reasoning)} steps)", expanded=False):
                for step in reasoning:
                    st.markdown(f"**Iteration {step['iteration']}**")
                    st.info(f"💭 **Thought:** {step['thought']}")
                    st.code(f"Action: {step['action']}\nParams: {step['parameters']}", language="json")
                    if step.get("result_preview"):
                        st.success(f"📊 Result: {step['result_preview']}")
                    st.divider()

        # Show any charts
        visualizations = result.get("visualizations", [])
        for viz in visualizations:
            fp = viz.get("filepath")
            if fp and Path(fp).exists():
                st.image(fp, caption=viz.get("query", "Chart"), use_container_width=True)

    # Save to history
    st.session_state["messages"].append({
        "role": "assistant",
        "content": answer,
        "visualizations": visualizations,
        "reasoning": reasoning,
    })
