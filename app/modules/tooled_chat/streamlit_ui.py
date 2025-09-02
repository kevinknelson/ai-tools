from __future__ import annotations
import os
from typing import Any, Dict, List, Optional

import streamlit as st
from dotenv import load_dotenv

load_dotenv(override=True)

from app.modules.tooled_chat import tools as _register_tools  # noqa: F401

# Chat orchestrator that handles: RAG -> (optional) tool call -> narration
from app.modules.tooled_chat.chat_orchestrator import answer_with_tools


class UiBuild:
    """
    Streamlit UI wrapper so your host app can call UiBuild.render()
    just like your other chat UIs.
    """

    @staticmethod
    def render(
        *,
        page_title: str = "InsightForge",
        page_icon: str = "📊",
        default_model: str = "gpt-4o-mini",
        default_k_ctx: int = 4,
        default_csv_path: Optional[str] = None,
    ) -> None:
        """
        Renders the Streamlit UI. Call this from your host app:
            from app.modules.tooled_chat.streamlit_ui import UiBuild
            UiBuild.render()

        Args:
            page_title: Page title for Streamlit.
            page_icon:  Emoji/icon for the page.
            default_model: Default OpenAI model for tool-calling + narration.
            default_k_ctx: Default top-k retrieval for RAG context.
            default_csv_path: Optional default CSV override (falls back to orchestrator default).
        """
        st.set_page_config(page_title=page_title, page_icon=page_icon, layout="wide")
        st.title(f"{page_title} {page_icon}")

        # --- Sidebar controls ---
        with st.sidebar:
            st.header("Settings")
            model = st.selectbox(
                "Model",
                ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
                index=max(0, ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"].index(default_model) if default_model in ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"] else 0),
            )
            csv_env_default = os.getenv("SALES_CSV_PATH", "") or (default_csv_path or "")
            csv_path = st.text_input("CSV path (optional)", value=csv_env_default)
            k_ctx = st.slider("RAG context (k)", 0, 12, value=default_k_ctx)
            st.markdown("---")
            st.caption("Tip: set OPENAI_API_KEY in your .env or environment.")

        # --- Session state for chat history ---
        if "history" not in st.session_state:
            st.session_state.history: List[Dict[str, Any]] = []

        # --- Chat input ---
        query = st.text_input(
            "Ask a question (e.g., 'Show yearly sales', 'Top 5 products', 'Tell me about Widget B')",
            "",
        )
        col_run, col_clear = st.columns([1, 1])
        with col_run:
            run_clicked = st.button("Run", use_container_width=True)
        with col_clear:
            clear_clicked = st.button("Clear", use_container_width=True)

        if clear_clicked:
            st.session_state.history = []
            st.experimental_rerun()

        if run_clicked and query.strip():
            try:
                out = answer_with_tools(
                    query.strip(),
                    csv_path=csv_path.strip() or None,
                    model=model,
                    k_ctx=k_ctx,
                )
            except Exception as e:
                st.error(f"Error while answering: {e}")
                out = {
                    "answer": f"An error occurred: {e}",
                    "chart_path": None,
                    "tool_used": None,
                    "data": None,
                    "context_used": [],
                }

            st.session_state.history.append(
                {
                    "q": query,
                    "a": out.get("answer", ""),
                    "chart": out.get("chart_path"),
                    "tool": out.get("tool_used"),
                    "ctx": out.get("context_used", []),
                    "data": out.get("data"),
                }
            )

        # --- Render history newest-first ---
        for i, turn in enumerate(reversed(st.session_state.history), 1):
            st.markdown(f"### Q{i}: {turn['q']}")
            if turn.get("tool"):
                st.markdown(f"**Tool used:** `{turn['tool']}`")
            st.write(turn["a"] or "")

            if turn.get("chart"):
                st.image(turn["chart"], caption=str(turn["chart"]), use_column_width=True)

            # Optional raw data payload (useful for debugging)
            if turn.get("data"):
                with st.expander("Show tool data JSON"):
                    st.json(turn["data"])

            with st.expander("Show retrieved context"):
                for j, c in enumerate(turn.get("ctx", []), 1):
                    st.markdown(f"**Context {j}**")
                    st.write(c.get("text", ""))
                    st.caption(c.get("metadata", {}))

            st.markdown("---")