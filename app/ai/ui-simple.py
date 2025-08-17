import os, gradio as gr, platform, socket, sys
from dataclasses                                import dataclass
from typing                                     import List, Optional
from importlib                                  import metadata as importlib_metadata

from app.ai.services.embedding_service          import EmbeddingService
from app.ai.services.chat_service               import ChatService
from app.ai.chat_response                       import ChatResponse


@dataclass
class UiState:
    emb_service     : EmbeddingService
    temperature     : float            = 0.2
    top_p           : float            = 0.9
    max_tokens      : int              = 256
    system_prompt   : str              = "You are a concise, helpful assistant."
    k               : int              = 2
    score_threshold : Optional[float]  = None
    prompt_template : str              = (
        "You are an HR assistant helping new employees understand the company.\n"
        "Answer the question **only** using the provided context. "
        "If the answer is not in the context, say you don't know.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )


class UiSimple:
    def __init__(self, emb_service: EmbeddingService, chat_service: ChatService):
        self._emb          : EmbeddingService  = emb_service
        self._chat_service : ChatService       = chat_service

    def _ensure_openai_key(self):
        if not (os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_TOKEN")):
            raise RuntimeError("Missing OPENAI_API_KEY (or OPENAI_API_TOKEN). Set it before launching the UI.")

    @staticmethod
    def _sources_markdown(meta: Optional[dict]) -> str:
        if not meta:
            return ""
        docs = meta.get("sources") or meta.get("source_documents")
        if not docs:
            return ""
        lines = ["### Sources"]
        for d in docs:
            if hasattr(d, "metadata"):
                meta_d   = d.metadata or {}
                src      = meta_d.get("source", "")
                page     = meta_d.get("page")
                snippet  = (getattr(d, "page_content", "") or "").strip().replace("\n", " ")
            else:
                src      = d.get("source", "")
                page     = d.get("page")
                snippet  = (d.get("snippet", "") or "").strip().replace("\n", " ")
            page_txt = f"(page {page})" if page is not None else ""
            lines.append(f"- **{src}** {page_txt} — {snippet[:300]}")
        return "\n".join(lines)

    @staticmethod
    def _mask_key(val: Optional[str]) -> str:
        if not val: return "None"
        if len(val) <= 8: return "***"
        return val[:4] + "…" + val[-2:]

    @staticmethod
    def _version(pkg: str) -> str:
        try:
            return importlib_metadata.version(pkg)
        except Exception:
            return "N/A"

    def render(self) -> gr.Blocks:
        self._ensure_openai_key()

        UI_STATE                 = UiState(emb_service=self._emb)

        if hasattr(self._chat_service, "set_temperature"):
            self._chat_service.set_temperature(UI_STATE.temperature)
        if hasattr(self._chat_service, "set_top_p"):
            self._chat_service.set_top_p(UI_STATE.top_p)
        if hasattr(self._chat_service, "set_max_tokens"):
            self._chat_service.set_max_tokens(UI_STATE.max_tokens)
        if hasattr(self._chat_service, "set_system_prompt"):
            self._chat_service.set_system_prompt(UI_STATE.system_prompt)
        if hasattr(self._chat_service, "setResultCount"):
            self._chat_service.setResultCount(UI_STATE.k)
        if hasattr(self._chat_service, "setScoreThreshold") and UI_STATE.score_threshold:
            self._chat_service.setScoreThreshold(UI_STATE.score_threshold)

            
        def on_apply_settings(temp: float, top_p: float, max_tok: int, sys_prompt: str,
                              k: int, score: float | None, tmpl: str):
            UI_STATE.temperature     = temp
            UI_STATE.top_p           = top_p
            UI_STATE.max_tokens      = max_tok
            UI_STATE.system_prompt   = sys_prompt
            UI_STATE.k               = k
            UI_STATE.score_threshold = score if (score and score > 0) else None
            UI_STATE.prompt_template = (tmpl or "").strip() or UI_STATE.prompt_template

            if hasattr(self._chat_service, "set_temperature"):
                self._chat_service.set_temperature(UI_STATE.temperature)
            if hasattr(self._chat_service, "set_top_p"):
                self._chat_service.set_top_p(UI_STATE.top_p)
            if hasattr(self._chat_service, "set_max_tokens"):
                self._chat_service.set_max_tokens(UI_STATE.max_tokens)
            if hasattr(self._chat_service, "set_system_prompt"):
                self._chat_service.set_system_prompt(UI_STATE.system_prompt)
            if hasattr(self._chat_service, "setResultCount"):
                self._chat_service.setResultCount(UI_STATE.k)
            if hasattr(self._chat_service, "setScoreThreshold"):
                self._chat_service.setScoreThreshold(UI_STATE.score_threshold or 0.0)

            if hasattr(self._chat_service, "set_prompt_template"):
                try:
                    self._chat_service.set_prompt_template(UI_STATE.prompt_template)
                except Exception:
                    # Silently ignore if not supported internally
                    pass

            return gr.update(value="✅ Settings applied.")

        def on_rebuild_index(files: List[str] | None):
            paths = [f for f in (files or []) if f]
            if not paths:
                return gr.update(value="⚠️ Please select at least one file (PDF/TXT/MD).")
            try:
                self._emb.load_from_paths(*paths).embed()
                return gr.update(value=f"✅ Index rebuilt from {len(paths)} file(s).")
            except Exception as e:
                return gr.update(value=f"⚠️ Failed to build index: {e}")

        def on_user_message(history, message: str):
            if not isinstance(history, list):
                history = []

            resp : ChatResponse = self._chat_service.ask_with_sources(message)
            answer             = resp.answer or "(no answer)"
            sources_md         = self._sources_markdown(resp.meta)

            history = history + [{"role": "user",      "content": message}]
            history = history + [{"role": "assistant", "content": answer}]

            debug_md = (
                f"*provider:* **OpenAI** · "
                f"*k:* **{UI_STATE.k}**"
                + (f" · *score≥* **{UI_STATE.score_threshold:.2f}**" if UI_STATE.score_threshold else "")
            )
            return history, gr.update(value=sources_md), gr.update(value=debug_md)

        def on_clear_chat():
            return [], gr.update(value=""), gr.update(value="")

        def run_self_test():
            try:
                vs    = self._emb.get_vectorstore()
                vs_ok = f"✅ Vector store loaded: `{type(vs).__name__}`"
                ping  = "Return the single word: PONG"
                if hasattr(self._chat_service, "set_max_tokens"):
                    self._chat_service.set_max_tokens(8)
                r: ChatResponse = self._chat_service.ask(ping)
                llm_ok = "✅ LLM responded"
                if "PONG" not in (r.answer or "").upper():
                    llm_ok += " (did not echo 'PONG', but call succeeded)"

                return "\n".join([vs_ok, llm_ok])
            except Exception as e:
                return f"❌ Self-test failed: `{e}`"

        def show_env_snapshot():
            openai_key  = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_TOKEN")
            host        = socket.gethostname()
            try:
                ip      = socket.gethostbyname(host)
            except Exception:
                ip      = "N/A"

            lines = [
                "### Environment Snapshot",
                f"- Python: `{sys.version.split()[0]}` on `{platform.system()} {platform.release()}`",
                f"- gradio: `{self._version('gradio')}`",
                f"- langchain: `{self._version('langchain')}`",
                f"- langchain-core: `{self._version('langchain-core')}`",
                f"- langchain-openai: `{self._version('langchain-openai')}`",
                f"- transformers: `{self._version('transformers')}`",
                f"- sentence-transformers: `{self._version('sentence-transformers')}`",
                f"- cwd: `{os.getcwd()}`",
                f"- hostname/IP: `{host}` / `{ip}`",
                f"- OPENAI key present: `{bool(openai_key)}` (masked: `{self._mask_key(openai_key)}`)",
            ]
            return "\n".join(lines)

        with gr.Blocks(title="RAG Chat (OpenAI-only)", theme=gr.themes.Soft()) as demo:
            gr.Markdown("# 💬 RAG Chat — OpenAI-only")

            with gr.Row():
                with gr.Column(scale=3):
                    temp        = gr.Slider(0.0, 1.0, value=UI_STATE.temperature,  step=0.05, label="Temperature")
                    top_p       = gr.Slider(0.0, 1.0, value=UI_STATE.top_p,        step=0.05, label="Top-p")
                    max_tok     = gr.Slider(16, 4096, value=UI_STATE.max_tokens,   step=16,   label="Max tokens")
                    sys_prompt  = gr.Textbox(value=UI_STATE.system_prompt, lines=3, label="System prompt")

                    k_slider    = gr.Slider(1, 10,   value=UI_STATE.k,             step=1,    label="Retriever k")
                    score       = gr.Slider(0.0, 1.0, value=UI_STATE.score_threshold or 0.0, step=0.05,
                                            label="Score threshold (0=off)")

                    gr.Markdown("**Prompt template** — your ChatService may or may not use this; "
                                "it should include `{context}` and `{question}` if supported.")
                    prompt_tb   = gr.Textbox(value=UI_STATE.prompt_template, lines=10, label="Prompt template")

                    apply_btn   = gr.Button("Apply settings", variant="primary")
                    apply_out   = gr.Markdown()

                    with gr.Accordion("Diagnostics", open=False):
                        diag_row = gr.Row()
                        with diag_row:
                            selftest_btn = gr.Button("Run Self-Test")
                            env_btn      = gr.Button("Show Env Snapshot")
                        diag_out = gr.Markdown()

                with gr.Column(scale=4):
                    files       = gr.File(file_count="multiple", file_types=[".pdf", ".txt", ".md"],
                                          label="Upload files to index")
                    build_btn   = gr.Button("Rebuild index from uploaded files")
                    build_out   = gr.Markdown()

                    chat        = gr.Chatbot(value=[], height=420, type="messages")
                    msg         = gr.Textbox(placeholder="Ask a question about your documents…", label="Your message")
                    with gr.Row():
                        send    = gr.Button("Send", variant="primary")
                        clear   = gr.Button("Clear")

                    sources_md  = gr.Markdown()
                    debug_md    = gr.Markdown()

            apply_btn.click(
                on_apply_settings,
                inputs=[temp, top_p, max_tok, sys_prompt, k_slider, score, prompt_tb],
                outputs=[apply_out],
            )
            build_btn.click(on_rebuild_index, inputs=[files], outputs=[build_out])

            send.click(on_user_message, inputs=[chat, msg], outputs=[chat, sources_md, debug_md])
            msg.submit(on_user_message, inputs=[chat, msg], outputs=[chat, sources_md, debug_md])

            clear.click(on_clear_chat, outputs=[chat, sources_md, debug_md])

            selftest_btn.click(run_self_test, outputs=[diag_out])
            env_btn.click(show_env_snapshot, outputs=[diag_out])

            def _init():
                try:
                    _ = self._emb.get_vectorstore()
                    return "✅ Ready."
                except Exception as e:
                    return f"⚠️ Startup warning: {e}"

            demo.load(_init, outputs=[apply_out])

        return demo
