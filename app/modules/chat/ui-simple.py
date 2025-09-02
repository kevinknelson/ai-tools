import os, gradio as gr, platform, socket, sys
from dataclasses                                import dataclass
from typing                                     import List, Optional
from importlib                                  import metadata as importlib_metadata

from app.ai.services.embedding_service          import EmbeddingService
from app.ai.services.chat_service               import ChatService
from app.ai.chat_adapters.openai_chat_adapter   import OpenAIChatAdapter, OpenAIChatModels
from app.ai.chat_response                       import ChatResponse


OPENAI_CHAT_MODEL = OpenAIChatModels.GPT35Turbo


@dataclass
class UiState:
    emb_service     : EmbeddingService
    chat_service    : Optional[ChatService] = None
    temperature     : float                 = 0.2
    top_p           : float                 = 0.9
    max_tokens      : int                   = 256
    system_prompt   : str                   = "You are a concise, helpful assistant."
    k               : int                   = 2
    score_threshold : Optional[float]       = None
    prompt_template : str                   = (
        "You are an HR assistant helping new employees understand the company.\n"
        "Answer the question **only** using the provided context and keep your answers short and concise. "
        "If the answer is not in the context, say you don't know.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )


class UiSimple:
    def __init__(self, emb_service: EmbeddingService, chat_service: ChatService):
        self._emb   : EmbeddingService  = emb_service
        self._chat  : ChatService       = chat_service

    def _ensure_openai_key(self):
        if not (os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_TOKEN")):
            raise RuntimeError("Missing OPENAI_API_KEY (or OPENAI_API_TOKEN). Set it before launching the UI.")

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

        UI_STATE = UiState(self._emb)

        self._chat.setTemperature(UI_STATE.temperature) \
                  .setTopP(UI_STATE.top_p) \
                  .setMaxTokens(UI_STATE.max_tokens) \
                  .setSystemPrompt(UI_STATE.system_prompt)

        def on_apply_settings(temp: float, top_p: float, max_tok: int, sys_prompt: str,
                              k: int, score: float | None, tmpl: str):
            UI_STATE.temperature     = temp
            UI_STATE.top_p           = top_p
            UI_STATE.max_tokens      = max_tok
            UI_STATE.system_prompt   = sys_prompt
            UI_STATE.k               = k
            UI_STATE.score_threshold = score if (score and score > 0) else None
            UI_STATE.prompt_template = (tmpl or "").strip() or UI_STATE.prompt_template

            self._chat.setTemperature(UI_STATE.temperature) \
                      .setTopP(UI_STATE.top_p) \
                      .setMaxTokens(UI_STATE.max_tokens) \
                      .setSystemPrompt(UI_STATE.system_prompt)

            return f"✅ Settings applied — OpenAI / {OPENAI_CHAT_MODEL.value}"

        def on_rebuild_index(files: List[str] | None):
            if not files:
                return "⚠️ Please select at least one file (PDF/TXT/MD)."
            try:
                for f in files:
                    self._emb.add_asset(f)        # copy into assets_dir
                self._emb.load_assets()           # rebuild index
                return f"✅ Index rebuilt from {len(files)} file(s)."
            except Exception as e:
                return f"⚠️ Failed to build index: {e}"

        def on_user_message(message: str, history):
            if not isinstance(history, list):
                history = []

            if UI_STATE.chat_service is None:
                UI_STATE.chat_service = self._chat

            history             = history + [{"role": "user", "content": message}]
            resp: ChatResponse  = UI_STATE.chat_service.ask_with_sources(message, UI_STATE.prompt_template)
            answer              = resp.answer or "(no answer)"
            history             = history + [{"role": "assistant", "content": answer}]

            return history, resp.format_sources_md(), resp.format_debug_md()

        def on_clear_chat():
            return [], gr.Markdown.update(value=""), gr.Markdown.update(value="")

        with gr.Blocks(title="RAG Chat (OpenAI-only)", theme=gr.themes.Soft()) as demo:
            gr.Markdown("# 💬 RAG Chat — OpenAI-only (GPT-3.5-turbo)")

            with gr.Row():
                with gr.Column(scale=3):
                    temp        = gr.Slider(0.0, 1.0, value=UI_STATE.temperature,  step=0.05, label="Temperature")
                    top_p       = gr.Slider(0.0, 1.0, value=UI_STATE.top_p,        step=0.05, label="Top-p")
                    max_tok     = gr.Slider(16, 4096, value=UI_STATE.max_tokens,   step=16,   label="Max tokens")
                    sys_prompt  = gr.Textbox(value=UI_STATE.system_prompt, lines=3, label="System prompt")

                    k_slider    = gr.Slider(1, 10, value=UI_STATE.k, step=1, label="Retriever k")
                    score       = gr.Slider(0.0, 1.0, value=UI_STATE.score_threshold or 0.0, step=0.05,
                                            label="Score threshold (0=off)")

                    gr.Markdown("**Prompt template** — must include `{context}` and `{question}`:")
                    prompt_tb   = gr.Textbox(value=UI_STATE.prompt_template, lines=10, label="Prompt template")

                    apply_btn   = gr.Button("Apply settings", variant="primary")
                    apply_out   = gr.Markdown()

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

            apply_btn.click(on_apply_settings, inputs=[temp, top_p, max_tok, sys_prompt, k_slider, score, prompt_tb], outputs=[apply_out])
            build_btn.click(on_rebuild_index, inputs=[files], outputs=[build_out])
            send.click(on_user_message, inputs=[msg, chat], outputs=[chat, sources_md, debug_md])
            msg.submit(on_user_message, inputs=[msg, chat], outputs=[chat, sources_md, debug_md])
            clear.click(on_clear_chat, outputs=[chat, sources_md, debug_md])

        return demo
