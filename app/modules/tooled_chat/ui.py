import os, gradio as gr
from dataclasses                                        import dataclass, replace
from typing                                             import List, Dict, Any, Optional, Union, Tuple

from app.modules.tooled_chat.services                   import get_embedding_service

from app.ai.services.chat_service                       import ChatService
from app.ai.chain_types                                 import ChainType
from app.ai.chat_protocol                               import ChatProtocol
from app.ai.chat_response                               import ChatResponse

from app.ai.chat_adapters.openai_chat_adapter           import OpenAIChatAdapter, OpenAIChatModels
from app.ai.chat_adapters.ollama_chat_adapter           import OllamaChatAdapter, OllamaChatModels
from app.ai.chat_adapters.transformers_chat_adapter     import TransformersChatAdapter, TransformersChatModels

from langchain_core.prompts                             import ChatPromptTemplate
from langchain_core.output_parsers                      import StrOutputParser


# -------------------------
# Defaults / Constants
# -------------------------
PROVIDERS              = ["OpenAI", "Ollama", "Transformers"]
DEFAULT_PROVIDER       = "OpenAI" if (os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_TOKEN")) else "Ollama"
DEFAULT_MODEL          = (
    OpenAIChatModels.GPT35Turbo.value
    if DEFAULT_PROVIDER == "OpenAI" else
    OllamaChatModels.Mistral_7B_Instruct.value
    if DEFAULT_PROVIDER == "Ollama" else
    TransformersChatModels.Mistral_7B_Instruct.value
)

DEFAULT_SYSTEM_PROMPT   = "You are a concise, helpful assistant."
DEFAULT_PROMPT_TEMPLATE = (
    "You are an assistant that answers questions using the provided context. "
    "Follow the rules strictly:\n"
    "1) Use ONLY the context to answer.\n"
    "2) If the answer is not in the context, say: \"I don't know based on the provided documents.\" \n"
    "3) Keep the answer concise and clear.\n\n"
    "Context:\n{context}\n\n"
    "Question:\n{question}\n\n"
    "Answer:"
)


@dataclass(frozen=True)
class UiState:
    provider        : str               = DEFAULT_PROVIDER
    model_id        : str               = DEFAULT_MODEL
    temperature     : float             = 0.2
    top_p           : float             = 0.9
    max_tokens      : int               = 256
    system_prompt   : str               = DEFAULT_SYSTEM_PROMPT
    chain_type      : str               = ChainType.Stuff
    k               : int               = 2
    score_threshold : Optional[float]   = None


class UiBuild:
    def __init__(self):
        self.ui_state     : UiState               = UiState()
        self.chat_service : Optional[ChatService] = None

    # -------------------------
    # Internal helpers
    # -------------------------
    def _ensure_index_built(self, paths: List[str]) -> None:
        if not paths:
            return
        emb = get_embedding_service()
        emb.load_from_paths(*paths).embed()

    def _coerce_chain(self, c: Union[str, ChainType]) -> str:
        try:
            return ChainType(c)
        except Exception:
            return str(c)

    def _build_chat_adapter(self, s: UiState) -> ChatProtocol:
        if s.provider == "OpenAI":
            model   = OpenAIChatAdapter.Model(s.model_id) if s.model_id in OpenAIChatModels._value2member_map_ else OpenAIChatAdapter.Model.GPT35Turbo
            adapter = OpenAIChatAdapter(model) \
                .set_temperature(s.temperature) \
                .set_top_p(s.top_p) \
                .set_max_tokens(s.max_tokens) \
                .set_system_prompt(s.system_prompt)
            return adapter

        if s.provider == "Ollama":
            adapter = OllamaChatAdapter(model_id=s.model_id, temperature=s.temperature) \
                .set_top_p(s.top_p) \
                .set_max_tokens(s.max_tokens) \
                .set_system_prompt(s.system_prompt)
            return adapter

        adapter = TransformersChatAdapter(
            pipeline=None,
            model_id=s.model_id,
            provider="hf-local",
            system=s.system_prompt,
            auto_download=True,
            pipeline_kwargs={},
        ).set_temperature(s.temperature).set_top_p(s.top_p).set_max_tokens(s.max_tokens)
        return adapter

    def _rebuild_chat_service_if_needed(self, new_state: UiState) -> None:
        if self.chat_service is None or new_state != self.ui_state:
            self.ui_state    = new_state
            emb_svc          = get_embedding_service()
            vs               = emb_svc.get_vectorstore()
            chat             = self._build_chat_adapter(self.ui_state)
            cs               = ChatService.with_config(vs, chat) \
                                          .setChainType(self._coerce_chain(self.ui_state.chain_type)) \
                                          .setResultCount(self.ui_state.k)
            if self.ui_state.score_threshold and self.ui_state.score_threshold > 0:
                cs.setScoreThreshold(self.ui_state.score_threshold)
            self.chat_service = cs

    def _sources_markdown(self, meta: Dict[str, Any] | None) -> str:
        if not meta:
            return ""
        sources = meta.get("sources") or []
        if not sources:
            return ""
        lines : List[str] = ["### Sources"]
        for s in sources:
            src     = s.get("source") or ""
            page    = s.get("page")
            snippet = (s.get("snippet") or "").replace("\n", " ")
            page_s  = f"(page {page})" if page is not None else ""
            lines.append(f"- **{src}** {page_s} — {snippet}")
        return "\n".join(lines)

    def _normalize_uploaded_paths(self, files: Optional[List[Any]]) -> List[str]:
        paths : List[str] = []
        for f in (files or []):
            if isinstance(f, str):
                paths.append(f)
            else:
                name = getattr(f, "name", None)
                if name:
                    paths.append(name)
        return paths

    # ---------- threshold-safe retrieval ----------
    def _supports_relevance_api(self, vs) -> bool:
        return hasattr(vs, "similarity_search_with_relevance_scores")

    def _as_threshold_retriever(self, vs, k: int, threshold: float):
        try:
            return vs.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={"k": k, "score_threshold": threshold},
            )
        except Exception:
            return None

    def _manual_threshold_filter(self, vs, question: str, k: int, threshold: float) -> List[Any]:
        if self._supports_relevance_api(vs):
            pairs : List[Tuple[Any, float]] = vs.similarity_search_with_relevance_scores(question, k=k)  # type: ignore
            docs  : List[Any]               = [d for (d, score) in pairs if (isinstance(score, (int, float)) and score >= threshold)]
            return docs

        if hasattr(vs, "similarity_search_with_score"):
            pairs : List[Tuple[Any, float]] = vs.similarity_search_with_score(question, k=k)  # type: ignore

            def to_relevance(dist: float) -> float:
                try:
                    d = float(dist)
                except Exception:
                    return 0.0
                if d < 0: d = 0.0
                if d > 2: d = 2.0
                return 1.0 - (d / 2.0)

            docs : List[Any] = [d for (d, score) in pairs if to_relevance(score) >= threshold]
            return docs

        return vs.similarity_search(question, k=k)  # type: ignore

    def _retrieve_docs(self, question: str, k: int, score_threshold: Optional[float]) -> List[Any]:
        emb_svc = get_embedding_service()
        vs      = emb_svc.get_vectorstore()

        if score_threshold and score_threshold > 0:
            r = self._as_threshold_retriever(vs, k, score_threshold)
            if r is not None:
                return r.get_relevant_documents(question)
            return self._manual_threshold_filter(vs, question, k, score_threshold)

        retriever = vs.as_retriever(search_kwargs={"k": k})
        return retriever.get_relevant_documents(question)

    def _context_from_docs(self, docs: List[Any], max_chars: int = 6000) -> str:
        parts : List[str] = []
        total  = 0
        for d in docs:
            meta    = d.metadata or {}
            header  = f"[source: {meta.get('source','unknown')}"
            if "page" in meta and meta["page"] is not None:
                header += f", page {meta['page']}"
            header += "]"
            text    = (d.page_content or "").strip()
            chunk   = f"{header}\n{text}"
            if total + len(chunk) > max_chars:
                break
            parts.append(chunk)
            total += len(chunk)
        return "\n\n---\n\n".join(parts)

    # -------------------------
    # Gradio handlers
    # -------------------------
    def on_provider_change(self, provider: str):
        if provider == "OpenAI":
            return gr.update(choices=[m.value for m in OpenAIChatModels],
                             value=OpenAIChatModels.GPT35Turbo.value)
        if provider == "Ollama":
            return gr.update(choices=[m.value for m in OllamaChatModels],
                             value=OllamaChatModels.Mistral_7B_Instruct.value)
        return gr.update(choices=[m.value for m in TransformersChatModels],
                         value=TransformersChatModels.Mistral_7B_Instruct.value)

    def on_apply_settings(self, provider: str, model_id: str, temp: float, top_p: float,
                          max_tokens: int, system_prompt: str, chain_type: str, k: int,
                          score_threshold: Optional[float]):
        new_state = replace(
            self.ui_state,
            provider        = provider,
            model_id        = model_id,
            temperature     = float(temp),
            top_p           = float(top_p),
            max_tokens      = int(max_tokens),
            system_prompt   = system_prompt,
            chain_type      = chain_type,
            k               = int(k),
            score_threshold = (float(score_threshold) if score_threshold and score_threshold > 0 else None),
        )
        self._rebuild_chat_service_if_needed(new_state)
        return gr.update(value=f"✅ Settings applied — {provider} / {model_id} / Chain: {chain_type}")

    def on_rebuild_index(self, files: Optional[List[Any]]):
        paths = self._normalize_uploaded_paths(files)
        if not paths:
            return gr.update(value="⚠️ Please select at least one file (PDF/TXT/MD).")
        self._ensure_index_built(paths)
        self._rebuild_chat_service_if_needed(self.ui_state)
        return gr.update(value=f"✅ Index rebuilt from {len(paths)} file(s).")

    def on_clear_chat(self):
        return [], gr.update(value=""), gr.update(value="")

    def on_user_message(self, history: List[List[str]],
                        message: str,
                        use_custom_prompt: bool,
                        prompt_template: str):
        if use_custom_prompt and prompt_template and "{question}" in prompt_template and "{context}" in prompt_template:
            chat     = self._build_chat_adapter(self.ui_state)
            docs     = self._retrieve_docs(message, self.ui_state.k, self.ui_state.score_threshold)
            context  = self._context_from_docs(docs)

            prompt   = ChatPromptTemplate.from_messages([
                ("system", self.ui_state.system_prompt),
                ("human",  prompt_template),
            ])
            chain    = prompt | chat.get_client() | StrOutputParser()  # type: ignore[attr-defined]
            answer   = chain.invoke({"question": message, "context": context})
            history  = (history or []) + [[message, answer]]

            sources  : List[Dict[str, Any]] = []
            for d in docs:
                meta = d.metadata or {}
                sources.append({
                    "source" : meta.get("source", ""),
                    "page"   : meta.get("page"),
                    "snippet": (d.page_content or "")[:300].replace("\n", " "),
                })

            sources_md = self._sources_markdown({"sources": sources})
            debug_md   = f"*provider:* **{self.ui_state.provider}** — *model:* **{self.ui_state.model_id}** · *chain:* **CustomTemplate** · *k:* **{self.ui_state.k}**"
            return history, gr.update(value=sources_md), gr.update(value=debug_md)

        # Default path via ChatService
        self._rebuild_chat_service_if_needed(self.ui_state)
        resp      : ChatResponse = self.chat_service.ask_with_sources(message)  # type: ignore
        answer     = resp.answer or "(no answer)"
        history    = (history or []) + [[message, answer]]
        sources_md = self._sources_markdown(resp.meta)
        debug_md   = f"*provider:* **{self.ui_state.provider}** — *model:* **{self.ui_state.model_id}** · *chain:* **{self.ui_state.chain_type}** · *k:* **{self.ui_state.k}**"
        return history, gr.update(value=sources_md), gr.update(value=debug_md)

    # -------------------------
    # Build UI
    # -------------------------
    def render(self) -> gr.Blocks:
        with gr.Blocks(title="RAG Chat", theme=gr.themes.Soft()) as demo:
            gr.Markdown("# 📚 RAG Chat — Chat with your indexed documents")

            with gr.Row():
                with gr.Column(scale=3):
                    provider_dd = gr.Dropdown(PROVIDERS, value=DEFAULT_PROVIDER, label="Provider")
                    model_dd    = gr.Dropdown(
                        choices=([m.value for m in OpenAIChatModels] if DEFAULT_PROVIDER == "OpenAI"
                                 else [m.value for m in OllamaChatModels] if DEFAULT_PROVIDER == "Ollama"
                                 else [m.value for m in TransformersChatModels]),
                        value  = DEFAULT_MODEL,
                        label  = "Model",
                    )
                    provider_dd.change(self.on_provider_change, inputs=provider_dd, outputs=model_dd)

                    temp       = gr.Slider(0.0, 1.0, value=0.2, step=0.05, label="Temperature")
                    top_p      = gr.Slider(0.0, 1.0, value=0.9, step=0.05, label="Top-p")
                    max_tok    = gr.Slider(16, 4096, value=256, step=16, label="Max tokens")
                    sys_prompt = gr.Textbox(value=DEFAULT_SYSTEM_PROMPT, lines=3, label="System prompt")

                    chain      = gr.Radio(
                        choices=[ChainType.Stuff, ChainType.MapReduce, ChainType.Refine],
                        value  = ChainType.Stuff,
                        label  = "Chain type",
                    )
                    k          = gr.Slider(1, 10, value=2, step=1, label="Retriever k")
                    score      = gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="Score threshold (0=off)")

                    apply_btn  = gr.Button("Apply settings", variant="primary")
                    apply_out  = gr.Markdown()

                with gr.Column(scale=4):
                    files      = gr.File(file_count="multiple", file_types=[".pdf", ".txt", ".md"], label="Upload files to index")
                    build_btn  = gr.Button("Rebuild index from uploaded files")
                    build_out  = gr.Markdown()

                    with gr.Accordion("Custom Prompt (optional)", open=False):
                        use_custom_prompt = gr.Checkbox(label="Use custom prompt template", value=False)
                        prompt_template   = gr.Textbox(
                            value=DEFAULT_PROMPT_TEMPLATE,
                            lines=12,
                            label="Prompt template (must include {context} and {question})",
                        )

                    chat      = gr.Chatbot(value=[], height=420)
                    msg       = gr.Textbox(placeholder="Ask a question about your documents…", label="Your message")
                    with gr.Row():
                        send   = gr.Button("Send", variant="primary")
                        clear  = gr.Button("Clear")

                    sources_md = gr.Markdown()
                    debug_md   = gr.Markdown()

            # Events
            apply_btn.click(
                self.on_apply_settings,
                inputs =[provider_dd, model_dd, temp, top_p, max_tok, sys_prompt, chain, k, score],
                outputs=[apply_out],
            )

            build_btn.click(self.on_rebuild_index, inputs=[files], outputs=[build_out])

            send.click(self.on_user_message, inputs=[chat, msg, use_custom_prompt, prompt_template], outputs=[chat, sources_md, debug_md])
            msg.submit(self.on_user_message, inputs=[chat, msg, use_custom_prompt, prompt_template], outputs=[chat, sources_md, debug_md])

            clear.click(self.on_clear_chat, inputs=None, outputs=[chat, sources_md, debug_md])

            def _init():
                self._rebuild_chat_service_if_needed(self.ui_state)
                return gr.update(value="✅ Ready.")
            demo.load(_init, inputs=None, outputs=[apply_out])

        return demo
