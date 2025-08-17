# app/ai/chat_adapters/transformers_chat_adapter.py
from app.compat                                     import StrEnum
from typing                                         import Any, Dict, Optional, Union
from langchain_community.llms                       import HuggingFacePipeline
from langchain_core.language_models                 import BaseLanguageModel
from langchain_core.output_parsers                  import StrOutputParser
from langchain_core.runnables                       import Runnable
from langchain_core.prompts                         import ChatPromptTemplate, PromptTemplate
from app.ai.chat_protocol                           import ChatProtocol
from app.ai.chat_response                            import ChatResponse

class TransformersChatModels(StrEnum):
    Llama3_8B_Instruct        = "meta-llama/Meta-Llama-3-8B-Instruct"
    Llama3_70B_Instruct       = "meta-llama/Meta-Llama-3-70B-Instruct"
    Mistral_7B_Instruct       = "mistralai/Mistral-7B-Instruct-v0.3"
    Mixtral_8x7B_Instruct     = "mistralai/Mixtral-8x7B-Instruct-v0.1"
    Qwen25_7B_Instruct        = "Qwen/Qwen2.5-7B-Instruct"
    Qwen25_14B_Instruct       = "Qwen/Qwen2.5-14B-Instruct"
    Gemma2_2B_It              = "google/gemma-2-2b-it"
    Gemma2_9B_It              = "google/gemma-2-9b-it"
    Phi3_Mini_4K_Instruct     = "microsoft/Phi-3-mini-4k-instruct"
    TinyLlama_1B_Chat         = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

class TransformersChatAdapter(ChatProtocol):
    """
    If `pipeline` is None and `auto_download=True`, we auto-create a Transformers pipeline
    for `model_id` (downloads weights if missing). This keeps usage key-free.
    """

    def __init__(self,
                 pipeline        : "transformers.Pipeline | None",
                 model_id        : str,
                 provider        : str = "hf-local",
                 system          : str = "You are a concise, helpful assistant.",
                 *,
                 auto_download   : bool = True,
                 task            : str   = "text-generation",
                 pipeline_kwargs : Optional[Dict[str, Any]] = None):
        self._pipe       = pipeline
        self._client    : Optional[BaseLanguageModel] = None
        self._model_id  : str                         = model_id
        self._provider  : str                         = provider
        self._system    : str                         = system
        self._temp      : Optional[float]             = None
        self._max_tokens: Optional[int]               = None
        self._top_p     : Optional[float]             = None
        self._auto_dl   : bool                        = auto_download
        self._task      : str                         = task
        self._pipe_kwargs: Dict[str, Any]             = pipeline_kwargs or {}

    @property
    def model_id(self) -> str:      return self._model_id
    @property
    def provider(self) -> str:      return self._provider

    # ---------- presence / client ----------
    def _ensure_model_present(self):
        if self._pipe is not None:
            return
        if not self._auto_dl:
            raise RuntimeError(
                "Transformers pipeline not provided and auto_download=False. "
                "Pass a prebuilt pipeline or enable auto_download."
            )
        try:
            from transformers import pipeline as hf_pipeline  # lazy import
        except Exception as e:
            raise RuntimeError(
                "Transformers not installed. Install with:\n"
                "  pip install 'transformers>=4.40' accelerate torch --extra-index-url https://download.pytorch.org/whl/cu121"
            ) from e

        defaults = {"model": self._model_id, "device_map": "auto", "torch_dtype": "auto"}
        defaults.update(self._pipe_kwargs)
        try:
            self._pipe = hf_pipeline(self._task, **defaults)
        except Exception as e:
            raise RuntimeError(
                f"Failed to create Transformers pipeline for '{self._model_id}'. "
                f"Check model id and local CUDA/CPU torch install."
            ) from e

    def _apply_gen_config(self):
        if self._pipe is None: return
        gc = getattr(self._pipe.model, "generation_config", None)
        if not gc: return
        if self._temp is not None or (self._top_p is not None and self._top_p < 1.0):
            gc.do_sample = True
        if self._temp       is not None: gc.temperature     = float(self._temp)
        if self._top_p      is not None: gc.top_p           = float(self._top_p)
        if self._max_tokens is not None: gc.max_new_tokens  = int(self._max_tokens)

    def _build_client(self) -> BaseLanguageModel:
        self._ensure_model_present()
        self._apply_gen_config()
        try:
            return HuggingFacePipeline(pipeline=self._pipe)
        except Exception as e:
            raise RuntimeError("Failed to wrap Transformers pipeline with HuggingFacePipeline.") from e

    def get_client(self) -> BaseLanguageModel:
        if self._client is None:
            self._client = self._build_client()
        return self._client

    # ---------- fluent config ----------
    def set_temperature(self, temperature: float) -> "TransformersChatAdapter":
        self._temp = float(temperature)
        self._apply_gen_config()
        return self

    def set_max_tokens(self, max_tokens: int) -> "TransformersChatAdapter":
        self._max_tokens = int(max_tokens)
        self._apply_gen_config()
        return self

    def set_top_p(self, top_p: float) -> "TransformersChatAdapter":
        self._top_p = float(top_p)
        self._apply_gen_config()
        return self

    def set_system_prompt(self, system: str) -> "TransformersChatAdapter":
        self._system = system
        return self

    # ---------- internals / calls ----------
    def _chain(self, prompt: ChatPromptTemplate) -> Runnable:
        return prompt | self.get_client() | StrOutputParser()

    def ask(self, question: str) -> ChatResponse:
        prompt = ChatPromptTemplate.from_messages([("system", self._system), ("human", "{question}")])
        answer = self._chain(prompt).invoke({"question": question})
        return ChatResponse(question=question, answer=answer, meta={"provider": self._provider, "model": self._model_id})

    def ask_with_template(self, question: str, template: Union[str, PromptTemplate]) -> ChatResponse:
        prompt = (ChatPromptTemplate.from_messages([("system", self._system), ("human", template)])
                  if isinstance(template, str)
                  else ChatPromptTemplate.from_messages([("system", self._system), ("human", template.template)]))
        answer = self._chain(prompt).invoke({"question": question})
        return ChatResponse(question=question, answer=answer, meta={"provider": self._provider, "model": self._model_id})
