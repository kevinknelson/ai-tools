from app.compat                                import StrEnum
from typing                                    import Optional, Union
from langchain_ollama                          import ChatOllama
from langchain_core.language_models            import BaseLanguageModel
from langchain_core.output_parsers             import StrOutputParser
from langchain_core.runnables                  import Runnable
from langchain_core.prompts                    import ChatPromptTemplate, PromptTemplate
from app.ai.chat_protocol                      import ChatProtocol
from app.ai.chat_response                      import ChatResponse

class OllamaChatModels(StrEnum):
    Llama31_8B_Instruct       = "llama3.1:8b-instruct"
    Llama31_70B_Instruct      = "llama3.1:70b-instruct"
    Mistral_7B_Instruct       = "mistral:7b-instruct"
    Mixtral_8x7B_Instruct     = "mixtral:8x7b-instruct"
    Qwen25_7B_Instruct        = "qwen2.5:7b-instruct"
    Qwen25_14B_Instruct       = "qwen2.5:14b-instruct"
    Gemma2_2B_Instruct        = "gemma2:2b-instruct"
    Gemma2_9B_Instruct        = "gemma2:9b-instruct"
    Phi3_Mini_4K_Instruct     = "phi3:mini-4k-instruct"
    Deepseek_Coder_6_7B_Inst  = "deepseek-coder:6.7b-instruct"

class OllamaChatAdapter(ChatProtocol):
    def __init__(self, model_id: str = "mistral:7b-instruct", temperature: float = 0.0, *, auto_pull: bool = True):
        self._model_id   : str                        = model_id
        self._provider   : str                        = "ollama"
        self._client     : Optional[BaseLanguageModel]= None
        self._temp       : float                      = temperature
        self._max_tokens : Optional[int]              = None   # maps to num_predict
        self._top_p      : Optional[float]            = None
        self._system     : str                        = "You are a concise, helpful assistant."
        self._auto_pull  : bool                       = auto_pull

    # -------- properties --------
    @property
    def model_id(self) -> str:      return self._model_id
    @property
    def provider(self) -> str:      return self._provider

    # -------- lifecycle ---------
    def _ensure_model_present(self):
        if not self._auto_pull:
            return
        try:
            import ollama  # pip install ollama
        except Exception as e:
            raise RuntimeError("Ollama Python client not installed; run `pip install ollama`.") from e

        try:
            # fast existence check; raises if missing in some versions
            names = {m.get("name") for m in ollama.list().get("models", [])}
            if self._model_id in names:
                return
        except Exception:
            # If list fails, we’ll attempt a show; if that fails, we’ll pull.
            try:
                _ = ollama.show(self._model_id)  # may raise if not present
                return
            except Exception:
                pass

        # Not present locally — pull it.
        try:
            print(f"↻ Pulling Ollama model '{self._model_id}' (first run only)…")
            for _ in ollama.pull(self._model_id, stream=True):
                pass  # consume progress silently; you could log here if desired
        except Exception as e:
            # Common case: daemon not running
            raise RuntimeError(
                f"Failed to pull Ollama model '{self._model_id}'. "
                f"Ensure the Ollama daemon is running (e.g., `ollama serve`) and the model name is correct."
            ) from e

    def _build_client(self) -> BaseLanguageModel:
        # Ensure the model exists locally before constructing ChatOllama
        self._ensure_model_present()
        params: Dict[str, Any] = {
            "model"      : self._model_id,
            "temperature": self._temp,
        }
        if self._top_p      is not None: params["top_p"]       = self._top_p
        if self._max_tokens is not None: params["num_predict"] = self._max_tokens
        return ChatOllama(**params)

    def get_client(self) -> BaseLanguageModel:
        if self._client is None:
            self._client = self._build_client()
        return self._client

    # -------- fluent config -----
    def set_temperature(self, temperature: float) -> "OllamaChatAdapter":
        self._temp   = float(temperature)
        self._client = None
        return self

    def set_max_tokens(self, max_tokens: int) -> "OllamaChatAdapter":
        self._max_tokens = int(max_tokens)
        self._client     = None
        return self

    def set_top_p(self, top_p: float) -> "OllamaChatAdapter":
        self._top_p  = float(top_p)
        self._client = None
        return self

    def set_system_prompt(self, system: str) -> "OllamaChatAdapter":
        self._system = system
        return self

    # -------- internals ---------
    def _chain(self, prompt: ChatPromptTemplate) -> Runnable:
        return prompt | self.get_client() | StrOutputParser()

    # -------- calls -------------
    def ask(self, question: str) -> ChatResponse:
        prompt = ChatPromptTemplate.from_messages([("system", self._system), ("human", "{question}")])
        chain  = self._chain(prompt)
        try:
            answer = chain.invoke({"question": question})
        except Exception:
            try:    answer = chain.invoke({"query": question})
            except Exception:
                    answer = chain.invoke(question)
        return ChatResponse(question=question, answer=answer, meta={"provider": self._provider, "model": self._model_id})

    def ask_with_template(self, question: str, template: Union[str, PromptTemplate]) -> ChatResponse:
        if isinstance(template, str):
            prompt = ChatPromptTemplate.from_messages([("system", self._system), ("human", template)])
        else:
            prompt = ChatPromptTemplate.from_messages([("system", self._system), ("human", template.template)])
        chain  = self._chain(prompt)
        answer = chain.invoke({"question": question})
        return ChatResponse(question=question, answer=answer, meta={"provider": self._provider, "model": self._model_id})
