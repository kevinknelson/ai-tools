from app.compat                                 import StrEnum
from typing                                     import Optional, Union, Dict, Any
import os
from langchain_openai                           import ChatOpenAI
from langchain_core.language_models             import BaseLanguageModel
from langchain_core.output_parsers              import StrOutputParser
from langchain_core.runnables                   import Runnable
from langchain_core.prompts                     import ChatPromptTemplate, PromptTemplate
from app.ai.chat_protocol                       import ChatProtocol
from app.ai.chat_response                       import ChatResponse

class OpenAIChatModels(StrEnum):
    GPT35Turbo  = "gpt-3.5-turbo"
    GPT4oMini   = "gpt-4o-mini"
    GPT4o       = "gpt-4o"

class OpenAIChatAdapter(ChatProtocol):
    Model = OpenAIChatModels

    def __init__(self,
                 model      : "OpenAIChatAdapter.Model" = Model.GPT35Turbo,
                 temperature: float = 0.0,
                 timeout    : Optional[int] = 60,
                 api_key    : Optional[str] = None):
        self._model_id   : str                         = model
        self._provider   : str                         = "openai"
        self._client     : Optional[BaseLanguageModel] = None
        self._temp       : float                       = temperature
        self._max_tokens : Optional[int]               = None
        self._top_p      : Optional[float]             = None
        self._timeout    : Optional[int]               = timeout
        self._system     : str                         = "You are a concise, helpful assistant."
        self._api_key    : Optional[str]               = api_key

    @property
    def model_id(self) -> str:      return self._model_id
    @property
    def provider(self) -> str:      return self._provider

    # ---------- presence / client ----------
    def _ensure_model_present(self):
        key = self._api_key or os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_TOKEN")
        if not key:
            raise RuntimeError(
                "OPENAI_API_KEY not set. Set env `OPENAI_API_KEY` or pass `api_key=` to OpenAIChatAdapter."
            )
        # make sure downstream sees it
        os.environ.setdefault("OPENAI_API_KEY", key)

    def _build_client(self) -> BaseLanguageModel:
        self._ensure_model_present()
        params: Dict[str, Any] = {
            "model"      : self._model_id,
            "temperature": self._temp,
            "timeout"    : self._timeout,
        }
        if self._max_tokens is not None: params["max_tokens"] = self._max_tokens
        if self._top_p      is not None: params["top_p"]      = self._top_p
        try:
            return ChatOpenAI(**params)
        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize OpenAI chat model '{self._model_id}'. "
                f"Check API key, network, and model availability."
            ) from e

    def get_client(self) -> BaseLanguageModel:
        if self._client is None:
            self._client = self._build_client()
        return self._client

    # ---------- fluent config ----------
    def set_temperature(self, temperature: float) -> "OpenAIChatAdapter":
        self._temp   = float(temperature); self._client = None; return self

    def set_max_tokens(self, max_tokens: int) -> "OpenAIChatAdapter":
        self._max_tokens = int(max_tokens); self._client = None; return self

    def set_top_p(self, top_p: float) -> "OpenAIChatAdapter":
        self._top_p = float(top_p); self._client = None; return self

    def set_system_prompt(self, system: str) -> "OpenAIChatAdapter":
        self._system = system; return self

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
