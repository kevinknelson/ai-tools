from typing                         import Any, Dict, Optional, Union
from langchain_core.language_models import BaseLanguageModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import Runnable
from langchain_openai               import ChatOpenAI
from app.compat                     import StrEnum

from .abstract_chat_adapter         import AbstractChatAdapter

from app.ai.chat_response import ChatResponse
from app.ai.chat_protocol import ChatProtocol


class OpenAIChatModels(StrEnum):
    GPT35Turbo = "gpt-3.5-turbo"   # TODO: confirm project default(s)


class OpenAIChatAdapter(AbstractChatAdapter):
    """
    OpenAI chat adapter backed by langchain_openai.ChatOpenAI.
    Relies on environment variables by default (OPENAI_API_KEY, etc.).
    """

    def __init__(self,
                 model_id     : str   = "gpt-3.5-turbo",
                 temperature  : float = 0.0,
                 *,
                 api_key      : Optional[str] = None,
                 organization : Optional[str] = None,
                 base_url     : Optional[str] = None,
                 model_kwargs : Optional[Dict[str, Any]] = None,
                 system       : str   = "You are a concise, helpful assistant."):
        super().__init__(provider="openai", model_id=model_id, temperature=temperature)
        self._api_key      = api_key
        self._organization = organization
        self._base_url     = base_url
        self._model_kwargs = dict(model_kwargs or {})
        self.set_system_prompt(system)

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
        params: Dict[str, Any] = {
            "model"      : self._model_id,
            "temperature": self._temp,
        }
        if self._top_p is not None:
            params["top_p"] = self._top_p
        if self._max_tokens is not None:
            params["max_tokens"] = self._max_tokens

        # Optional explicit auth/config overrides; env vars are used if None
        if self._api_key is not None:
            params["api_key"] = self._api_key
        if self._organization is not None:
            params["organization"] = self._organization
        if self._base_url is not None:
            params["base_url"] = self._base_url
        if self._model_kwargs:
            params.update(self._model_kwargs)

        return ChatOpenAI(**params)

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
