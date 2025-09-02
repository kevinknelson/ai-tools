from typing import Any, Dict, Optional, Union
from enum import StrEnum

from langchain_community.chat_models import ChatOllama
from langchain_core.language_models import BaseLanguageModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import Runnable

from .abstract_chat_adapter import AbstractChatAdapter

from app.ai.chat_response import ChatResponse
from app.ai.chat_protocol import ChatProtocol

# Optionally enumerate known models
class OllamaChatModels(StrEnum):
    MISTRAL_7B = "mistral:7b-instruct"
    LLAMA3_8B  = "llama3:8b-instruct"


class OllamaChatAdapter(AbstractChatAdapter):
    def __init__(
        self,
        model_id: str = "mistral:7b-instruct",
        temperature: float = 0.0,
        *,
        auto_pull: bool = True,
    ):
        super().__init__(
            provider="ollama",
            model_id=model_id,
            temperature=temperature,
            auto_pull=auto_pull,
        )

    def set_tools(self, tools, tool_choice: str = "auto"):
        raise NotImplementedError(
            f"Tool calling is not implemented for {self.__class__.__name__} "
            f"(provider={self._provider}, model={self._model_id})"
        )

    def _ensure_model_present(self) -> None:
        if not self._auto_pull:
            return
        try:
            import ollama  # type: ignore   # FIX: ensure client import actually happens
        except Exception as e:
            raise RuntimeError(
                "Ollama Python client not installed; run `pip install ollama`."
            ) from e

        try:
            # fast existence check; raises if missing in some versions
            names = {m.get("name") for m in ollama.list().get("models", [])}  # type: ignore[attr-defined]
            if self._model_id in names:
                return
        except Exception:
            # If list fails, we’ll attempt a show; if that fails, we’ll pull.
            try:
                _ = ollama.show(self._model_id)  # type: ignore[attr-defined]
                return
            except Exception:
                pass

        # Not present locally — pull it.
        try:
            print(f"↻ Pulling Ollama model '{self._model_id}' (first run only)…")
            for _ in ollama.pull(self._model_id, stream=True):  # type: ignore[attr-defined]
                pass
        except Exception as e:
            raise RuntimeError(
                f"Failed to pull Ollama model '{self._model_id}'. "
                f"Ensure the Ollama daemon is running (e.g., `ollama serve`) and the model name is correct."
            ) from e

    def _build_client(self) -> BaseLanguageModel:
        # Ensure the model exists locally before constructing ChatOllama
        self._ensure_model_present()
        params: Dict[str, Any] = {
            "model": self._model_id,
            "temperature": self._temp,
        }
        if self._top_p is not None:
            params["top_p"] = self._top_p
        if self._max_tokens is not None:
            # Ollama parameter name for max tokens is `num_predict`
            params["num_predict"] = self._max_tokens
        return ChatOllama(**params)
