# app/ai/chat_adapters/abstract_chat_adapter.py

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Union, List  # <-- added List
import json  # <-- for tool schema formatting

from langchain_core.language_models import BaseLanguageModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import Runnable

from app.ai.chat_response import ChatResponse
from app.ai.chat_protocol import ChatProtocol


class AbstractChatAdapter(ChatProtocol, ABC):
    """
    Abstract base class providing common chat adapter behavior:
    - Shared configuration (model_id, provider, temperature, top_p, max_tokens, system)
    - Client lifecycle (lazy construction and reuse)
    - Common ask methods with system prompt and multiple input fallbacks
    - Simple fluent setters
    """

    def __init__(
        self,
        *,
        provider: str,
        model_id: str,
        temperature: float = 0.0,
        auto_pull: bool = False,  # some providers may use this; others can ignore
    ) -> None:
        self._provider: str = provider
        self._model_id: str = model_id
        self._temp: float = float(temperature)
        self._max_tokens: Optional[int] = None
        self._top_p: Optional[float] = None
        self._system: str = "You are a concise, helpful assistant."
        self._client: Optional[BaseLanguageModel] = None
        self._auto_pull: bool = bool(auto_pull)

        # --- tool-calling config ---
        self._tools: Optional[List[Dict[str, Any]]] = None
        self._tool_choice: str = "auto"

    # -------- properties --------
    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def provider(self) -> str:
        return self._provider

    # -------- lifecycle ---------
    def get_client(self) -> BaseLanguageModel:
        if self._client is None:
            self._client = self._build_client()
        return self._client

    @abstractmethod
    def _build_client(self) -> BaseLanguageModel:
        """
        Construct and return a concrete LangChain-compatible chat model.
        Child classes should map generic fields (temperature, top_p, max_tokens)
        to provider-specific parameter names.
        """
        raise NotImplementedError

    # Optional hook for providers that need to ensure local availability, downloads, etc.
    def _ensure_model_present(self) -> None:
        return

    # -------- fluent config -----
    def set_temperature(self, temperature: float) -> "AbstractChatAdapter":
        self._temp = float(temperature)
        self._client = None
        return self

    def set_max_tokens(self, max_tokens: int) -> "AbstractChatAdapter":
        self._max_tokens = int(max_tokens)
        self._client = None
        return self

    def set_top_p(self, top_p: float) -> "AbstractChatAdapter":
        self._top_p = float(top_p)
        self._client = None
        return self

    def set_system_prompt(self, system: str) -> "AbstractChatAdapter":
        self._system = system
        return self

    # ---------- NEW: tools ----------
    def set_tools(self, tools: List[Dict[str, Any]] | None, tool_choice: str = "auto") -> "AbstractChatAdapter":
        self._tools = tools or None
        self._tool_choice = tool_choice or "auto"
        return self

    # -------- internals ---------
    def _chain(self, prompt: ChatPromptTemplate) -> Runnable:
        return prompt | self.get_client() | StrOutputParser()

    def _tool_instruction_block(self) -> str:
        """
        If tools are registered and tool_choice != 'none', return a compact
        instruction block that teaches the model how to call a tool by emitting:
            TOOL_CALL: {"name": "...", "arguments": {...}}
        Otherwise, return an empty string.
        """
        if not self._tools or str(self._tool_choice).lower() == "none":
            return ""
        # Reduce tool schema to essentials (name/description/parameters)
        descs = []
        for t in self._tools:
            fn = t.get("function", {})
            descs.append({
                "name": fn.get("name"),
                "description": fn.get("description"),
                "parameters": fn.get("parameters", {}),
            })
        return (
            "\nTOOLS AVAILABLE:\n"
            + json.dumps(descs, ensure_ascii=False)
            + "\n\nIf a tool would answer better, respond with exactly one line:\n"
              "TOOL_CALL: {\"name\": \"<tool_name>\", \"arguments\": { ... JSON args ... }}\n"
              "Otherwise, write a normal answer.\n"
        )

    def _compose_system(self) -> str:
        """
        Compose the effective system prompt, appending the tool instruction block
        if tools are registered.
        """
        parts = [self._system.strip()] if self._system else []
        tool_block = self._tool_instruction_block()
        if tool_block:
            parts.append(tool_block)
        return "\n".join(parts).strip()

    # -------- calls -------------
    def ask(self, question: str) -> ChatResponse:
        # Use composed system (with tools if present)
        sys_prompt = self._compose_system()
        prompt = ChatPromptTemplate.from_messages(
            [("system", sys_prompt), ("human", "{question}")]
        )
        chain = self._chain(prompt)
        try:
            answer = chain.invoke({"question": question})
        except Exception:
            try:
                answer = chain.invoke({"query": question})
            except Exception:
                answer = chain.invoke(question)
        return ChatResponse(
            question=question,
            answer=answer,
            meta={"provider": self._provider, "model": self._model_id},
        )

    def ask_with_template(
        self, question: str, template: Union[str, PromptTemplate]
    ) -> ChatResponse:
        # Use composed system (with tools if present)
        sys_prompt = self._compose_system()

        if isinstance(template, str):
            prompt = ChatPromptTemplate.from_messages(
                [("system", sys_prompt), ("human", template)]
            )
        else:
            prompt = ChatPromptTemplate.from_messages(
                [("system", sys_prompt), ("human", template.template)]
            )
        chain = self._chain(prompt)
        answer = chain.invoke({"question": question})
        return ChatResponse(
            question=question,
            answer=answer,
            meta={"provider": self._provider, "model": self._model_id},
        )
