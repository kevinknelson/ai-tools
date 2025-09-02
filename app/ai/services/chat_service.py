from typing                                      import Optional, Dict, Any, List
from langchain.chains.retrieval_qa.base          import RetrievalQA
from langchain_core.vectorstores                 import VectorStore
from langchain_core.language_models              import BaseLanguageModel
from langchain_core.documents                    import Document
from app.ai.chain_types                          import ChainType
from app.ai.chat_protocol                        import ChatProtocol
from app.ai.chat_response                        import ChatResponse


class ChatService:
    def __init__(self):
        self._vectorstore     : Optional[VectorStore]       = None
        self._chat            : Optional[ChatProtocol]      = None
        self._llm             : Optional[BaseLanguageModel] = None
        self._chain_type      : str                         = ChainType.Stuff
        self._result_count    : int                         = 2
        self._score_threshold : Optional[float]             = None
        self._qa_chain        : Optional[RetrievalQA]       = None
        self._is_changed      : bool                        = False

    @classmethod
    def with_config(cls, vectorstore: VectorStore, chat_model: ChatProtocol):
        inst                = cls()
        inst._vectorstore   = vectorstore
        inst._chat          = chat_model
        return inst

    def _forceReset(self):
        self._qa_chain   = None
        self._llm        = None
        self._is_changed = False

    def outputSettingLog(self, message: str):
        prefix  = "\n\n" if not self._is_changed else ""
        action  = "Setting" if self._qa_chain is None else "Changing"
        print(f"{prefix}**** ℹ️ {action}: {message} ****")

    def setChatModel(self, chat_model: ChatProtocol):
        self.outputSettingLog(f"_chat model = {chat_model.provider}:{chat_model.model_id}")
        self._chat       = chat_model
        self._llm        = None
        self._is_changed = True
        return self

    def setChainType(self, chain_type: ChainType):
        self.outputSettingLog(f"_chain_type = {chain_type}")
        self._chain_type   = chain_type
        self._is_changed   = True
        return self

    def setResultCount(self, count: int):
        self.outputSettingLog(f"_result_count = {count}")
        self._result_count = count
        self._is_changed   = True
        return self

    def setScoreThreshold(self, threshold: float):
        self.outputSettingLog(f"_score_threshold = {threshold}")
        self._score_threshold = threshold
        self._is_changed      = True
        return self

    def setTemperature(self, temperature: float):
        assert self._chat is not None, "chat model not configured"
        self._chat.set_temperature(temperature)
        self._is_changed = True
        return self

    def setMaxTokens(self, max_tokens: int):
        assert self._chat is not None, "chat model not configured"
        self._chat.set_max_tokens(max_tokens)
        self._is_changed = True
        return self

    def setTopP(self, top_p: float):
        assert self._chat is not None, "chat model not configured"
        self._chat.set_top_p(top_p)
        self._is_changed = True
        return self
    
    def setTools(self, tools: List[Dict[str, Any]] | None, tool_choice: str = "auto"):
        assert self._chat is not None, "chat model not configured"
        self._chat.set_tools(tools, tool_choice)
        self._is_changed = True
        return self

    def setSystemPrompt(self, system: str):
        assert self._chat is not None, "chat model not configured"
        self._chat.set_system_prompt(system)
        self._is_changed = True
        return self

    def _build_chain(self):
        if self._is_changed and self._qa_chain is not None:
            self._forceReset()

        if not self._qa_chain:
            assert self._vectorstore is not None, "vectorstore not configured"
            assert self._chat        is not None, "chat model not configured"

            if self._llm is None:
                self._llm = self._chat.get_client()

            retrieval_kwargs: Dict[str, Any] = {"k": self._result_count}
            if self._score_threshold is not None:
                retrieval_kwargs["score_threshold"] = self._score_threshold

            retriever = self._vectorstore.as_retriever(search_kwargs=retrieval_kwargs)

            self._qa_chain = RetrievalQA.from_chain_type(
                llm                     = self._llm,
                chain_type              = self._chain_type,
                retriever               = retriever,
                return_source_documents = True,
            )

    def _invoke_chain(self, q: str):
        for payload in ({"question": q}, {"query": q}, {"input": q}, q):
            try:
                return self._qa_chain.invoke(payload)
            except Exception:
                continue
        return self._qa_chain.invoke({"query": q})

    def ask(self, question: str) -> ChatResponse:
        self._build_chain()
        try:
            result = self._invoke_chain(question)
            answer = result["result"]
            meta   = {"chain_type": self._chain_type, "k": self._result_count, "score_threshold": self._score_threshold}
            return ChatResponse(question=question, answer=answer, meta=meta)
        except Exception as e:
            import traceback
            traceback.print_exc()
            return ChatResponse(question=question, answer="", meta={"error": str(e)})

    def ask_with_sources(self, question: str, prompt_template: Optional[str] = None) -> ChatResponse:
        self._build_chain()
        try:
            if prompt_template:
                # do retrieval manually to format context
                retriever = self._vectorstore.as_retriever(search_kwargs={"k": self._result_count})
                docs: List[Document] = retriever.get_relevant_documents(question)
                context = "\n\n".join(d.page_content for d in docs)
                prompt  = prompt_template.format(context=context, question=question)

                result  = self._invoke_chain(prompt)
            else:
                result  = self._invoke_chain(question)
                docs    : List[Document] = result.get("source_documents") or []

            answer  = result["result"]
            if not prompt_template:
                docs = result.get("source_documents") or []

            sources = []
            for d in docs:
                meta    = d.metadata or {}
                source  = meta.get("source", "")
                page    = meta.get("page")
                snippet = (d.page_content or "")[:300].replace("\n", " ")
                sources.append({"source": source, "page": page, "snippet": snippet})

            return ChatResponse(
                question = question,
                answer   = answer,
                meta     = {"chain_type": self._chain_type,
                            "k": self._result_count,
                            "score_threshold": self._score_threshold,
                            "sources": sources}
            )
        except Exception as e:
            import traceback
            traceback.print_exc()
            return ChatResponse(question=question, answer="", meta={"error": str(e)})

    def close(self):
        self._qa_chain    = None
        self._vectorstore = None
        self._llm         = None
        self._chat        = None

    def closeVectorStore(self):
        if self._vectorstore is None:
            return
        vs = self._vectorstore
        if hasattr(vs, "close"):
            try: vs.close()
            except Exception: pass
        elif hasattr(vs, "shutdown"):
            try: vs.shutdown()
            except Exception: pass
        elif hasattr(vs, "dispose"):
            try: vs.dispose()
            except Exception: pass
