# app/ai/vectorstore_adapters/faiss_adapter.py
from typing import List
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_core.vectorstores import VectorStore
from app.ai.vectorstore_protocol import VectorStoreProtocol

class FaissAdapter(VectorStoreProtocol):
    def from_documents(self, docs: List[Document], emb: Embeddings, persist_path: str) -> VectorStore:
        store = FAISS.from_documents(docs, emb)
        store.save_local(persist_path)
        return store

    def load(self, persist_path: str, emb: Embeddings) -> VectorStore:
        return FAISS.load_local(persist_path, emb, allow_dangerous_deserialization=True)

    def persist(self, store: VectorStore, persist_path: str) -> None:
        store.save_local(persist_path)
