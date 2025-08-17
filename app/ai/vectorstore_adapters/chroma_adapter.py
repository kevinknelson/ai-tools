# app/ai/vectorstore_adapters/chroma_adapter.py
from typing import List
from langchain_core.embeddings import Embeddings
from langchain_core.documents  import Document
from langchain_core.vectorstores import VectorStore
from langchain_chroma import Chroma  # requires: pip install -U langchain-chroma chromadb
from app.ai.vectorstore_protocol import VectorStoreProtocol


class ChromaAdapter(VectorStoreProtocol):
    def from_documents(self, docs: List[Document], emb: Embeddings, persist_path: str) -> VectorStore:
        # Chroma auto-persists when persist_directory is set (chromadb >= 0.4)
        return Chroma.from_documents(docs, emb, persist_directory=persist_path)

    def load(self, persist_path: str, emb: Embeddings) -> VectorStore:
        return Chroma(persist_directory=persist_path, embedding_function=emb)

    def persist(self, store: VectorStore, persist_path: str) -> None:
        # No-op on modern Chroma; auto-persist is already handled by persist_directory.
        return
