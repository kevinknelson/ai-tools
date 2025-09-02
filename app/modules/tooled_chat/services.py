import sys, os
from functools                                       import lru_cache
from pathlib                                         import Path

from app.ai.services.chat_service                    import ChatService
from app.ai.services.embedding_service               import EmbeddingService
from app.ai.vectorstore_adapters.faiss_adapter       import FaissAdapter
from app.ai.embedding_adapters.openai_adapter        import OpenAIAdapter, OpenAIEmbeddingModels
from app.ai.chat_adapters.openai_chat_adapter        import OpenAIChatAdapter, OpenAIChatModels
from dotenv                                          import load_dotenv

load_dotenv(dotenv_path=".env", override=True)

@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    embedPath       = "_local-storage/tooled-index"
    assetPath       = "app/modules/tooled_chat/assets"
    embeddingModel  = OpenAIAdapter(OpenAIEmbeddingModels.Small)
    vectorStore     = FaissAdapter()

    Path(embedPath).mkdir(parents=True, exist_ok=True)
    return EmbeddingService.with_config(embeddingModel, vectorStore, embedPath, assetPath)

@lru_cache(maxsize=1)
def get_chat_service() -> ChatService:
    embeddingService = get_embedding_service()
    vectorStore      = embeddingService.get_vectorstore()
    chatAdapter      = OpenAIChatAdapter(OpenAIChatModels.GPT35Turbo)
    return ChatService.with_config(vectorStore, chatAdapter)