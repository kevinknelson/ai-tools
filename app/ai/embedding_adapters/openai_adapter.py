from app.compat                                import StrEnum
from typing                                    import Optional, Dict, Any
from langchain_core.embeddings                 import Embeddings
from langchain_openai                          import OpenAIEmbeddings
from app.ai.embedding_protocol                 import EmbeddingProtocol
from app.ai.index_meta                         import SimilarityConfig

class OpenAIEmbeddingModels(StrEnum):
    Small  = "text-embedding-3-small"
    Large  = "text-embedding-3-large"

_REGISTRY : Dict[OpenAIEmbeddingModels, Dict[str, Any]] = {
    OpenAIEmbeddingModels.Small : {"dims": 1536, "normalize": False, "metric": "cosine"},
    OpenAIEmbeddingModels.Large : {"dims": 3072, "normalize": False, "metric": "cosine"},
}

class OpenAIAdapter(EmbeddingProtocol):
    Model = OpenAIEmbeddingModels

    def __init__(self, model_id: Model = Model.Small):
        cfg                                     = _REGISTRY.get(model_id, {"dims": None, "normalize": False, "metric": "cosine"})
        self._model_id   : str                  = model_id
        self._provider   : str                  = "openai"
        self._dims       : Optional[int]        = cfg["dims"]
        self._normalize  : bool                 = cfg["normalize"]
        self._metric     : str                  = cfg["metric"]
        self._client     : Optional[Embeddings] = None
        self._similarity : SimilarityConfig     = SimilarityConfig(metric=self._metric, normalize=self._normalize)

    @property
    def model_id(self) -> str:                  return self._model_id
    @property
    def provider(self) -> str:                  return self._provider
    @property
    def similarity(self) -> SimilarityConfig:   return self._similarity

    def get_client(self) -> Embeddings:
        if self._client is None:
            self._client = OpenAIEmbeddings(model=self._model_id)   # StrEnum works as str
        return self._client

    def get_dims(self) -> int:
        if self._dims is None:
            vec        = self.get_client().embed_query("dim_check")
            self._dims = len(vec)
        return self._dims
