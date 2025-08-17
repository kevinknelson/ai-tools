from app.compat                                import StrEnum
from typing                                    import Optional, Dict, Any
from langchain_core.embeddings                 import Embeddings
from langchain_cohere                          import CohereEmbeddings
from app.ai.embedding_protocol                 import EmbeddingProtocol
from app.ai.index_meta                         import SimilarityConfig

class CohereEmbeddingModels(StrEnum):
    EnglishV3 = "embed-english-v3.0"

_REGISTRY : Dict[CohereEmbeddingModels, Dict[str, Any]] = {
    CohereEmbeddingModels.EnglishV3 : {"dims": 1024, "normalize": True, "metric": "cosine"},
}

class _CohereDual(Embeddings):
    def __init__(self, model: str):
        self._doc = CohereEmbeddings(model=model, input_type="search_document")
        self._qry = CohereEmbeddings(model=model, input_type="search_query")
    def embed_documents(self, texts):
        return self._doc.embed_documents(texts)
    def embed_query(self, text):
        return self._qry.embed_query(text)

class CohereAdapter(EmbeddingProtocol):
    Model = CohereEmbeddingModels

    def __init__(self, model_id: Model = Model.EnglishV3):
        cfg                                     = _REGISTRY.get(model_id, {"dims": None, "normalize": True, "metric": "cosine"})
        self._model_id   : str                  = model_id
        self._provider   : str                  = "cohere"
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
            # Dual client: Cohere expects different input_type for docs vs queries
            self._client = _CohereDual(model=self._model_id)
        return self._client

    def get_dims(self) -> int:
        if self._dims is None:
            vec        = self.get_client().embed_query("dim_check")
            self._dims = len(vec)
        return self._dims
