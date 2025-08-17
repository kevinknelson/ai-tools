import torch
from app.compat                 import StrEnum
from typing                     import Optional, Dict, Any
from langchain_core.embeddings  import Embeddings
from langchain_huggingface      import HuggingFaceEmbeddings
from app.ai.embedding_protocol  import EmbeddingProtocol
from app.ai.index_meta          import SimilarityConfig

class HuggingFaceEmbeddingModels(StrEnum):
    # Hugging Face
    MiniLmL6        = "all-MiniLM-L6-v2"
    MiniLmL12       = "all-MiniLM-L12-v2"
    E5Base          = "intfloat/e5-base-v2"
    E5Large         = "intfloat/e5-large-v2"
    BgeBase         = "BAAI/bge-base-en-v1.5"
    BgeLarge        = "BAAI/bge-large-en-v1.5"
    NomicEmbedText  = "nomic-ai/nomic-embed-text-v1"
 
_REGISTRY : Dict[str, Dict[str, Any]] = {
    HuggingFaceEmbeddingModels.MiniLmL6         : {"dims": 384,  "normalize": True,  "metric": "cosine", "doc_prefix": "",          "query_prefix": ""},
    HuggingFaceEmbeddingModels.MiniLmL12        : {"dims": 384,  "normalize": True,  "metric": "cosine", "doc_prefix": "",          "query_prefix": ""},
    HuggingFaceEmbeddingModels.E5Base           : {"dims": 768,  "normalize": True,  "metric": "cosine", "doc_prefix": "passage: ", "query_prefix": "query: "},
    HuggingFaceEmbeddingModels.E5Large          : {"dims": 1024, "normalize": True,  "metric": "cosine", "doc_prefix": "passage: ", "query_prefix": "query: "},
    HuggingFaceEmbeddingModels.BgeBase          : {"dims": 768,  "normalize": True,  "metric": "cosine", "doc_prefix": "",          "query_prefix": "query: "},
    HuggingFaceEmbeddingModels.BgeLarge         : {"dims": 1024, "normalize": True,  "metric": "cosine", "doc_prefix": "",          "query_prefix": "query: "},
    HuggingFaceEmbeddingModels.NomicEmbedText   : {"dims": 768,"normalize": True,  "metric": "cosine", "doc_prefix": "",            "query_prefix": ""},
}

class _PrefixedEmbeddings(Embeddings):
    def __init__(self, base: Embeddings, doc_prefix: str, query_prefix: str):
        self._base        = base
        self._doc_prefix  = doc_prefix
        self._query_prefix= query_prefix
    def embed_documents(self, texts):
        return self._base.embed_documents([self._doc_prefix + t for t in texts])
    def embed_query(self, text):
        return self._base.embed_query(self._query_prefix + text)

class HuggingFaceAdapter(EmbeddingProtocol):
    Model = HuggingFaceEmbeddingModels
    
    def __init__(self, model_id: Model = HuggingFaceEmbeddingModels.BgeBase):
        cfg                                     = _REGISTRY.get(model_id, {"dims": None, "normalize": True, "metric": "cosine", "doc_prefix": "", "query_prefix": ""})
        self._model_id   : str                  = model_id
        self._provider   : str                  = "huggingface"
        self._dims       : Optional[int]        = cfg["dims"]
        self._normalize  : bool                 = cfg["normalize"]
        self._metric     : str                  = cfg["metric"]
        self._doc_pre    : str                  = cfg["doc_prefix"]
        self._qry_pre    : str                  = cfg["query_prefix"]
        self._client     : Optional[Embeddings] = None
        self._similarity : SimilarityConfig     = SimilarityConfig(metric=self._metric, normalize=self._normalize)

    @property
    def model_id(self) -> str:      return self._model_id
    @property
    def provider(self) -> str:      return self._provider
    @property
    def similarity(self) -> SimilarityConfig: return self._similarity

    def get_client(self) -> Embeddings:
        if self._client is None:
            # choose a concrete device to avoid meta-tensor issues
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._client = HuggingFaceEmbeddings(
                model_name   = self._model_id,
                model_kwargs = {"device": device},                 # <-- add this
                encode_kwargs= {"normalize_embeddings": self._normalize},
            )
            # Wrap with prefixes if needed
            if self._doc_pre or self._qry_pre:
                base = self._client
                self._client = _PrefixedEmbeddings(base, self._doc_pre, self._qry_pre)
        return self._client

    def get_dims(self) -> int:
        if self._dims is None:
            vec        = self.get_client().embed_query("dim_check")
            self._dims = len(vec)
        return self._dims
