# app/ai/index_meta.py
from dataclasses import dataclass, asdict
from typing      import Optional, Literal, Dict, Any
from datetime    import datetime
import json, os

Metric = Literal["cosine", "ip", "l2"]

@dataclass
class SimilarityConfig:
    metric    : Metric
    normalize : bool

@dataclass
class IndexMetadata:
    store              : str
    embedding_model_id : str
    provider           : str
    dims               : int
    metric             : Metric
    normalized         : bool
    created_at         : str
    extra              : Dict[str, Any]

class IndexCompatibilityError(RuntimeError): ...
