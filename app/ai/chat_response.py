from dataclasses import dataclass
from typing      import Optional, Dict, Any

@dataclass
class ChatResponse:
    question : str
    answer   : str
    meta     : Optional[Dict[str, Any]] = None
