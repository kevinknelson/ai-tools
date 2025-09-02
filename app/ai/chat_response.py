from dataclasses import dataclass
from typing      import List, Dict, Any, Optional

@dataclass
class ChatResponse:
    def __init__(self, question: str, answer: str, meta: Optional[Dict[str, Any]] = None):
        self.question = question
        self.answer   = answer
        self.meta     = meta or {}

    def format_sources_md(self) -> str:
        sources: List[Dict[str, Any]] = self.meta.get("sources") or []
        if not sources:
            return ""
        lines = ["### Sources"]
        for s in sources:
            src     = s.get("source", "")
            page    = f"(page {s['page']})" if s.get("page") is not None else ""
            snippet = (s.get("snippet") or "").strip().replace("\n", " ")
            lines.append(f"- **{src}** {page} — {snippet}")
        return "\n".join(lines)

    def format_debug_md(self) -> str:
        return (
            f"*chain:* **{self.meta.get('chain_type')}** · "
            f"*k:* **{self.meta.get('k')}** · "
            f"*score_threshold:* **{self.meta.get('score_threshold')}**"
        )
