import re
from typing import Literal

NEWS_HINTS = [
    r"\bnews\b", r"latest", r"headlines?", r"update(s)?", r"what('s| is) happening", r"market(s)?", r"scores?"
]
CAT_HINTS = {
    "technology": [r"tech", r"ai", r"software", r"chips?"],
    "finance": [r"finance", r"stocks?", r"markets?", r"fed", r"interest rates?"],
    "sports": [r"sports?", r"nba|nfl|mlb|nhl|premier league", r"scores?", r"standings?"]
}

def route_intent(query: str, force_news: bool, selected_categories: list[str]) -> tuple[Literal["news","qa"], list[str]]:
    q = (query or "").lower().strip()
    if force_news or any(re.search(p, q) for p in NEWS_HINTS):
        cats = set(selected_categories or [])
        for cat, pats in CAT_HINTS.items():
            if any(re.search(p, q) for p in pats):
                cats.add(cat)
        return "news", sorted(cats) or ["technology"]
    return "qa", selected_categories or []
