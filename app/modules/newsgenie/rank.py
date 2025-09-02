import tldextract
from typing import List, Dict, Any
from difflib import SequenceMatcher

TRUST = {
    "reuters.com": 1.0, "apnews.com": 1.0, "bbc.com": 0.95, "bbc.co.uk": 0.95, "wsj.com": 0.95, "ft.com": 0.95,
    "bloomberg.com": 0.95, "theverge.com": 0.75, "techcrunch.com": 0.75, "arstechnica.com": 0.85,
    "espn.com": 0.85, "theathletic.com": 0.85, "formula1.com": 0.80, "theguardian.com": 0.85
}

def _domain(url: str) -> str:
    if not url: return ""
    ext = tldextract.extract(url)
    return ".".join([p for p in [ext.domain, ext.suffix] if p])

def _recency_bonus(published: str) -> float:
    return 0.1

def dedupe(articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    seen = []
    for a in articles:
        dup = False
        for b in seen:
            if SequenceMatcher(None, a.get("title",""), b.get("title","")).ratio() > 0.9:
                dup = True
                break
        if not dup:
            out.append(a)
            seen.append(a)
    return out

def score_and_rank(articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    for a in articles:
        dom = _domain(a.get("url",""))
        trust = TRUST.get(dom, 0.6)
        a["score"] = trust + _recency_bonus(a.get("published",""))
    out = sorted(articles, key=lambda x: x.get("score",0), reverse=True)
    return out
