from __future__ import annotations
import requests
import feedparser
from duckduckgo_search import DDGS
from typing import List, Dict, Any

ALLOWLIST = {
    "reuters.com","apnews.com","bbc.com","bbc.co.uk","wsj.com","ft.com","bloomberg.com",
    "theverge.com","techcrunch.com","arstechnica.com","espn.com","theathletic.com","formula1.com"
}
BANLIST = {"sputniknews.com","rt.com","infowars.com"}

def _http_get(url: str, params: dict, timeout: int = 10) -> dict:
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()

def _norm_article(title, url, source, published, description=""):
    return {
        "title": title or "",
        "url": url or "",
        "source": source or "",
        "published": published or "",
        "summary": description or "",
        "score": 0.0
    }

def guardian_search(api_key: str, q: str, section: str | None, page_size: int = 10) -> List[dict]:
    if not api_key:
        return []
    url = "https://content.guardianapis.com/search"
    params = {"q": q or "", "api-key": api_key, "page-size": page_size, "order-by":"newest", "show-fields":"trailText"}
    if section:
        params["section"] = section
    data = _http_get(url, params)
    out = []
    for r in data.get("response", {}).get("results", []):
        fields = r.get("fields",{})
        out.append(_norm_article(r.get("webTitle"), r.get("webUrl"), "The Guardian", r.get("webPublicationDate"), fields.get("trailText","")))
    return out

RSS_BY_CAT = {
    "technology": [
        "https://www.reuters.com/technology/rss",
        "https://feeds.arstechnica.com/arstechnica/technology-lab",
        "https://www.theverge.com/rss/index.xml"
    ],
    "finance": [
        "https://www.reuters.com/finance/rss",
        "https://feeds.a.dj.com/rss/RSSMarketsMain.xml"
    ],
    "sports": [
        "https://www.espn.com/espn/rss/news",
        "https://feeds.bbci.co.uk/sport/rss.xml"
    ]
}

def rss_fetch(categories: list[str], limit: int = 10) -> List[dict]:
    out: List[dict] = []
    for cat in categories:
        for url in RSS_BY_CAT.get(cat, []):
            try:
                feed = feedparser.parse(url)
                for e in feed.entries[:limit]:
                    out.append(_norm_article(e.get("title"), e.get("link"), feed.feed.get("title",""), e.get("published",""), e.get("summary","")))
            except Exception:
                continue
    return out

def ddg_news(q: str, max_results: int = 10) -> List[dict]:
    out: List[dict] = []
    if not q:
        return out
    with DDGS() as ddg:
        for r in ddg.news(keywords=q, max_results=max_results):
            out.append(_norm_article(r.get("title"), r.get("url"), r.get("source"), r.get("date"), r.get("body","")))
    return out
