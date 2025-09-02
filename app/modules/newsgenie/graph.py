from __future__ import annotations
from typing import TypedDict
from langgraph.graph import StateGraph, END
from .router import route_intent
from .config import Settings
from .news_sources import guardian_search, rss_fetch, ddg_news
from .rank import dedupe, score_and_rank
from .llm import LocalModels

class NewsGenieState(TypedDict, total=False):
    query: str
    categories: list[str]
    params: dict
    intent: str | None
    articles: list[dict]
    answer: str
    citations: list[str]
    errors: list[str]

def build_graph(settings: Settings) -> StateGraph:
    graph = StateGraph(NewsGenieState)
    lm = LocalModels(settings.summarizer_model, settings.qa_model)

    def router(state: NewsGenieState) -> NewsGenieState:
        intent, cats = route_intent(state.get("query",""), bool(state.get("intent")=="news"), state.get("categories",[]))
        state["intent"] = intent
        if intent == "news":
            state["categories"] = cats or ["technology"]
        return state

    def news_fetch(state: NewsGenieState) -> NewsGenieState:
        q = state.get("query","")
        cats = state.get("categories",["technology"])
        articles: list[dict] = []
        try:
            if settings.guardian_key:
                section_map = {"technology":"technology","finance":"business","sports":"sport"}
                for c in cats:
                    articles += guardian_search(settings.guardian_key, q or c, section_map.get(c))
        except Exception as ex:
            state.setdefault("errors", []).append(f"Guardian fetch failed: {ex}")
        if not articles:
            try:
                articles = rss_fetch(cats, limit=10)
            except Exception as ex:
                state.setdefault("errors", []).append(f"RSS fetch failed: {ex}")
        if not articles and q:
            try:
                articles = ddg_news(q, max_results=8)
            except Exception as ex:
                state.setdefault("errors", []).append(f"DDG fetch failed: {ex}")
        state["articles"] = articles
        return state

    def news_rank_and_summarize(state: NewsGenieState) -> NewsGenieState:
        arts = dedupe(state.get("articles",[]))
        arts = score_and_rank(arts)[:9]
        summarized = []
        for a in arts[:6]:
            try:
                a["summary"] = lm.summarize(a.get("summary") or a.get("title",""), max_tokens=state.get("params",{}).get("max_tokens",256))
            except Exception as ex:
                state.setdefault("errors", []).append(f"Summarize failed: {ex}")
            summarized.append(a)
        state["articles"] = summarized + arts[6:]
        state["answer"] = f"Here are {len(state['articles'])} curated {', '.join(state.get('categories',[]))} headlines with summaries."
        state["citations"] = [a.get("source","") for a in state["articles"] if a.get("source")]
        return state

    def qa_answer(state: NewsGenieState) -> NewsGenieState:
        q = state.get("query","").strip()
        if not q:
            state["answer"] = "Please enter a question."
            return state
        ctx = ""
        try:
            results = ddg_news(q, max_results=5)
            for r in results:
                ctx += f"- {r.get('title')} ({r.get('url')})\n"
            state["citations"] = [r.get("url","") for r in results]
        except Exception as ex:
            state.setdefault("errors", []).append(f"DDG context failed: {ex}")
        try:
            ans = lm.answer(q, context=ctx, max_tokens=state.get("params",{}).get("max_tokens",256), temperature=float(state.get("params",{}).get("temperature",0.2)))
        except Exception as ex:
            ans = f"I couldn't fully answer due to: {ex}"
            state.setdefault("errors", []).append(f"LLM answer failed: {ex}")
        state["answer"] = ans
        return state

    def format_output(state: NewsGenieState) -> NewsGenieState:
        return state

    graph.add_node("router", router)
    graph.add_node("news_fetch", news_fetch)
    graph.add_node("news_rank_and_summarize", news_rank_and_summarize)
    graph.add_node("qa_answer", qa_answer)
    graph.add_node("format_output", format_output)

    graph.set_entry_point("router")
    graph.add_conditional_edges("router", lambda s: s["intent"], {"news": "news_fetch", "qa": "qa_answer"})
    graph.add_edge("news_fetch", "news_rank_and_summarize")
    graph.add_edge("news_rank_and_summarize", "format_output")
    graph.add_edge("qa_answer", "format_output")
    graph.add_edge("format_output", END)

    return graph
