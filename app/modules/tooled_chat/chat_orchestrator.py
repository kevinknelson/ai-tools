# app/modules/tooled_chat/chat_orchestrator.py
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Callable

from app.modules.tooled_chat.services import get_chat_service, get_embedding_service
from app.modules.tooled_chat.tool_registry import list_tools, run_tool


# ---------- Tool registry to OpenAI-schema ----------
def _openai_tools_from_registry() -> List[Dict[str, Any]]:
    tools: List[Dict[str, Any]] = []
    for spec in list_tools():
        params = spec.get("params_schema") or {}
        props, required = {}, []
        for k, v in params.items():
            p = {"type": v.get("type", "string")}
            if "enum" in v:     p["enum"] = v["enum"]
            if "default" in v:  p["default"] = v["default"]
            if "minimum" in v:  p["minimum"] = v["minimum"]
            if "maximum" in v:  p["maximum"] = v["maximum"]
            if v.get("required"): required.append(k)
            props[k] = p

        tools.append({
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": required
                },
            }
        })
    return tools


# ---------- Retrieval ----------
def _retrieve_context(query: str, *, k: int = 4) -> List[Dict[str, Any]]:
    emb = get_embedding_service()
    vs = emb.get_vectorstore()
    hits = vs.similarity_search(query, k=k)
    return [{"text": h.page_content, "metadata": h.metadata} for h in hits]


def _format_ctx_for_prompt(ctx: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for i, h in enumerate(ctx, 1):
        meta = h.get("metadata") or {}
        parts.append(f"[{i}] {h['text']}\n(meta: {json.dumps(meta, ensure_ascii=False)})")
    return "\n\n".join(parts)


# ---------- Adaptor helpers ----------
def _call_method(obj: Any, snake: str, camel: str) -> Optional[Callable]:
    return getattr(obj, snake, None) or getattr(obj, camel, None)

def _maybe_set_system(chat: Any, system_prompt: str) -> None:
    setter = _call_method(chat, "set_system_prompt", "setSystemPrompt")
    if setter: setter(system_prompt)

def _maybe_set_tools(chat: Any, tools: Optional[List[Dict[str, Any]]], tool_choice: str = "auto") -> None:
    setter = _call_method(chat, "set_tools", "setTools")
    if setter: setter(tools, tool_choice=tool_choice)


# ---------- Tool-call parsing ----------
def _parse_tool_call(answer: str) -> Optional[Dict[str, Any]]:
    if not answer: return None
    text = answer.strip()
    if not text.startswith("TOOL_CALL:"):
        return None
    try:
        payload = text.split("TOOL_CALL:", 1)[1].strip()
        obj = json.loads(payload)
        name = obj.get("name")
        args = obj.get("arguments") or {}
        if not isinstance(args, dict):
            try: args = json.loads(args)
            except Exception: args = {}
        return {"name": name, "arguments": args}
    except Exception:
        return None


# ---------- NEW: Manual/heuristic triggers ----------
_TOOL_PREFIX = re.compile(r'^\s*tool\s*:\s*([a-zA-Z0-9_\-]+)\s*(\{.*\})?\s*$', re.IGNORECASE)

def _manual_tool_override(query: str) -> Optional[Dict[str, Any]]:
    """
    Allow explicit tool trigger: 
      'tool:sales_by_year {"year": 2026}'
      'tool:top_products'
    """
    m = _TOOL_PREFIX.match(query)
    if not m: return None
    name = m.group(1)
    args_str = m.group(2)
    args = {}
    if args_str:
        try: args = json.loads(args_str)
        except Exception: args = {}
    return {"name": name, "arguments": args}

def _heuristic_tool_guess(query: str) -> Optional[Dict[str, Any]]:
    """
    Simple keyword mapping to nudge a tool even if the model doesn't.
    You can extend this as you add tools/params.
    """
    q = query.lower()
    # year chart
    if any(w in q for w in ["yearly", "by year", "annual"]) or ("year" in q and "month" not in q):
        return {"name": "sales_by_year", "arguments": {}}
    # month
    if "by month" in q or "monthly" in q:
        # Try to extract a year like 2026
        m = re.search(r"(20\d{2})", q)
        args = {"year": int(m.group(1))} if m else {}
        return {"name": "sales_by_month", "arguments": args}
    # top products
    if "top" in q and "product" in q:
        m = re.search(r"top\s+(\d+)", q)
        n = int(m.group(1)) if m else 5
        return {"name": "top_products", "arguments": {"top_n": n}}
    # region
    if "by region" in q or "regional" in q:
        return {"name": "sales_by_region", "arguments": {}}
    # demographics
    if any(w in q for w in ["age", "gender", "demographic"]):
        return {"name": "sales_by_demographics", "arguments": {}}
    return None


# ---------- Few-shot examples to teach TOOL_CALL ----------
TOOL_FEWSHOT = """
EXAMPLES (follow this pattern exactly when a tool would answer better):

User: Show yearly sales.
Assistant:
TOOL_CALL: {"name": "sales_by_year", "arguments": {}}

User: What were the top 5 products?
Assistant:
TOOL_CALL: {"name": "top_products", "arguments": {"top_n": 5}}

User: Plot monthly sales for 2026.
Assistant:
TOOL_CALL: {"name": "sales_by_month", "arguments": {"year": 2026}}
""".strip()


# ---------- Main entry ----------
def answer_with_tools(
    user_query: str,
    *,
    csv_path: Optional[str] = None,
    k_ctx: int = 4,
    model: Optional[str] = None,
) -> Dict[str, Any]:

    chat = get_chat_service()
    tools = _openai_tools_from_registry()
    _maybe_set_tools(chat, tools, tool_choice="auto")

    # 0) Manual override (explicit tool:) — guarantees a chart
    override = _manual_tool_override(user_query)
    if override:
        tool_result = run_tool(override["name"], override["arguments"], csv_path=csv_path)
        # Narrate without tools to avoid recursion
        _maybe_set_tools(chat, None, tool_choice="none")
        _maybe_set_system(chat, "Summarize the JSON tool_result and context. No invented numbers.")
        narr_user = json.dumps({"tool_result": tool_result, "context": []}, ensure_ascii=False)
        narration = chat.ask(narr_user).answer or tool_result.get("answer", "")
        return {
            "answer": narration,
            "chart_path": tool_result.get("chart_path"),
            "tool_used": override["name"],
            "data": tool_result.get("data"),
            "context_used": [],
        }

    # 1) Retrieval
    ctx = _retrieve_context(user_query, k=k_ctx)
    ctx_text = _format_ctx_for_prompt(ctx)

    # 2) Primed system prompt with few-shot examples to encourage tool calls
    system = (
        "You are InsightForge, a BI assistant.\n"
        "Use the provided CONTEXT for facts.\n"
        "If a chart/tool would answer better, emit exactly one tool request using the protocol:\n"
        'TOOL_CALL: {"name": "<tool_name>", "arguments": { ... }}\n'
        "Otherwise, answer concisely in natural language.\n"
        "Never invent numbers—use tool outputs or quoted context only.\n\n"
        f"{TOOL_FEWSHOT}"
    )
    _maybe_set_system(chat, system)

    user = f"QUESTION:\n{user_query}\n\nCONTEXT:\n{ctx_text}"

    # 3) First pass — see if model requests a tool
    resp = chat.ask(user)  # ChatResponse
    first_answer = resp.answer or ""
    tool_req = _parse_tool_call(first_answer)

    # 3a) Heuristic fallback: if no tool requested but the query looks like a chart request
    if not tool_req:
        guess = _heuristic_tool_guess(user_query)
        if guess:
            tool_req = guess

    if tool_req and tool_req.get("name"):
        tool_name = tool_req["name"]
        args = tool_req.get("arguments") or {}
        tool_result = run_tool(tool_name, args, csv_path=csv_path)

        # Narration pass — disable tools
        _maybe_set_tools(chat, None, tool_choice="none")
        narr_system = (
            "Write a concise business insight.\n"
            "Use ONLY the JSON provided and/or the quoted context. Do not invent numbers."
        )
        _maybe_set_system(chat, narr_system)
        narr_user = json.dumps({"tool_result": tool_result, "context": ctx}, ensure_ascii=False)
        narration = chat.ask(narr_user).answer or tool_result.get("answer", "")

        return {
            "answer": narration,
            "chart_path": tool_result.get("chart_path"),
            "tool_used": tool_name,
            "data": tool_result.get("data"),
            "context_used": ctx,
        }

    # 4) No tool requested → return the contextual answer
    return {
        "answer": first_answer or "I couldn't find an answer in the current context.",
        "chart_path": None,
        "tool_used": None,
        "data": None,
        "context_used": ctx,
    }
