from __future__ import annotations
from typing import Dict, Any, List
import json

from app.modules.tooled_chat.tool_registry import list_tools, run_tool  # registry
from app.modules.tooled_chat.tools import *  # ensure tools register  # noqa: F401

def openai_tools_from_registry() -> List[Dict[str, Any]]:
    # Convert our registry into OpenAI functions schema
    tools = []
    for spec in list_tools():
        props, required = {}, []
        for k, v in (spec.get("params_schema") or {}).items():
            p = {"type": v.get("type", "string")}
            if "enum" in v: p["enum"] = v["enum"]
            if "default" in v: p["default"] = v["default"]
            if "minimum" in v: p["minimum"] = v["minimum"]
            if "maximum" in v: p["maximum"] = v["maximum"]
            props[k] = p
            if v.get("required"):
                required.append(k)
        tools.append({
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": {"type": "object", "properties": props, "required": required},
            }
        })
    return tools

ROUTER_SYSTEM = (
    "You are InsightForge. Choose exactly ONE tool that best answers the user's request. "
    "Return a function call; do not include narrative in the function call. "
    "If the user asks for yearly totals or compares years, call 'sales_by_year'."
)

def build_messages(user_query: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": ROUTER_SYSTEM},
        {"role": "user", "content": user_query},
    ]

def route_and_execute_openai(user_query: str, openai_client, model: str = "gpt-4o-mini", csv_path: str | None = None) -> Dict[str, Any]:
    tools = openai_tools_from_registry()
    messages = build_messages(user_query)

    resp = openai_client.chat.completions.create(
        model=model,
        messages=messages,
        tools=tools,
        tool_choice="required",
        temperature=0,
    )
    msg = resp.choices[0].message
    if not getattr(msg, "tool_calls", None):
        return {"error": "No tool call returned."}
    call = msg.tool_calls[0]
    name = call.function.name
    try:
        args = json.loads(call.function.arguments or "{}")
    except Exception:
        args = {}

    # Run our tool
    result = run_tool(name, args, csv_path=csv_path)

    # Optional: ask the LLM to narrate using only the JSON result
    narr_msgs = [
        {"role": "system", "content": "Write a concise insight using ONLY this JSON; do not invent numbers."},
        {"role": "user", "content": json.dumps(result, ensure_ascii=False)},
    ]
    narr = openai_client.chat.completions.create(model=model, messages=narr_msgs, temperature=0).choices[0].message.content

    return {
        "tool": name,
        "params": args,
        "chart_path": result.get("chart_path"),
        "answer": narr or result.get("answer"),
        "data": result.get("data", {}),
    }
