from __future__ import annotations
from typing import Callable, Dict, Any, List

# Tool signature: run(params: Dict[str, Any], *, csv_path: str | None) -> Dict[str, Any]
_REGISTRY: Dict[str, Dict[str, Any]] = {}

def register_tool(
    *,
    name: str,
    description: str,
    params_schema: Dict[str, Any],
    runner: Callable[..., Dict[str, Any]],
):
    if name in _REGISTRY:
        raise ValueError(f"Tool already registered: {name}")
    _REGISTRY[name] = {
        "name": name,
        "description": description,
        "params_schema": params_schema,
        "runner": runner,
    }

def list_tools() -> List[Dict[str, Any]]:
    return [
        {"name": t["name"], "description": t["description"], "params_schema": t["params_schema"]}
        for t in _REGISTRY.values()
    ]

def run_tool(name: str, params: Dict[str, Any] | None = None, *, csv_path: str | None = None) -> Dict[str, Any]:
    params = params or {}
    if name not in _REGISTRY:
        return {"error": f"Unknown tool: {name}"}
    return _REGISTRY[name]["runner"](params, csv_path=csv_path)
