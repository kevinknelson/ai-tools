from __future__ import annotations
from typing import Dict, Any, Optional
from pathlib import Path
import matplotlib.pyplot as plt

from app.modules.tooled_chat.sales_data_analyzer import SalesDataAnalyzer
from app.modules.tooled_chat.tool_registry import register_tool

def _out_dir() -> Path:
    try:
        here = Path(__file__).parent
    except NameError:
        here = Path.cwd()
    out = here.parent / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out

def _run_top_products(params: Dict[str, Any], *, csv_path: Optional[str] = None) -> Dict[str, Any]:
    top_n = int(params.get("top_n", 10))

    an = SalesDataAnalyzer(csv_path=csv_path)
    df = an.sales_by_product().head(top_n)
    if df.empty:
        return {"tool": "top_products", "answer": "No product data.", "chart_path": None, "data": {}}

    # Plot
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(df["Product"], df["Total_Sales"])
    ax.set_title(f"Top {top_n} Products by Sales")
    ax.set_xlabel("Product")
    ax.set_ylabel("Total Sales")
    ax.tick_params(axis="x", rotation=45)
    out_path = _out_dir() / f"top_{top_n}_products.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    leader = df.iloc[0]
    answer = f"Top {top_n} products shown. Leader: {leader['Product']} ({leader['Total_Sales']:,.0f})."

    return {
        "tool": "top_products",
        "answer": answer,
        "chart_path": str(out_path),
        "data": df.to_dict(orient="list"),
    }

register_tool(
    name="top_products",
    description="Bar chart of top-N products by total sales.",
    params_schema={
        "top_n": {"type": "integer", "default": 10, "minimum": 1, "maximum": 100}
    },
    runner=_run_top_products,
)
