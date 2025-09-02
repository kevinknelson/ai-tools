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

def _run_sales_by_region(params: Dict[str, Any], *, csv_path: Optional[str] = None) -> Dict[str, Any]:
    an = SalesDataAnalyzer(csv_path=csv_path)
    df = an.sales_by_region()
    if df.empty:
        return {"tool": "sales_by_region", "answer": "No regional data.", "chart_path": None, "data": {}}

    # Plot
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.bar(df["Region"], df["Total_Sales"])
    ax.set_title("Sales by Region")
    ax.set_xlabel("Region")
    ax.set_ylabel("Total Sales")
    out_path = _out_dir() / "sales_by_region.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    leader = df.iloc[0]
    answer = f"Regional totals shown. Leader: {leader['Region']} ({leader['Total_Sales']:,.0f})."

    return {
        "tool": "sales_by_region",
        "answer": answer,
        "chart_path": str(out_path),
        "data": df.to_dict(orient="list"),
    }

register_tool(
    name="sales_by_region",
    description="Bar chart of total sales by region.",
    params_schema={},
    runner=_run_sales_by_region,
)
