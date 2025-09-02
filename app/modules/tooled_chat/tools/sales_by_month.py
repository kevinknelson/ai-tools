from __future__ import annotations
from typing import Dict, Any, Optional
from pathlib import Path
import pandas as pd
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

def _run_sales_by_month(params: Dict[str, Any], *, csv_path: Optional[str] = None) -> Dict[str, Any]:
    year = params.get("year")  # optional int

    an = SalesDataAnalyzer(csv_path=csv_path)
    df = an.sales_by_time("ME").copy()  # columns: Date, Total_Sales
    if df.empty:
        return {"tool": "sales_by_month", "answer": "No data.", "chart_path": None, "data": {}}

    if year is not None:
        df = df[df["Date"].dt.year == int(year)]

    if df.empty:
        return {"tool": "sales_by_month", "answer": f"No monthly data for {year}.", "chart_path": None, "data": {}}

    df["Month"] = df["Date"].dt.to_period("M").astype(str)
    df = df[["Month", "Total_Sales"]].reset_index(drop=True)

    # Plot
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(df["Month"], df["Total_Sales"])
    ax.set_title(f"Gross Sales by Month{f' ({year})' if year else ''}")
    ax.set_xlabel("Month")
    ax.set_ylabel("Total Sales")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, alpha=0.3)
    out_path = _out_dir() / f"sales_by_month{'_'+str(year) if year else ''}.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    # Answer
    if year:
        answer = f"Monthly gross sales for {year} generated."
    else:
        answer = "Monthly gross sales across all years generated."

    return {
        "tool": "sales_by_month",
        "answer": answer,
        "chart_path": str(out_path),
        "data": df.to_dict(orient="list"),
    }

register_tool(
    name="sales_by_month",
    description="Compute and chart gross sales by month. Optional param: year.",
    params_schema={
        "year": {"type": "integer"}  # optional
    },
    runner=_run_sales_by_month,
)
