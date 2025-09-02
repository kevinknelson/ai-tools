from __future__ import annotations
from typing import Dict, Any
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from app.modules.tooled_chat.sales_data_analyzer import SalesDataAnalyzer
from app.modules.tooled_chat.tool_registry import register_tool

# Helper: output folder next to analyzer assets
def _out_dir() -> Path:
    try:
        here = Path(__file__).parent
    except NameError:
        here = Path.cwd()
    out = here.parent / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out

def _run_sales_by_year(params: Dict[str, Any], *, csv_path: str | None = None) -> Dict[str, Any]:
    """
    Computes yearly gross sales, YoY deltas, saves a line chart, and returns a compact JSON.
    params: currently unused (kept for future: start_year, end_year)
    """
    an = SalesDataAnalyzer(csv_path=csv_path)

    # Get totals by year
    df = an.sales_by_time("YE").copy()  # columns: Date (period start), Total_Sales
    if df.empty:
        return {"tool": "sales_by_year", "answer": "No data.", "chart_path": None, "data": {}}

    # Normalize for readability
    df["Year"] = df["Date"].dt.year.astype(int)
    df = df[["Year", "Total_Sales"]].sort_values("Year").reset_index(drop=True)

    # YoY stats for narrative (tool does math so LLM doesn't have to)
    df["YoY_Change"] = df["Total_Sales"].diff()
    df["YoY_Pct"] = (df["Total_Sales"].pct_change() * 100.0).round(2)

    # Plot
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df["Year"], df["Total_Sales"])
    ax.set_title("Gross Sales by Year")
    ax.set_xlabel("Year")
    ax.set_ylabel("Total Sales")
    ax.grid(True, alpha=0.3)
    out_path = _out_dir() / "sales_by_year.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    # Build a compact JSON payload
    data = df.to_dict(orient="list")
    
    latest_row = df.iloc[-1]
    yr = int(latest_row["Year"])  # avoid 2028.0
    if pd.isna(latest_row["YoY_Pct"]):
        answer = f"Gross sales in {yr}: {latest_row['Total_Sales']:,.0f}."
    else:
        delta = latest_row["YoY_Pct"]
        direction = "up" if delta >= 0 else "down"
        answer = (
            f"Gross sales in {yr}: {latest_row['Total_Sales']:,.0f} — "
            f"{direction} {abs(delta):.2f}% vs prior year."
        )


    return {
        "tool": "sales_by_year",
        "answer": answer,
        "chart_path": str(out_path),
        "data": data,  # { "Year": [...], "Total_Sales": [...], "YoY_Change": [...], "YoY_Pct": [...] }
    }

# Register the tool with a simple, future-proof schema
register_tool(
    name="sales_by_year",
    description="Compute and chart gross sales by calendar year, including YoY deltas.",
    params_schema={
        # add optional filters later (start_year, end_year)
    },
    runner=_run_sales_by_year,
)
