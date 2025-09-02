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

def _run_sales_by_demographics(params: Dict[str, Any], *, csv_path: Optional[str] = None) -> Dict[str, Any]:
    an = SalesDataAnalyzer(csv_path=csv_path)

    # Ensure age groups exist
    _ = an.customer_segmentation("Customer_Age_Group")  # ensures the column is created via analyzer helper

    df = (
        an.df.groupby(["Customer_Age_Group", "Customer_Gender"], observed=False)["Sales"]
            .sum()
            .reset_index()
    )
    if df.empty:
        return {"tool": "sales_by_demographics", "answer": "No age/gender data.", "chart_path": None, "data": {}}

    order = ["< 18", "18-25", "25 - 40", "40-65", "65+"]

    df["Customer_Age_Group"] = pd.Categorical(df["Customer_Age_Group"], categories=order, ordered=True)
    df = df.sort_values("Customer_Age_Group")

    pivot = df.pivot(index="Customer_Age_Group", columns="Customer_Gender", values="Sales").fillna(0)

    # Plot stacked bars
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    pivot.plot(kind="bar", stacked=True, ax=ax, color={"Male": "steelblue", "Female": "indianred"})
    ax.set_title("Sales by Age Group (stacked by Gender)")
    ax.set_xlabel("Customer Age Group")
    ax.set_ylabel("Total Sales")
    out_path = _out_dir() / "sales_by_age_gender.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    # Build an answer
    leader_age = pivot.sum(axis=1).idxmax()
    answer    = f"Stacked age-by-gender sales shown. Highest total sales in group '{leader_age}'."

    return {
        "tool": "sales_by_demographics",
        "answer": answer,
        "chart_path": str(out_path),
        "data": pivot.reset_index().to_dict(orient="list"),
    }

register_tool(
    name="sales_by_demographics",
    description="Stacked bar chart of sales by age group split by gender.",
    params_schema={},
    runner=_run_sales_by_demographics,
)
