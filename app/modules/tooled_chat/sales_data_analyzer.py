from pathlib import Path
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
import pandas as pd


def _here():
    try:
        return Path(__file__).parent
    except NameError:
        return Path.cwd()

class SalesDataAnalyzer:
    def __init__(self, csv_path: str | None = None):
        if csv_path is None:
            csv_path = _here() / "assets" / "sales_data.csv"
        self.df = pd.read_csv(csv_path, parse_dates=["Date"])

    def sales_by_time(self, freq: str = "ME"):
        freq = "YE" if freq == "Y" else freq # Y is deprecated
        return (
            self.df.groupby(pd.Grouper(key="Date", freq=freq))["Sales"]
            .sum()
            .reset_index()
            .rename(columns={"Sales": "Total_Sales"})
        )



    def sales_by_product(self):
        return (
            self.df.groupby("Product")["Sales"]
            .sum().sort_values(ascending=False)
            .reset_index()
            .rename(columns={"Sales": "Total_Sales"})
        )

    def sales_by_region(self):
        return (
            self.df.groupby("Region")["Sales"]
            .sum().sort_values(ascending=False)
            .reset_index()
            .rename(columns={"Sales": "Total_Sales"})
        )

    def _ensure_age_groups(self):
        """Bin ages into <18, 18-25, 25-40, 40-65, 65+"""
        if "Customer_Age_Group" in self.df.columns:
            return
        bins   = [-float("inf"), 18, 25, 40, 65, float("inf")]
        labels = ["< 18", "18-25", "25 - 40", "40-65", "65+"]
        self.df["Customer_Age_Group"] = pd.cut(
            self.df["Customer_Age"], bins=bins, labels=labels, right=False, include_lowest=True
        )

    def customer_segmentation(self, by: str = "Customer_Age_Group"):
        if by == "Customer_Age_Group":
            self._ensure_age_groups()
        return (
            self.df.groupby(by, observed=False)
            .agg(
                Total_Sales=("Sales", "sum"),
                Avg_Sales=("Sales", "mean"),
                Count=("Sales", "count"),
                Avg_Satisfaction=("Customer_Satisfaction", "mean"),
            )
            .reset_index()
            .sort_values("Total_Sales", ascending=False)
        )

    def sales_statistics(self):
        s = self.df["Sales"]
        return {
            "mean": float(s.mean()),
            "median": float(s.median()),
            "std": float(s.std()),
            "min": float(s.min()),
            "max": float(s.max()),
        }

    # ------------------- New: enrichment helpers -------------------

    def enrich_sales_by_time(self, freq: str = "Y") -> pd.DataFrame:
        """
        Returns time-aggregated sales with YoY deltas/percent changes and a qualitative label.
        """
        agg = self.sales_by_time(freq=freq).copy()
        # Normalize period label (year, quarter, month string)
        if freq.upper() == "Y":
            agg["Period_Label"] = agg["Date"].dt.year.astype(int)
        elif freq.upper() == "Q":
            agg["Period_Label"] = agg["Date"].dt.to_period("Q").astype(str)
        elif freq.upper() == "M":
            agg["Period_Label"] = agg["Date"].dt.to_period("M").astype(str)
        else:
            agg["Period_Label"] = agg["Date"].astype(str)

        agg = agg.sort_values("Date").reset_index(drop=True)
        agg["YoY_Change"] = agg["Total_Sales"].diff()
        agg["YoY_Pct"]    = (agg["Total_Sales"].pct_change() * 100.0).round(2)

        # Labeling
        def _label(pct: Optional[float]) -> str:
            if pd.isna(pct):
                return "baseline"
            if pct >= 20:   return "strong growth"
            if pct >= 5:    return "moderate growth"
            if pct > -5:    return "flat"
            if pct > -20:   return "moderate decline"
            return "sharp decline"

        agg["Trend_Label"] = agg["YoY_Pct"].apply(_label)
        return agg

    # ------------------- New: summary generators -------------------

    def summaries(
        self,
        *,
        freq: str = "Y",
        top_n_products: int = 5,
        include_age_gender: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Produce concise, human-readable summary dicts you can index in a vector store.
        Each dict has: { type, scope, text, metadata }
        """
        out: List[Dict[str, Any]] = []

        # 1) Time trend summary
        tdf = self.enrich_sales_by_time(freq=freq)
        for _, r in tdf.iterrows():
            period = r["Period_Label"]
            total  = float(r["Total_Sales"])
            yoy    = None if pd.isna(r["YoY_Pct"]) else float(r["YoY_Pct"])
            label  = r["Trend_Label"]
            # build a readable sentence
            if yoy is None:
                text = f"Gross sales in {period}: {total:,.0f} (baseline period)."
            elif yoy >= 0:
                text = f"Gross sales in {period}: {total:,.0f} — up {yoy:.2f}% vs prior period ({label})."
            else:
                text = f"Gross sales in {period}: {total:,.0f} — down {abs(yoy):.2f}% vs prior period ({label})."

            out.append({
                "type": "time_summary",
                "scope": {"freq": freq, "period": str(period)},
                "text": text,
                "metadata": {
                    "period": str(period),
                    "total_sales": total,
                    "yoy_pct": yoy,
                    "trend_label": label,
                }
            })

        # 2) Product summary (top-N)
        pdf = self.sales_by_product().head(top_n_products)
        if not pdf.empty:
            leader = pdf.iloc[0]
            text = (
                f"Top {top_n_products} products by total sales: " +
                ", ".join(f"{row.Product} ({row.Total_Sales:,.0f})" for _, row in pdf.iterrows()) +
                f". Leader: {leader.Product} with {leader.Total_Sales:,.0f}."
            )
            out.append({
                "type": "product_summary",
                "scope": {"top_n": top_n_products},
                "text": text,
                "metadata": {"items": pdf.to_dict(orient="records")}
            })

        # 3) Region summary
        rdf = self.sales_by_region()
        if not rdf.empty:
            top_r = rdf.iloc[0]
            text = (
                "Regional sales ranking: " +
                ", ".join(f"{row.Region} ({row.Total_Sales:,.0f})" for _, row in rdf.iterrows()) +
                f". Leader: {top_r.Region} with {top_r.Total_Sales:,.0f}."
            )
            out.append({
                "type": "region_summary",
                "scope": {},
                "text": text,
                "metadata": {"items": rdf.to_dict(orient="records")}
            })

        # 4) Segmentation summaries
        seg_age = self.customer_segmentation("Customer_Age_Group")
        if include_age_gender and not seg_age.empty:
            # keep human-friendly order
            order = ["< 18", "18-25", "25 - 40", "40-65", "65+"]
            seg_age["Customer_Age_Group"] = pd.Categorical(seg_age["Customer_Age_Group"], categories=order, ordered=True)
            seg_age = seg_age.sort_values("Customer_Age_Group")
            text = (
                "Sales by age group: " +
                ", ".join(f"{row['Customer_Age_Group']}: {row['Total_Sales']:,.0f}" for _, row in seg_age.iterrows()) +
                "."
            )
            out.append({
                "type": "segment_summary",
                "scope": {"by": "Customer_Age_Group"},
                "text": text,
                "metadata": {"items": seg_age.to_dict(orient="records")}
            })

        seg_gender = self.customer_segmentation("Customer_Gender")
        if include_age_gender and not seg_gender.empty:
            text = (
                "Sales by gender: " +
                ", ".join(f"{row['Customer_Gender']}: {row['Total_Sales']:,.0f}" for _, row in seg_gender.iterrows()) +
                "."
            )
            out.append({
                "type": "segment_summary",
                "scope": {"by": "Customer_Gender"},
                "text": text,
                "metadata": {"items": seg_gender.to_dict(orient="records")}
            })

        # 5) Global statistics
        stats = self.sales_statistics()
        text = (
            "Sales statistics — "
            f"mean: {stats['mean']:,.2f}, median: {stats['median']:,.2f}, "
            f"std: {stats['std']:,.2f}, min: {stats['min']:,.2f}, max: {stats['max']:,.2f}."
        )
        out.append({
            "type": "global_stats",
            "scope": {},
            "text": text,
            "metadata": stats
        })

        return out

    def to_summary_documents(
        self,
        *,
        freq: str = "Y",
        top_n_products: int = 5,
        include_age_gender: bool = True,
        source_tag: str = "sales_summaries"
    ) -> List[Document]:
        """
        Convert `summaries()` into LangChain Documents, suitable for your vector store.
        """
        items = self.summaries(freq=freq, top_n_products=top_n_products, include_age_gender=include_age_gender)
        docs: List[Document] = []
        for it in items:
            docs.append(
                Document(
                    page_content=it["text"],
                    metadata={
                        "source": source_tag,
                        "type": it["type"],
                        **it.get("scope", {}),
                        **({"raw": it["metadata"]} if it.get("metadata") else {}),
                    }
                )
            )
        return docs
