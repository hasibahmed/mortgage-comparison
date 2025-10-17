from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Iterable, Dict, Any, List, Sequence
from io import BytesIO
import base64

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


# ============================================================
# Financial primitives
# ============================================================

def monthly_rate(apr_percent: float) -> float:
    """
    Convert an annual nominal APR percentage into a monthly decimal rate.

    Example:
        apr_percent = 4.3
        monthly_rate = (4.3 / 100) / 12  ≈ 0.00358333...
    """
    return (apr_percent / 100.0) / 12.0


def amortize(principal: float, apr_percent: float, monthly_payment: float, months: int) -> pd.DataFrame:
    """
    Build a month-by-month amortization schedule over `months`.

    Symbols:
      B_{t-1}  : balance at the start of month t
      r_m      : monthly rate = APR%/12 in decimal
      I_t      : interest for month t
      P_t      : principal repaid in month t
      B_t      : balance at the end of month t

    Per-month calculations:
      r_m     = monthly_rate(apr_percent)
      I_t     = B_{t-1} * r_m
      P_t     = max(monthly_payment - I_t, 0)
      B_t     = B_{t-1} - P_t

    We also store two diagnostics in DataFrame .attrs:
      - "payment_covers_interest": whether the first payment >= first-month interest
      - "first_month_interest":    the numerical value of first-month interest
    """
    r = monthly_rate(apr_percent)
    rows: List[Dict[str, float]] = []
    bal = float(principal)

    first_month_interest = bal * r
    payment_covers_interest = monthly_payment >= first_month_interest

    for m in range(1, months + 1):
        interest = bal * r
        principal_paid = monthly_payment - interest
        # Guardrail: do not allow negative principal (negative amortization)
        if principal_paid < 0:
            principal_paid = 0.0
        new_bal = bal - principal_paid
        # Remove possible tiny float negatives at (near) payoff
        if 0 > new_bal > -1e-6:
            new_bal = 0.0

        rows.append({
            "month": m,
            "payment": monthly_payment,
            "interest": interest,
            "principal": principal_paid,
            "balance": new_bal,
        })
        bal = new_bal

    df = pd.DataFrame(rows)
    df.attrs["payment_covers_interest"] = payment_covers_interest
    df.attrs["first_month_interest"] = first_month_interest
    return df


def summarize_schedule(df: pd.DataFrame) -> Dict[str, float]:
    """
    Aggregate totals over the schedule and return:
      months           : last month index
      total_paid       : sum of all payments
      total_interest   : sum of monthly interest
      total_principal  : sum of monthly principal (equity built)
      ending_balance   : balance at final month
    """
    if df.empty:
        return {"months": 0, "total_paid": 0.0, "total_interest": 0.0, "total_principal": 0.0, "ending_balance": 0.0}
    return {
        "months": int(df["month"].max()),
        "total_paid": float(df["payment"].sum()),
        "total_interest": float(df["interest"].sum()),
        "total_principal": float(df["principal"].sum()),
        "ending_balance": float(df["balance"].iloc[-1]),
    }


def consistency_check(df: pd.DataFrame, initial_principal: float, tol: float = 1e-6) -> Dict[str, Any]:
    """
    Two core accounting identities:

    (1) Global identity across the schedule:
        initial_principal ≈ ending_balance + total_principal

    (2) Row identity each month:
        payment ≈ interest + principal

    We report booleans for both and the maximum absolute row error.
    """
    s = summarize_schedule(df)
    lhs = initial_principal
    rhs = s["ending_balance"] + s["total_principal"]
    identity_ok = abs(lhs - rhs) <= max(abs(lhs), 1.0) * tol

    row_err = (df["payment"] - (df["interest"] + df["principal"])).abs().max() if not df.empty else 0.0
    row_ok = row_err <= 1e-8

    return {
        "identity_ok": bool(identity_ok),
        "row_ok": bool(row_ok),
        "max_row_abs_error": float(row_err),
        "first_month_interest": float(df.attrs.get("first_month_interest", np.nan)),
        "payment_covers_interest": bool(df.attrs.get("payment_covers_interest", True)),
    }


# ============================================================
# Deal evaluation
# ============================================================

@dataclass
class Deal:
    """
    One candidate mortgage deal.

    Fields:
      name            : a label used in tables/plots
      rate            : APR % during the fixed period
      fixed_years     : fixed-rate period length (years)
      monthly_payment : fixed monthly payment during the evaluation horizon
      erc_rate        : flat ERC % of outstanding balance if exiting before the fixed period ends
    """
    name: str
    rate: float
    fixed_years: int
    monthly_payment: float
    erc_rate: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "rate": self.rate,
            "fixed_years": self.fixed_years,
            "monthly_payment": self.monthly_payment,
            "erc_rate": self.erc_rate,
        }


def evaluate_deal(principal: float, apr_percent: float, monthly_payment: float,
                  fixed_years: int, exit_years: Optional[float] = None,
                  erc_rate_percent: float = 0.0) -> Dict[str, Any]:
    """
    Evaluate one deal up to a chosen horizon.

    Horizon in months:
      - If exit_years is provided and > 0, horizon_months = round(exit_years * 12)
      - Otherwise, horizon_months = fixed_years * 12

    Early Repayment Charge (if exiting within fixed term):
      erc_cost = (erc_rate_percent / 100) * ending_balance_at_exit

    Optimization metric we expose:
      net_principal_benefit = total_principal - erc_cost
    """
    if exit_years is not None and exit_years > 0:
        horizon_months = int(round(exit_years * 12))
    else:
        horizon_months = fixed_years * 12

    # Build schedule and totals
    df = amortize(principal, apr_percent, monthly_payment, horizon_months)
    summary = summarize_schedule(df)

    # ERC applied only if exiting inside fixed period
    erc_cost = 0.0
    if exit_years is not None and exit_years < fixed_years:
        erc_cost = (erc_rate_percent / 100.0) * summary["ending_balance"]

    # Equity built net of ERC
    net_principal_benefit = summary["total_principal"] - erc_cost

    return {
        "schedule": df,
        "summary": summary,
        "erc_cost": erc_cost,
        "net_principal_benefit": net_principal_benefit,
        "consistency": consistency_check(df, principal),
        "params": {
            "principal": principal,
            "apr_percent": apr_percent,
            "monthly_payment": monthly_payment,
            "fixed_years": fixed_years,
            "exit_years": exit_years,
            "erc_rate_percent": erc_rate_percent,
        },
    }


def sweep_deals(deals: Iterable[Dict[str, Any]], principal: float,
                monthly_cap: Optional[float] = None, exit_years: Optional[float] = None) -> pd.DataFrame:
    """
    Evaluate a list of deals and return a DataFrame ranked by net_principal_benefit (desc).

    Each input dict must include:
      { name, rate, fixed_years, monthly_payment, erc_rate }
    """
    records: List[Dict[str, Any]] = []
    for d in deals:
        mp = float(d["monthly_payment"])
        if monthly_cap is not None and mp > monthly_cap:
            continue

        res = evaluate_deal(
            principal=principal,
            apr_percent=float(d["rate"]),
            monthly_payment=mp,
            fixed_years=int(d["fixed_years"]),
            exit_years=exit_years,
            erc_rate_percent=float(d.get("erc_rate", 0.0)),
        )

        s = res["summary"]
        chk = res["consistency"]

        records.append({
            "name": d.get("name", f"{d['fixed_years']}y@{d['rate']}%"),
            "fixed_years": int(d["fixed_years"]),
            "rate_%": float(d["rate"]),
            "monthly_payment": mp,
            "months": int(s["months"]),
            "total_paid": float(s["total_paid"]),
            "interest_paid": float(s["total_interest"]),
            "principal_repaid": float(s["total_principal"]),
            "ending_balance": float(s["ending_balance"]),
            "erc_rate_%": float(d.get("erc_rate", 0.0)),
            "erc_cost": float(res["erc_cost"]),
            "net_principal_benefit": float(res["net_principal_benefit"]),
            # Diagnostics
            "calc_ok": bool(chk["identity_ok"] and chk["row_ok"]),
            "payment_covers_interest": bool(chk["payment_covers_interest"]),
            "first_month_interest": float(chk["first_month_interest"]),
        })

    out = pd.DataFrame.from_records(records).sort_values(
        by=["net_principal_benefit", "principal_repaid"], ascending=[False, False]
    ).reset_index(drop=True)

    # Mark the best deal (row 0) with a star for readability in the report table
    if not out.empty:
        out.loc[0, "name"] = f"★ {out.loc[0, 'name']}"

    # ---- Efficiency & equity metrics (NEW) ----
    # equity_ratio: what fraction of payments builds equity
    # effective_cost_ratio: what fraction of payments goes to interest
    # erc_to_equity_ratio: how much ERC eats into the equity built if exiting early
    # net_equity_per_pound: equity net of ERC per £1 paid
    with np.errstate(divide="ignore", invalid="ignore"):
        out["equity_ratio"] = np.where(out["total_paid"] > 0, out["principal_repaid"] / out["total_paid"], np.nan)
        out["effective_cost_ratio"] = np.where(out["total_paid"] > 0, out["interest_paid"] / out["total_paid"], np.nan)
        out["erc_to_equity_ratio"] = np.where(out["principal_repaid"] > 0, out["erc_cost"] / out["principal_repaid"], np.nan)
        out["net_equity_per_pound"] = np.where(out["total_paid"] > 0, out["net_principal_benefit"] / out["total_paid"], np.nan)

    return out


# ============================================================
# Presentation & plotting
# ============================================================

def format_currency(x: float) -> str:
    """Format as GBP (no locale dependency)."""
    return f"£{x:,.0f}"


def _wrap_headers_for_pdf(cols: List[str]) -> List[str]:
    """
    Insert line breaks in long headers so they fit on landscape pages.
    """
    mapping = {
        "rate_%": "rate\n%",
        "monthly_payment": "monthly\npayment",
        "total_paid": "total\npaid",
        "interest_paid": "interest\npaid",
        "principal_repaid": "principal\nrepaid",
        "ending_balance": "ending\nbalance",
        "erc_rate_%": "ERC\nrate %",
        "erc_cost": "ERC\ncost",
        "net_principal_benefit": "net\nprincipal\nbenefit",
        "payment_covers_interest": "payment\ncovers\ninterest",
        "first_month_interest": "first\nmonth\ninterest",
        "equity_ratio": "equity\nratio",
        "effective_cost_ratio": "effective\ncost ratio",
        "erc_to_equity_ratio": "ERC / equity",
        "net_equity_per_pound": "net equity\nper £ paid",
    }
    return [mapping.get(c, c) for c in cols]


def nice_results_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Human-friendly table for display/export:
      - Currency formatting
      - Percentage formatting
      - Sensible column subset & order
    """
    out = df.copy()
    cols = [
        "name","fixed_years","rate_%","monthly_payment","months",
        "total_paid","interest_paid","principal_repaid","ending_balance",
        "erc_rate_%","erc_cost","net_principal_benefit",
        "equity_ratio","effective_cost_ratio","erc_to_equity_ratio","net_equity_per_pound",
        "calc_ok","payment_covers_interest"
    ]
    cols = [c for c in cols if c in out.columns]
    out = out[cols]

    if "rate_%" in out.columns:
        out["rate_%"] = out["rate_%"].map(lambda v: f"{v:.2f}%")
    for c in ["monthly_payment","total_paid","interest_paid","principal_repaid","ending_balance","erc_cost","net_principal_benefit"]:
        if c in out.columns:
            out[c] = out[c].map(format_currency)
    # ratios as percents with 1 decimal place
    for c in ["equity_ratio","effective_cost_ratio","erc_to_equity_ratio","net_equity_per_pound"]:
        if c in out.columns:
            out[c] = out[c].map(lambda v: f"{v*100:.1f}%" if pd.notnull(v) else "")
    if "erc_rate_%" in out.columns:
        out["erc_rate_%" ] = out["erc_rate_%"].map(lambda v: f"{v:.2f}%")
    return out


def _deal_names(df: pd.DataFrame):
    return df["name"].tolist()


def _add_bar_value_labels(ax) -> None:
    """
    Add currency-formatted labels on top of each bar in a bar plot.
    """
    for p in ax.patches:
        height = p.get_height()
        ax.annotate(f"£{height:,.0f}",
                    (p.get_x() + p.get_width() / 2, height),
                    ha='center', va='bottom', fontsize=9, rotation=0, xytext=(0, 2),
                    textcoords='offset points')


# ---- Existing comparison bars ----

def plot_compare_principal(ax, ranked_df: pd.DataFrame, exit_years: Optional[float]) -> None:
    """Bar chart: principal repaid across deals at the chosen horizon."""
    names = _deal_names(ranked_df)
    vals = ranked_df["principal_repaid"].values
    x = np.arange(len(names))
    ax.bar(x, vals)
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.set_ylabel("£")
    ax.set_title(f"Principal repaid (Horizon: {exit_years:g} years)" if exit_years is not None
                 else "Principal repaid (Horizon: each deal's fixed term)")
    _add_bar_value_labels(ax)


def plot_compare_interest(ax, ranked_df: pd.DataFrame, exit_years: Optional[float]) -> None:
    """Bar chart: interest paid across deals at the chosen horizon."""
    names = _deal_names(ranked_df)
    vals = ranked_df["interest_paid"].values
    x = np.arange(len(names))
    ax.bar(x, vals)
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.set_ylabel("£")
    ax.set_title(f"Interest paid (Horizon: {exit_years:g} years)" if exit_years is not None
                 else "Interest paid (Horizon: each deal's fixed term)")
    _add_bar_value_labels(ax)


def plot_compare_net_benefit(ax, ranked_df: pd.DataFrame, exit_years: Optional[float]) -> None:
    """Bar chart: net principal benefit (principal − ERC) across deals."""
    names = _deal_names(ranked_df)
    vals = ranked_df["net_principal_benefit"].values
    x = np.arange(len(names))
    ax.bar(x, vals)
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.set_ylabel("£")
    ax.set_title(f"Net principal benefit (Horizon: {exit_years:g} years)" if exit_years is not None
                 else "Net principal benefit (Horizon: each deal's fixed term)")
    _add_bar_value_labels(ax)


# ---- NEW plots you requested ----

def plot_stack_equity_vs_interest(ax, ranked_df: pd.DataFrame, exit_years: Optional[float]) -> None:
    """
    Stacked bar: interest (bottom) + principal (top) so you see composition of total paid.
    """
    names = _deal_names(ranked_df)
    interest = ranked_df["interest_paid"].values
    principal = ranked_df["principal_repaid"].values
    x = np.arange(len(names))
    ax.bar(x, interest, label="Interest")
    ax.bar(x, principal, bottom=interest, label="Principal")
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.set_ylabel("£")
    ttl = "Equity vs Interest composition"
    if exit_years is not None:
        ttl += f" (Horizon: {exit_years:g} years)"
    ax.set_title(ttl)
    ax.legend()
    # add top-of-stack labels (total)
    for i in range(len(x)):
        total = interest[i] + principal[i]
        ax.annotate(f"£{total:,.0f}", (x[i], total), ha="center", va="bottom", fontsize=9, xytext=(0,2), textcoords="offset points")


def plot_scatter_net_benefit_vs_payment(ax, ranked_df: pd.DataFrame) -> None:
    """
    Scatter: x = monthly_payment, y = net_principal_benefit.
    Highlights efficiency of 'stretching' payment.
    """
    x = ranked_df["monthly_payment"].values
    y = ranked_df["net_principal_benefit"].values
    names = _deal_names(ranked_df)
    ax.scatter(x, y)
    for xi, yi, name in zip(x, y, names):
        ax.annotate(name, (xi, yi), textcoords="offset points", xytext=(5,5), fontsize=8)
    ax.set_xlabel("Monthly payment (£)")
    ax.set_ylabel("Net principal benefit (£)")
    ax.set_title("Net principal benefit vs monthly payment")


def plot_scatter_equity_ratio_vs_erc(ax, ranked_df: pd.DataFrame) -> None:
    """
    Scatter: x = ERC %, y = equity ratio (principal/total).
    Identifies deals that lose more value when exiting early.
    """
    x = ranked_df["erc_rate_%"].values
    y = ranked_df["equity_ratio"].values
    names = _deal_names(ranked_df)
    ax.scatter(x, y)
    for xi, yi, name in zip(x, y, names):
        if pd.notnull(yi):
            ax.annotate(name, (xi, yi), textcoords="offset points", xytext=(5,5), fontsize=8)
    ax.set_xlabel("ERC rate (%)")
    ax.set_ylabel("Equity ratio (principal / total paid)")
    ax.set_title("Equity ratio vs ERC %")
    ax.set_ylim(0, 1)  # ratio bounds


def compute_net_benefit_curve(
    deals: Iterable[Dict[str, Any]],
    principal: float,
    monthly_cap: Optional[float],
    exit_years_list: Sequence[float],
) -> pd.DataFrame:
    """
    Compute net_principal_benefit for each deal across a list of exit horizons.
    Returns long DataFrame with columns: name, exit_years, net_principal_benefit
    """
    rows = []
    for ey in exit_years_list:
        ranked = sweep_deals(deals, principal=principal, monthly_cap=monthly_cap, exit_years=ey)
        for _, r in ranked.iterrows():
            rows.append({"name": r["name"], "exit_years": ey, "net_principal_benefit": r["net_principal_benefit"]})
    return pd.DataFrame(rows)


def plot_net_benefit_over_exit(ax, curve_df: pd.DataFrame) -> None:
    """
    Line chart: net principal benefit vs exit horizon for each deal.
    """
    for name, g in curve_df.groupby("name"):
        g_sorted = g.sort_values("exit_years")
        ax.plot(g_sorted["exit_years"], g_sorted["net_principal_benefit"], label=name)
    ax.set_xlabel("Exit horizon (years)")
    ax.set_ylabel("Net principal benefit (£)")
    ax.set_title("Net principal benefit over exit horizon")
    ax.legend()


def plot_cumulative_principal_over_time(
    ax,
    deals: Iterable[Dict[str, Any]],
    principal: float,
    exit_years: float,
    top_n: int = 5,
) -> None:
    """
    For the top N deals (by net benefit at the exit horizon), plot cumulative principal by month.
    Shows speed of equity buildup.
    """
    ranked = sweep_deals(deals, principal=principal, monthly_cap=None, exit_years=exit_years)
    if ranked.empty:
        ax.set_title("No deals to plot")
        return
    picks = ranked.head(top_n)
    months = int(exit_years * 12)
    for _, row in picks.iterrows():
        # Rebuild schedule to get monthly principal series
        res = evaluate_deal(
            principal=principal,
            apr_percent=float(row["rate_%"]),
            monthly_payment=float(row["monthly_payment"]),
            fixed_years=int(row["fixed_years"]),
            exit_years=exit_years,
            erc_rate_percent=float(row["erc_rate_%"]),
        )
        sched = res["schedule"]
        ax.plot(sched["month"], sched["principal"].cumsum(), label=row["name"])
    ax.set_xlabel("Month")
    ax.set_ylabel("Cumulative principal (£)")
    ax.set_title(f"Cumulative principal over time (top {min(top_n,len(picks))} deals) – Horizon: {exit_years:g} years")
    ax.legend()


# ============================================================
# Helpers for HTML report (figure to base64)
# ============================================================

def _fig_to_base64_png(fig) -> str:
    """
    Serialize a Matplotlib Figure to base64 PNG for embedding into HTML.
    """
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("ascii")
    buf.close()
    return b64


# ============================================================
# PDF report generation (landscape, with plots embedded)
# ============================================================

def generate_report_pdf(deals: Iterable[Dict[str, Any]], principal: float,
                        monthly_cap: Optional[float], exit_years: Optional[float],
                        output_path: str) -> pd.DataFrame:
    """
    Create a **landscape** PDF with:
      1) Ranked table (best deal flagged with ★) + best-deal summary
      2) Principal comparison bars
      3) Interest comparison bars
      4) Net principal benefit bars
      5) Equity vs Interest stacked composition
      6) Net benefit vs monthly payment (scatter)
      7) Equity ratio vs ERC % (scatter)
      8) Net benefit over exit horizon (lines, 2..exit+)
      9) Cumulative principal over time (lines for top-N)
    """
    ranked = sweep_deals(deals=deals, principal=principal, monthly_cap=monthly_cap, exit_years=exit_years)
    pretty = nice_results_table(ranked)
    horizon_text = f"{exit_years:g} years" if exit_years is not None else "each deal's fixed term"

    with PdfPages(output_path) as pdf:
        # Page 1: Table
        fig, ax = plt.subplots(figsize=(11.69, 8.27))  # A4 landscape
        ax.axis("off")
        ax.set_title(f"Mortgage Deals – Ranked\nHorizon: {horizon_text}", pad=16)

        if not ranked.empty:
            best = ranked.iloc[0]
            best_lines = [
                f"Best deal: {best['name']}",
                f"Rate: {best['rate_%']:.2f}%, Fixed: {int(best['fixed_years'])}y, Payment: £{best['monthly_payment']:,.0f}",
                f"Principal repaid: £{best['principal_repaid']:,.0f}, Interest paid: £{best['interest_paid']:,.0f}",
                f"ERC: £{best['erc_cost']:,.0f}, Net principal benefit: £{best['net_principal_benefit']:,.0f}",
                f"Equity ratio: {best.get('equity_ratio', np.nan)*100:.1f}%, Net equity per £: {best.get('net_equity_per_pound', np.nan)*100:.1f}%",
            ]
            ax.text(0.01, 0.93, "\n".join(best_lines), transform=ax.transAxes,
                    fontsize=9, va="top", ha="left", bbox=dict(boxstyle="round", fc="whitesmoke", ec="grey"))

        display = pretty.copy()
        col_labels = _wrap_headers_for_pdf(list(display.columns))
        table = ax.table(cellText=display.values, colLabels=col_labels, loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(7.5)
        table.scale(1.1, 1.25)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Page 2: Principal bars
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        plot_compare_principal(ax, ranked, exit_years)
        fig.tight_layout(); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

        # Page 3: Interest bars
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        plot_compare_interest(ax, ranked, exit_years)
        fig.tight_layout(); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

        # Page 4: Net benefit bars
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        plot_compare_net_benefit(ax, ranked, exit_years)
        fig.tight_layout(); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

        # Page 5: Stacked equity vs interest
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        plot_stack_equity_vs_interest(ax, ranked, exit_years)
        fig.tight_layout(); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

        # Page 6: Scatter net benefit vs payment
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        plot_scatter_net_benefit_vs_payment(ax, ranked)
        fig.tight_layout(); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

        # Page 7: Scatter equity ratio vs ERC %
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        plot_scatter_equity_ratio_vs_erc(ax, ranked)
        fig.tight_layout(); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

        # Page 8: Net benefit over exit horizon (lines)
        if exit_years is not None and exit_years >= 2:
            xs = np.linspace(2, max(exit_years, 2), num=int((max(exit_years, 2)-2)*2)+1)  # every ~0.5y up to exit_years
            curve = compute_net_benefit_curve(deals, principal=principal, monthly_cap=monthly_cap, exit_years_list=xs)
            fig, ax = plt.subplots(figsize=(11.69, 8.27))
            plot_net_benefit_over_exit(ax, curve)
            fig.tight_layout(); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

        # Page 9: Cumulative principal over time (top-N)
        if exit_years is not None:
            fig, ax = plt.subplots(figsize=(11.69, 8.27))
            plot_cumulative_principal_over_time(ax, deals, principal=principal, exit_years=exit_years, top_n=5)
            fig.tight_layout(); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

    return ranked


# ============================================================
# Minimal single-file HTML report (table + all plots)
# ============================================================

def generate_report_html(deals: Iterable[Dict[str, Any]], principal: float,
                         monthly_cap: Optional[float], exit_years: Optional[float],
                         output_path: str) -> pd.DataFrame:
    """
    Produce a minimal standalone HTML file that includes:
      - A formatted ranked table (same as the PDF)
      - All requested plots embedded as base64 PNGs
    """
    ranked = sweep_deals(deals=deals, principal=principal, monthly_cap=monthly_cap, exit_years=exit_years)
    pretty = nice_results_table(ranked)
    horizon_text = f"{exit_years:g} years" if exit_years is not None else "each deal's fixed term"

    figs_b64 = []

    def _cap(fig):
        figs_b64.append(_fig_to_base64_png(fig))
        plt.close(fig)

    # Build each figure and capture
    # Bars
    fig, ax = plt.subplots(figsize=(10, 5)); plot_compare_principal(ax, ranked, exit_years); fig.tight_layout(); _cap(fig)
    fig, ax = plt.subplots(figsize=(10, 5)); plot_compare_interest(ax, ranked, exit_years); fig.tight_layout(); _cap(fig)
    fig, ax = plt.subplots(figsize=(10, 5)); plot_compare_net_benefit(ax, ranked, exit_years); fig.tight_layout(); _cap(fig)
    fig, ax = plt.subplots(figsize=(10, 5)); plot_stack_equity_vs_interest(ax, ranked, exit_years); fig.tight_layout(); _cap(fig)
    # Scatters
    fig, ax = plt.subplots(figsize=(10, 5)); plot_scatter_net_benefit_vs_payment(ax, ranked); fig.tight_layout(); _cap(fig)
    fig, ax = plt.subplots(figsize=(10, 5)); plot_scatter_equity_ratio_vs_erc(ax, ranked); fig.tight_layout(); _cap(fig)
    # Lines
    if exit_years is not None and exit_years >= 2:
        xs = np.linspace(2, max(exit_years, 2), num=int((max(exit_years, 2)-2)*2)+1)
        curve = compute_net_benefit_curve(deals, principal=principal, monthly_cap=monthly_cap, exit_years_list=xs)
        fig, ax = plt.subplots(figsize=(10, 5)); plot_net_benefit_over_exit(ax, curve); fig.tight_layout(); _cap(fig)
    if exit_years is not None:
        fig, ax = plt.subplots(figsize=(10, 5)); plot_cumulative_principal_over_time(ax, deals, principal=principal, exit_years=exit_years, top_n=5); fig.tight_layout(); _cap(fig)

   
    html = [
      "<!doctype html><html><head><meta charset='utf-8'><title>Mortgage Report</title>",
      "<style>body{font-family:Arial,Helvetica,sans-serif;margin:20px;}h1,h2{margin:0.2em 0;}table{border-collapse:collapse;width:100%;}"
      "th,td{border:1px solid #ddd;padding:6px;text-align:center;font-size:12px;}th{background:#f6f6f6;}"
      ".imgwrap{margin:18px 0;text-align:center;}</style></head><body>",
      f"<h1>Mortgage Deals – Ranked</h1><p>Horizon: <b>{horizon_text}</b></p>",
      "<h2>Metric definitions</h2>",
      "<table>",
      "<caption>Mortgage Metrics Summary</caption>",
      "<thead><tr><th scope='col'>Metric</th><th scope='col'>Formula</th><th scope='col'>Meaning</th></tr></thead>",
      "<tbody>",
      "<tr><td>Equity ratio</td><td><code>(principal_repaid / total_paid)</code></td><td>Measures what % of your payments builds equity vs interest. Higher = better.</td></tr>",
      "<tr><td>Effective cost ratio</td><td><code>(interest_paid / total_paid)</code></td><td>Complementary to equity ratio — shows how much goes to the bank.</td></tr>",
      "<tr><td>Outstanding balance (after horizon)</td><td><em>n/a</em></td><td>Lower balance → more flexibility (e.g., remortgaging or selling).</td></tr>",
      "<tr><td>ERC as % of equity built</td><td><code>(erc_cost / principal_repaid)</code></td><td>Shows how much ERC eats away your gains if exiting early.</td></tr>",
      "<tr><td>Net equity gain per £1</td><td><code>(principal_repaid - erc_cost) / total_paid</code></td><td>Unified measure of “bang for the buck”.</td></tr>",
      "</tbody>",
      "</table>",
      "</body></html>"
  ]

 

    if not ranked.empty:
        best = ranked.iloc[0]
        html.append(
            "<div style='padding:10px;border:1px solid #ddd;background:#fcfcfc;margin:12px 0;'>"
            f"<b>Best deal:</b> {best['name']} &nbsp; | &nbsp; "
            f"Rate: {best['rate_%']:.2f}% &nbsp; | &nbsp; Fixed: {int(best['fixed_years'])}y &nbsp; | &nbsp; "
            f"Payment: £{best['monthly_payment']:,.0f} &nbsp; | &nbsp; "
            f"Principal repaid: £{best['principal_repaid']:,.0f} &nbsp; | &nbsp; "
            f"Interest paid: £{best['interest_paid']:,.0f} &nbsp; | &nbsp; "
            f"ERC: £{best['erc_cost']:,.0f} &nbsp; | &nbsp; "
            f"Net benefit: £{best['net_principal_benefit']:,.0f} &nbsp; | &nbsp; "
            f"Equity ratio: {best.get('equity_ratio', np.nan)*100:.1f}%"
            "</div>"
        )

    html.append(pretty.to_html(index=False))

    section_titles = [
        "Principal repaid (bars)",
        "Interest paid (bars)",
        "Net principal benefit (bars)",
        "Equity vs Interest (stacked bars)",
        "Net principal benefit vs monthly payment (scatter)",
        "Equity ratio vs ERC % (scatter)",
        "Net principal benefit over exit horizon (lines)",
        "Cumulative principal over time (lines)",
    ]
    for title, b64 in zip(section_titles, figs_b64):
        html.append(f"<h2>{title}</h2><div class='imgwrap'><img alt='{title}' src='data:image/png;base64,{b64}'/></div>")

    html.append("</body></html>")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(html))

    return ranked
