"""
Review Risk Dashboard (Streamlit)

HOW THIS FILE IS ORGANIZED (edit only the part you need):
  1. CONFIG        titles, text numbers, colors, file names, thresholds
  2. HELPERS       small reusable functions (charts, tables, styling)
  3. DATA          loading and sidebar filters
  4. TABS          one function per tab: render_home, render_overview, ...
  5. TAB REGISTRY  the list of tabs (add, remove, or reorder a tab here)
  6. MAIN          builds the page

TO ADD A NEW TAB: write `def render_mytab(c): ...` in section 4,
then add ("My tab", render_mytab) to TABS in section 5.
`c` holds the data: c.orders (all), c.f (filtered orders), c.items (all items),
c.items_f (filtered items), c.geojson, c.min_orders.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Review Risk Dashboard", page_icon="📦", layout="wide")

# =====================================================================
# 1. CONFIG
# =====================================================================
PROJECT_TITLE = "Predicting E-Commerce Delivery Delays and Customer Satisfaction"
COURSE = "ASDS 5302 Final Project"
TEAM = "Mariah N Cornelio and Landon Nguyen"

FILES = {"orders": "dashboard_orders.csv", "items": "dashboard_items.csv"}
GEO_PATH = Path("brazil_states.geojson")
GEO_KEY = "properties.sigla"          # property in the GeoJSON holding the state code

# Colors
BAD, GOOD, NEUTRAL, ACCENT = "#c0392b", "#2e8b57", "#9aa5b1", "#2f6db5"
PALETTE = [ACCENT, BAD, GOOD, "#e0a030", "#7a5195", NEUTRAL]
MAP_SCALE = "Reds"

# Behavior
MIN_MONTH_ORDERS = 100        # months with fewer orders are left off the month slider
OPEN_STATUSES = ["shipped", "processing", "invoiced", "approved"]
MAX_MAP_POINTS = 30000        # density map sample size, for speed

# Numbers quoted on the Home and Methods pages (update if you rerun the model)
RISK_INFO = {"model": "Random forest", "test_pr_auc": 0.37, "baseline_pr_auc": 0.16}

THEMES = {
    "delivery_delay": "Delivery delay",
    "not_received": "Not received",
    "wrong_item": "Wrong item",
    "damaged_defect": "Damaged / defective",
    "missing_part": "Missing part",
    "seller_service": "Seller service",
}
GEO_METRICS = {                # label -> column built in render_geography
    "Late-delivery rate": "late_rate",
    "Bad-review rate": "bad_rate",
    "Avg delay (days)": "avg_delay",
    "Avg risk percentile": "avg_risk_pct",
}
DRILL_METRICS = {              # label -> (source column, summary column)
    "Bad-review rate": ("bad_review", "bad_review_rate"),
    "Late-delivery rate": ("is_late", "late_rate"),
    "Flagged high-risk share": ("risk_flag", "high_risk_share"),
}

# =====================================================================
# 2. HELPERS
# =====================================================================
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = PALETTE


def apply_style():
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.5rem;}
        .hero {background: linear-gradient(120deg, #1f4e79 0%, #2f6db5 100%);
               padding: 22px 28px; border-radius: 14px; margin-bottom: 14px;}
        .hero h1 {color: #ffffff; font-size: 1.7rem; margin: 0 0 4px 0; padding: 0;}
        .hero p {color: #dce8f5; margin: 0; font-size: 0.95rem;}
        div[data-testid="stMetric"] {background: rgba(47,109,181,0.07);
               border: 1px solid rgba(47,109,181,0.18); border-radius: 12px;
               padding: 12px 14px;}
        div[data-testid="stMetricValue"] {font-size: 1.5rem;}
        button[data-baseweb="tab"] {font-weight: 600;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def show_chart(fig):
    """Display a Plotly figure full-width (works across Streamlit versions)."""
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10))
    try:
        st.plotly_chart(fig, width="stretch")
    except Exception:
        st.plotly_chart(fig, use_container_width=True)


def show_table(df):
    """Display a DataFrame full-width (works across Streamlit versions)."""
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except Exception:
        st.dataframe(df, use_container_width=True, hide_index=True)


def pct_table(df, rate_cols):
    """Turn rate columns (0-1) into percentages with '(%)' in the column name."""
    out = df.copy()
    for col in rate_cols:
        if col in out.columns:
            out[col] = (out[col] * 100).round(1)
    return out.rename(columns={col: f"{col} (%)" for col in rate_cols})


def section(title, caption=None):
    st.subheader(title)
    if caption:
        st.caption(caption)


def need(df, cols, label="this view"):
    """Return True if all columns exist, otherwise show a friendly message."""
    missing = [col for col in cols if col not in df.columns]
    if missing:
        st.info(f"Missing columns for {label}: {missing}")
        return False
    return True


def fmt_pct(x):
    return "n/a" if pd.isna(x) else f"{x:.1%}"


def fmt_num(x, digits=2):
    return "n/a" if pd.isna(x) else f"{x:.{digits}f}"


# =====================================================================
# 3. DATA
# =====================================================================
@st.cache_data(show_spinner="Loading orders...")
def load_orders():
    return pd.read_csv(
        FILES["orders"],
        parse_dates=["order_purchase_timestamp", "purchase_month",
                     "order_delivered_customer_date"])


@st.cache_data(show_spinner="Loading items...")
def load_items():
    cols = ["order_id", "product_id", "product_category_name_english", "seller_id",
            "seller_state", "customer_state", "price", "freight_value"]
    return pd.read_csv(FILES["items"], usecols=cols)


@st.cache_data
def load_geojson():
    return json.loads(GEO_PATH.read_text()) if GEO_PATH.exists() else None


def build_context():
    """Load data, draw the sidebar filters, and return everything the tabs need."""
    orders, items, geojson = load_orders(), load_items(), load_geojson()

    st.sidebar.title("Filters")

    month_counts = orders.groupby("purchase_month").size()
    months = sorted(month_counts[month_counts >= MIN_MONTH_ORDERS].index)
    labels = [m.strftime("%Y-%m") for m in months]
    if len(labels) >= 2:
        lo, hi = st.sidebar.select_slider("Purchase month range", options=labels,
                                          value=(labels[0], labels[-1]))
    else:
        lo, hi = labels[0], labels[-1]

    sel_states = st.sidebar.multiselect(
        "Customer state (empty = all)", sorted(orders["customer_state"].dropna().unique()))
    sel_cats = st.sidebar.multiselect(
        "Product category (empty = all)", sorted(orders["product_category"].dropna().unique()))
    min_orders = st.sidebar.slider(
        "Minimum orders per group", 10, 300, 50, step=10,
        help="Hides small groups so rates aren't misleading.")

    mask = orders["purchase_month"].between(pd.Timestamp(lo + "-01"), pd.Timestamp(hi + "-01"))
    if sel_states:
        mask &= orders["customer_state"].isin(sel_states)
    if sel_cats:
        mask &= orders["product_category"].isin(sel_cats)

    f = orders[mask].copy()
    items_f = items[items["order_id"].isin(f["order_id"])]

    st.sidebar.markdown("---")
    st.sidebar.metric("Orders in view", f"{len(f):,}",
                      f"{len(f) / len(orders):.0%} of all orders", delta_color="off")
    if f.empty:
        st.warning("No orders match the current filters.")
        st.stop()

    return SimpleNamespace(orders=orders, items=items, f=f, items_f=items_f,
                           geojson=geojson, min_orders=min_orders)


# =====================================================================
# 4. TABS
# =====================================================================
def render_home(c):
    orders, items = c.orders, c.items          # whole dataset, ignores the sidebar filters

    k = st.columns(4)
    k[0].metric("Orders", f"{len(orders):,}")
    k[1].metric("Sellers", f"{items['seller_id'].nunique():,}")
    k[2].metric("Product categories", f"{orders['product_category'].nunique():,}")
    k[3].metric("Period", f"{orders['order_purchase_timestamp'].min():%b %Y} to "
                          f"{orders['order_purchase_timestamp'].max():%b %Y}")

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("""
#### The data
**Brazilian E-Commerce Public Dataset by Olist** (Kaggle). Olist is a Brazilian marketplace
that connects small businesses to sales channels. The data holds about 100,000 real,
anonymized orders from 2016 to 2018 across nine linked tables: orders, items, payments,
reviews, customers, sellers, products, zip-code geolocation, and category translations.
After delivery, customers get a survey with a 1-5 star score and an optional comment
(in Portuguese).

We merged the tables into **one row per order** for analysis and modeling, and kept a
**one row per item** table for product and seller drilldowns.
""")
        with st.container(border=True):
            st.markdown("""
#### Why it matters
A review arrives after the damage is done. If a business can see where delays and bad
reviews concentrate, what customers complain about, and which orders look risky *before*
they arrive, it can act earlier: adjust delivery promises, work with weak sellers or
carriers, and contact customers proactively.
""")
    with right:
        with st.container(border=True):
            st.markdown("""
#### The research problem
Late or poor deliveries and other order problems lead to bad reviews, which hurt retention
and seller reputation. We ask:
- What factors contribute most to negative reviews?
- Which product categories and regions have the most delivery problems?
- How can businesses improve delivery estimates and the customer experience?
""")
        with st.container(border=True):
            st.markdown("""
#### What this dashboard does
| Tab | What it shows |
|---|---|
| **Overview** | KPIs, monthly trends, and bad reviews by delivery delay |
| **Geography** | State maps and a risk heatmap |
| **Drilldowns** | Categories, sellers, and products ranked by problem rates |
| **Customer voice** | Complaint themes and sentiment from review text |
| **At-risk orders** | A model-based early-warning ranking |
| **Data & methods** | Definitions, methods, and limitations |
""")

    with st.container(border=True):
        st.markdown("""
#### How it can be used
- **Operations and executive leaders** check Overview and Geography weekly to spot regions
  and categories where delays and bad reviews are rising.
- **Seller and category managers** use Drilldowns to find sellers and product groups to
  review or support.
- **Customer-experience teams** use Customer voice to see what customers complain about.
- **Fulfillment teams** use At-risk orders as a watchlist of open orders that may need
  attention or proactive contact.

Use the **sidebar filters** to focus any tab. Groups below the minimum order count are
hidden, because small groups can look extreme.
""")

    with st.expander("How to read the numbers"):
        st.markdown(f"""
- A **bad review** means 1-2 stars. 3-star reviews stay in the data as their own group.
- **Delivery metrics** use delivered orders only. **Review metrics** use reviewed orders only.
- **Sentiment** covers only reviews with a written comment (about 41% of orders), and bad
  reviews are more likely to include one. It is a text-based negativity score trained on
  star ratings.
- **Risk** comes from a {RISK_INFO['model'].lower()} trained on information known when an order
  is placed and approved. It ranks orders (percentiles, not probabilities). On held-out data
  its PR-AUC was {RISK_INFO['test_pr_auc']:.2f} against {RISK_INFO['baseline_pr_auc']:.2f}
  for random guessing, so it is a triage tool and not a prediction for any single order.
- Outcomes are recorded **per order**, so for multi-item orders the product and seller views
  show items *involved in* late or badly reviewed orders, not which item caused the problem.
- The data covers 2016-2018 and one marketplace, so patterns may not carry over to other
  markets or years.
""")


def render_overview(c):
    f = c.f
    delivered = f[f["order_delivered_customer_date"].notna()]

    k = st.columns(5)
    k[0].metric("Orders", f"{len(f):,}")
    k[1].metric("Avg review score", fmt_num(f["review_score"].mean()))
    k[2].metric("Bad-review rate", fmt_pct(f["bad_review"].mean()))
    k[3].metric("Late-delivery rate", fmt_pct(delivered["is_late"].mean()))
    k[4].metric("Avg delay vs. estimate (days)", fmt_num(delivered["delay_days"].mean(), 1))
    st.caption("Review metrics use reviewed orders only. Delivery metrics use delivered orders only.")

    trend = (f.groupby("purchase_month")
               .agg(orders=("order_id", "count"),
                    bad_rate=("bad_review", "mean"),
                    late_rate=("is_late", "mean"))
               .reset_index())
    trend = trend[trend["orders"] >= c.min_orders]

    if trend.empty:
        st.info("Not enough orders per month for the trend charts. Lower the minimum orders slider.")
    else:
        a, b = st.columns(2)
        with a:
            fig = px.line(trend, x="purchase_month", y=["bad_rate", "late_rate"], markers=True,
                          labels={"value": "rate", "purchase_month": "month", "variable": ""},
                          title="Bad-review rate and late-delivery rate by month")
            fig.update_yaxes(tickformat=".0%")
            show_chart(fig)
        with b:
            show_chart(px.bar(trend, x="purchase_month", y="orders", title="Orders per month"))

    a, b = st.columns(2)
    with a:
        dist = (f["review_score"].dropna().astype(int).value_counts(normalize=True)
                  .sort_index().reset_index())
        dist.columns = ["review_score", "share"]
        fig = px.bar(dist, x="review_score", y="share", text_auto=".1%",
                     title="Review score distribution")
        fig.update_yaxes(tickformat=".0%")
        show_chart(fig)
    with b:
        d = f[f["order_delivered_customer_date"].notna() & f["bad_review"].notna()].copy()
        d["timing"] = pd.cut(
            d["delay_days"], bins=[-np.inf, 0, 3, 7, 14, np.inf],
            labels=["On time or early", "1-3 days late", "4-7 days late",
                    "8-14 days late", "15+ days late"])
        g = (d.groupby("timing", observed=True)
               .agg(orders=("order_id", "count"), bad_rate=("bad_review", "mean"))
               .reset_index())
        fig = px.bar(g, x="timing", y="bad_rate", hover_data=["orders"], text_auto=".0%",
                     title="Bad-review rate by delivery delay")
        fig.update_yaxes(tickformat=".0%")
        fig.update_xaxes(title="")
        show_chart(fig)


def risk_density(pts):
    kwargs = dict(lat="customer_lat", lon="customer_lng", z="risk_percentile", radius=10,
                  zoom=3, center={"lat": -15, "lon": -52}, color_continuous_scale="YlOrRd")
    if hasattr(px, "density_map"):
        return px.density_map(pts, map_style="open-street-map", **kwargs)
    return px.density_mapbox(pts, mapbox_style="open-street-map", **kwargs)


def render_geography(c):
    f = c.f
    section("Where problems concentrate")

    a, b = st.columns(2)
    side = a.radio("Group by", ["Customer state", "Seller state"], horizontal=True)
    metric_label = b.selectbox("Metric", list(GEO_METRICS))
    state_col = "customer_state" if side == "Customer state" else "seller_state"
    metric_col = GEO_METRICS[metric_label]

    geo = (f.groupby(state_col)
             .agg(orders=("order_id", "count"),
                  bad_rate=("bad_review", "mean"),
                  late_rate=("is_late", "mean"),
                  avg_delay=("delay_days", "mean"),
                  avg_risk_pct=("risk_percentile", "mean"))
             .reset_index())
    geo = geo[geo["orders"] >= c.min_orders]

    if c.geojson is None:
        st.error("brazil_states.geojson not found in the project folder.")
    elif geo.empty:
        st.info("No states meet the minimum order count. Lower the slider in the sidebar.")
    else:
        fig = px.choropleth(geo, geojson=c.geojson, locations=state_col,
                            featureidkey=GEO_KEY, color=metric_col,
                            color_continuous_scale=MAP_SCALE,
                            hover_data=["orders", "bad_rate", "late_rate", "avg_delay"],
                            title=f"{metric_label} by {side.lower()} "
                                  f"(states with {c.min_orders}+ orders)")
        fig.update_geos(fitbounds="locations", visible=False)
        show_chart(fig)

    section("Risk hotspots (customer locations)")
    if need(f, ["customer_lat", "customer_lng", "risk_percentile"], "the heatmap"):
        pts = f.dropna(subset=["customer_lat", "customer_lng", "risk_percentile"])
        if len(pts) > MAX_MAP_POINTS:
            pts = pts.sample(MAX_MAP_POINTS, random_state=42)
        show_chart(risk_density(pts))
        st.caption("Locations are zip-prefix averages, not exact addresses. Hotspots show where "
                   "higher-risk orders cluster, not what causes them. The heatmap draws a random "
                   f"sample of up to {MAX_MAP_POINTS:,} orders for speed.")


def summarize(base, key):
    """One row per (group, order) so multi-item orders count once per group."""
    d = base.drop_duplicates([key, "order_id"])
    return (d.groupby(key)
              .agg(orders=("order_id", "nunique"),
                   bad_review_rate=("bad_review", "mean"),
                   late_rate=("is_late", "mean"),
                   high_risk_share=("risk_flag", "mean"))
              .reset_index())


def render_drilldowns(c):
    if not need(c.f, ["bad_review", "is_late", "risk_flag", "risk_percentile"], "drilldowns"):
        return
    section("Product, seller, and category drilldowns",
            "Outcomes are recorded per order, so for multi-item orders these views show products "
            "and sellers involved in late or badly reviewed orders. They don't show which item "
            "caused the problem.")

    base = c.items_f.merge(
        c.f[["order_id", "bad_review", "is_late", "risk_flag", "risk_percentile"]],
        on="order_id", how="left")

    a, b = st.columns([2, 1])
    view = a.radio("View", ["Category x state heatmap", "Sellers", "Products", "Categories"],
                   horizontal=True)
    metric_label = b.selectbox("Metric", list(DRILL_METRICS))
    src_col, sum_col = DRILL_METRICS[metric_label]
    rate_cols = ["bad_review_rate", "late_rate", "high_risk_share"]

    if view == "Category x state heatmap":
        d = base.drop_duplicates(["product_category_name_english", "customer_state", "order_id"])
        top_cats = d["product_category_name_english"].value_counts().head(15).index
        d = d[d["product_category_name_english"].isin(top_cats)]
        pv = (d.groupby(["product_category_name_english", "customer_state"])
                .agg(orders=("order_id", "nunique"), val=(src_col, "mean"))
                .reset_index())
        pv = pv[pv["orders"] >= c.min_orders]
        if pv.empty:
            st.info("No category/state cells meet the minimum order count. Lower the slider.")
        else:
            mat = pv.pivot(index="product_category_name_english", columns="customer_state",
                           values="val")
            fig = px.imshow(mat, color_continuous_scale=MAP_SCALE, aspect="auto",
                            labels={"color": metric_label},
                            title=f"{metric_label} (top 15 categories, cells with "
                                  f"{c.min_orders}+ orders)")
            show_chart(fig)

    elif view == "Sellers":
        t = summarize(base, "seller_id")
        t = t.merge(base.drop_duplicates("seller_id")[["seller_id", "seller_state"]],
                    on="seller_id", how="left")
        t = t[t["orders"] >= c.min_orders].sort_values(sum_col, ascending=False)
        st.write(f"{len(t):,} sellers with {c.min_orders}+ orders, sorted by {metric_label.lower()}")
        show_table(pct_table(t.head(50), rate_cols))

    elif view == "Products":
        t = summarize(base, "product_id")
        cat_map = base.drop_duplicates("product_id")[["product_id", "product_category_name_english"]]
        t = t.merge(cat_map, on="product_id", how="left")
        t = t[t["orders"] >= c.min_orders].sort_values(sum_col, ascending=False)
        st.write(f"{len(t):,} products with {c.min_orders}+ orders, sorted by {metric_label.lower()}")
        show_table(pct_table(t.head(50), rate_cols))

    else:
        t = summarize(base, "product_category_name_english")
        t = t[t["orders"] >= c.min_orders].sort_values(sum_col, ascending=False).head(25)
        if t.empty:
            st.info("No categories meet the minimum order count. Lower the slider.")
        else:
            fig = px.bar(t, x=sum_col, y="product_category_name_english", orientation="h",
                         hover_data=["orders"], title=f"Categories by {metric_label.lower()}")
            fig.update_layout(yaxis={"categoryorder": "total ascending", "title": ""})
            fig.update_xaxes(tickformat=".0%", title="")
            show_chart(fig)
        st.caption("Flagged high-risk share is the share of a group's orders the model flags. "
                   "It reflects what and where a group ships. Actual bad-review and late rates "
                   "are the performance measures.")


def render_voice(c):
    f = c.f
    if not need(f, ["sentiment", "p_negative"] + list(THEMES), "customer voice"):
        return
    section("What customers say")

    s = f.dropna(subset=["sentiment"]).copy()
    st.caption(f"Among reviews with comments: {len(s):,} of {len(f):,} orders "
               f"({len(s) / len(f):.0%}). Bad reviews are more likely to include text. "
               "The score is a text-based negativity score trained on star ratings.")
    if s.empty:
        st.info("No reviews with text in the current selection.")
        return

    s["is_negative"] = (s["sentiment"] == "negative").astype(int)

    a, b = st.columns(2)
    with a:
        mix = (pd.crosstab(s["review_score"].astype(int), s["sentiment"], normalize="index")
                 .reindex(columns=["positive", "neutral", "negative"]).fillna(0)
                 .reset_index().melt(id_vars="review_score", var_name="sentiment",
                                     value_name="share"))
        fig = px.bar(mix, x="review_score", y="share", color="sentiment",
                     color_discrete_map={"positive": GOOD, "neutral": NEUTRAL, "negative": BAD},
                     title="Sentiment mix by star rating")
        fig.update_yaxes(tickformat=".0%")
        show_chart(fig)
    with b:
        bad_text = s[s["review_score"] <= 2]
        if bad_text.empty:
            st.info("No 1-2 star reviews with text in this selection.")
        else:
            th = (bad_text[list(THEMES)].astype(float).mean()
                  .rename(index=THEMES).sort_values().reset_index())
            th.columns = ["theme", "share"]
            fig = px.bar(th, x="share", y="theme", orientation="h",
                         title=f"Complaint themes in 1-2 star reviews (n={len(bad_text):,})")
            fig.update_xaxes(tickformat=".0%", title="")
            fig.update_yaxes(title="")
            show_chart(fig)

    a, b = st.columns(2)
    with a:
        g = (s.groupby("product_category")
               .agg(n=("is_negative", "size"), neg=("is_negative", "mean")).reset_index())
        g = g[g["n"] >= c.min_orders].sort_values("neg", ascending=False).head(15)
        if g.empty:
            st.info("No categories meet the minimum count. Lower the slider.")
        else:
            fig = px.bar(g, x="neg", y="product_category", orientation="h", hover_data=["n"],
                         title="Negative review text by category")
            fig.update_layout(yaxis={"categoryorder": "total ascending", "title": ""})
            fig.update_xaxes(tickformat=".0%", title="")
            show_chart(fig)
    with b:
        timing = np.where(s["order_delivered_customer_date"].isna(), "not delivered",
                          np.where(s["is_late"] == 1, "late", "on time"))
        g = (s.assign(timing=timing).groupby("timing")
               .agg(n=("is_negative", "size"), neg=("is_negative", "mean")).reset_index())
        fig = px.bar(g, x="timing", y="neg", hover_data=["n"],
                     category_orders={"timing": ["on time", "late", "not delivered"]},
                     title="Negative review text by delivery timing")
        fig.update_yaxes(tickformat=".0%", title="")
        fig.update_xaxes(title="")
        show_chart(fig)

    with st.expander("Read example negative reviews"):
        neg = s[s["sentiment"] == "negative"]
        if neg.empty:
            st.write("None in this selection.")
        else:
            ex = (neg[["review_score", "product_category", "customer_state",
                       "review_comment_message"]]
                  .sample(min(10, len(neg)), random_state=1))
            show_table(ex)


def render_risk(c):
    f = c.f
    if not need(f, ["risk_percentile", "bad_review", "order_status"], "the risk tab"):
        return
    section("Early-warning view: orders most likely to get a bad review",
            "The risk model uses only information known when an order is placed and approved "
            "(price, freight, category, locations, distance, estimated delivery window). It ranks "
            "orders and is a triage tool, not a prediction for any single order. Scores are "
            "percentiles, not probabilities.")

    r = f.dropna(subset=["risk_percentile"]).copy()

    rv = r.dropna(subset=["bad_review"]).copy()
    if len(rv) >= 100:
        rv["risk_decile"] = pd.qcut(rv["risk_percentile"], 10, labels=False, duplicates="drop") + 1
        cal = (rv.groupby("risk_decile")
                 .agg(orders=("order_id", "count"), actual_bad_rate=("bad_review", "mean"))
                 .reset_index())
        fig = px.bar(cal, x="risk_decile", y="actual_bad_rate", hover_data=["orders"],
                     text_auto=".1%",
                     title="Actual bad-review rate by risk decile (1 = lowest, 10 = highest)")
        fig.update_yaxes(tickformat=".0%")
        show_chart(fig)
        st.caption("If the model is useful, the bad-review rate should rise from decile 1 to 10.")

    st.markdown("#### Highest-risk orders")
    a, b = st.columns(2)
    status_opts = sorted(r["order_status"].dropna().unique())
    status_pick = a.multiselect("Order status", status_opts,
                                default=[s for s in OPEN_STATUSES if s in status_opts])
    top_n = b.slider("Show top N", 10, 200, 50, step=10)

    t = r[r["order_status"].isin(status_pick)] if status_pick else r
    t = t.sort_values("risk_percentile", ascending=False).head(top_n)
    if t.empty:
        st.info("No orders with the selected statuses in the current filters. "
                "Try adding 'delivered' or widening the month range.")
    else:
        cols = ["order_id", "order_status", "product_category", "customer_state",
                "seller_state", "price_total", "freight_total", "risk_percentile"]
        show_table(t[[x for x in cols if x in t.columns]])


def render_methods(c):
    section("Data and methods")

    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            st.markdown(f"""
#### Data preparation
- Nine Olist tables were merged into **one row per order** (modeling, sentiment, KPIs) and
  **one row per item** (product and seller drilldowns), linked by `order_id`.
- Multi-item orders are summarized with item counts and totals. Payments are summed per order.
- Reviews with more than one row per order keep the most recent.
- Delay = delivered date minus estimated date. Late = delay above 0 days.

#### Risk model
- **Label:** bad review = 1-2 stars. Trained on 1-2 vs. 4-5 star orders, with 3-star and
  unreviewed orders scored but not used for training.
- **Features:** only information known when an order is placed and approved, with no delivery
  outcomes and nothing from the review.
- **Models compared:** majority-class baseline, logistic regression, random forest, gradient
  boosting, and XGBoost, by 5-fold cross-validated PR-AUC. Selected: {RISK_INFO['model'].lower()}.
- **Test PR-AUC:** {RISK_INFO['test_pr_auc']:.2f} (random guess: {RISK_INFO['baseline_pr_auc']:.2f}).
""")
    with b:
        with st.container(border=True):
            st.markdown("""
#### Sentiment analysis
- Reviews with a written comment (Portuguese) were scored with a TF-IDF and logistic
  regression text model trained on star ratings (1-2 negative, 4-5 positive).
- 3-star reviews are scored by the same model and shown as their own group.
- Complaint themes are keyword flags (delay, not received, wrong item, damaged, missing
  part, seller service).

#### Limitations
- Sentiment covers only reviews with comments, and the score is trained on star ratings,
  so it measures complaint language and is not an independent sentiment measure.
- Risk scores rank orders. They are not probabilities, and the model is a modest improvement
  over chance.
- Delivery dates are per order, so item-level views can't say which item was late.
- Some reviews disagree with order status (for example, delivered orders whose review says the
  order never arrived).
- One marketplace, 2016-2018.
""")

    section("Column guide")
    guide = pd.DataFrame([
        ("review_score", "1-5 stars from the customer survey"),
        ("bad_review", "1 if the review is 1-2 stars, otherwise 0 (empty if no review)"),
        ("delay_days", "Delivered date minus estimated date, in days (positive = late)"),
        ("is_late", "1 if delivered after the estimated date"),
        ("delivery_days", "Days from purchase to delivery"),
        ("risk_percentile", "Model rank of the order, 0 to 1 (higher = riskier)"),
        ("risk_flag", "1 if the order is above the model's flagging threshold"),
        ("sentiment", "Negative / neutral / positive review text (reviews with comments only)"),
        ("p_negative", "Text-based negativity score, 0 to 1"),
        ("price_total, freight_total", "Order totals across all items"),
        ("n_items, n_sellers", "Items and distinct sellers in the order"),
        ("customer_state, seller_state", "Brazilian state codes"),
    ], columns=["column", "meaning"])
    show_table(guide)

    with st.expander("Preview the filtered order data (first 200 rows)"):
        cols = ["order_id", "order_status", "purchase_month", "customer_state", "product_category",
                "review_score", "bad_review", "delay_days", "is_late", "sentiment", "risk_percentile"]
        show_table(c.f[[x for x in cols if x in c.f.columns]].head(200))


# =====================================================================
# 5. TAB REGISTRY  (add, remove, or reorder tabs here)
# =====================================================================
TABS = [
    ("Home", render_home),
    ("Overview", render_overview),
    ("Geography", render_geography),
    ("Drilldowns", render_drilldowns),
    ("Customer voice", render_voice),
    ("At-risk orders", render_risk),
    ("Data & methods", render_methods),
]

# =====================================================================
# 6. MAIN
# =====================================================================
def main():
    apply_style()
    c = build_context()

    st.markdown(
        f'<div class="hero"><h1>{PROJECT_TITLE}</h1><p>{COURSE} | {TEAM}</p></div>',
        unsafe_allow_html=True)

    tab_objs = st.tabs([name for name, _ in TABS])
    for tab, (name, render) in zip(tab_objs, TABS):
        with tab:
            try:
                render(c)
            except Exception as e:      # one broken tab shouldn't take down the app
                st.error(f"The '{name}' tab hit an error: {e}")
                st.exception(e)

    st.caption("Data: Olist Brazilian E-Commerce Public Dataset (Kaggle), 2016-2018.")


main()
