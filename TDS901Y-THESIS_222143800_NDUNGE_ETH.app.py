import numpy as np
import pandas as pd
import joblib
import streamlit as st

# ---------------------------------------------------
# Load trained model, feature list, and history
# ---------------------------------------------------
@st.cache_resource
def load_items():
    model = joblib.load("production_model.pkl")
    features = joblib.load("production_model_features.pkl")
    history = pd.read_csv("history_for_app.csv")
    history["Date"] = pd.to_datetime(history["Date"])
    history.sort_values("Date", inplace=True)
    history.reset_index(drop=True, inplace=True)
    return model, features, history

model, FEATURES, hist = load_items()

# ---------------------------------------------------
# Page config & custom theme
# ---------------------------------------------------
st.set_page_config(
    page_title="Husab Production Forecaster",
    page_icon=" ",
    layout="wide",
)

# Simple custom styling (dark, Husab-ish yellow accents)
st.markdown(
    """
    <style>
        .main {
            background-color: #020617;
            color: #e5e7eb;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        h1, h2, h3, h4 {
            color: #facc15; /* uranium yellow */
        }
        .kpi-card {
            background: #fed7aa;
            border-radius: 1rem;
            padding: 1.25rem 1.5rem;
            border: 1px solid #f97316;
            box-shadow:  0 8px 18px rgba(249, 115, 22, 0.35);
        }
        .metric-card {
            background: radial-gradient(circle at top left, #1d283a 0, #020617 45%);
            border-radius: 1rem;
            padding: 1.25rem 1.5rem;
            border: 1px solid #1f2937;
        }
        .stButton>button {
            background-color: #facc15 !important;
            color: #0f172a !important;
            border-radius: 999px !important;
            border: none !important;
            padding: 0.5rem 1.75rem !important;
            font-weight: 600 !important;
            box-shadow: 0 8px 20px rgba(250, 204, 21, 0.35);
        }
        .stButton>button:hover {
            background-color: #fef08a !important;
            color: #0f172a !important;
        }
        .small-label {
            font-size: 0.8rem;
            color: #9ca3af;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------
# Sidebar: context & last-day snapshot
# ---------------------------------------------------
last = hist.iloc[-1]
last_date = last["Date"].date()
last_prod = float(last["Total Production (tons)"])

with st.sidebar:
    st.markdown("### Model context")
    st.caption(
        "Original tuned model with lags & 7-day rolling KPIs. "
        "Planners only enter **basic KPIs**; the app computes the rest."
    )

    st.markdown("#### Latest history day")
    st.write(f"**Date:** {last_date}")
    st.write(f"**Actual production:** {last_prod:,.0f} t")

    st.markdown("---")
    st.markdown("#### Input reminder")
    st.write("- HS: Availability, UoA, Total hours, Productivity")
    st.write("- RS: Availability, UoA, Total hours, Productivity")
    st.write("- Truck count (production trucks)")
    st.markdown("---")
    st.caption("Version: internal Husab forecasting prototype")

# ---------------------------------------------------
# Main header
# ---------------------------------------------------
st.markdown("## Husab Production Forecaster")

st.markdown(
    """
    Use this tool during planning or pre-shift meetings to estimate **today's total production**  
    based on expected shovel KPIs and truck allocation.  
    Historical data is used internally to compute lags and 7-day rolling KPIs.
    """
)

# ---------------------------------------------------
# History preview (collapsible)
# ---------------------------------------------------
with st.expander(" View recent history (last 10 days)"):
    st.dataframe(
        hist.tail(10)[
            [
                "Date",
                "HS_Avail_Pct","HS_UoA_Pct","HS_Total_Hours","HS_Prod_tph",
                "RS_Avail_Pct","RS_UoA_Pct","RS_Total_Hours","RS_Prod_tph",
                "Truck_Count","Total Production (tons)",
            ]
        ],
        use_container_width=True,
    )

# ---------------------------------------------------
# Helper for defaults
# ---------------------------------------------------
def default_or(col, fallback):
    try:
        return float(last[col])
    except Exception:
        return fallback

# ---------------------------------------------------
# Inputs: grouped cards for HS, RS, Trucks
# ---------------------------------------------------
st.markdown("### 1. Enter today's expected KPIs")

col_hs, col_rs = st.columns(2)

with col_hs:
    st.markdown("#### Hydraulic Shovel (CAT 6060)")
    with st.container():
        st.markdown('<div class="kpi-card">', unsafe_allow_html=True)

        HS_Avail_Pct = st.number_input(
            "Availability (%)",
            key="hs_avail",
            value=default_or("HS_Avail_Pct", 80.0),
            step=1.0,
            format="%.2f",
        )
        HS_UoA_Pct = st.number_input(
            "Use of Availability (%)",
            key="hs_uoa",
            value=default_or("HS_UoA_Pct", 75.0),
            step=1.0,
            format="%.2f",
        )
        HS_Total_Hours = st.number_input(
            "Total Hours (hr)",
            key="hs_hours",
            value=default_or("HS_Total_Hours", 20.0),
            step=1.0,
            format="%.2f",
        )
        HS_Prod_tph = st.number_input(
            "Productivity (tph)",
            key="hs_prod",
            value=default_or("HS_Prod_tph", 2000.0),
            step=10.0,
            format="%.2f",
        )

        st.markdown("</div>", unsafe_allow_html=True)

with col_rs:
    st.markdown("#### Rope Shovel (CAT 7495)")
    with st.container():
        st.markdown('<div class="kpi-card">', unsafe_allow_html=True)

        RS_Avail_Pct = st.number_input(
            "Availability (%)",
            key="rs_avail",
            value=default_or("RS_Avail_Pct", 85.0),
            step=1.0,
            format="%.2f",
        )
        RS_UoA_Pct = st.number_input(
            "Use of Availability (%)",
            key="rs_uoa",
            value=default_or("RS_UoA_Pct", 80.0),
            step=1.0,
            format="%.2f",
        )
        RS_Total_Hours = st.number_input(
            "Total Hours (hr)",
            key="rs_hours",
            value=default_or("RS_Total_Hours", 22.0),
            step=1.0,
            format="%.2f",
        )
        RS_Prod_tph = st.number_input(
            "Productivity (tph)",
            key="rs_prod",
            value=default_or("RS_Prod_tph", 3500.0),
            step=10.0,
            format="%.2f",
        )

        st.markdown("</div>", unsafe_allow_html=True)

st.markdown("#### Truck allocation")
with st.container():
    st.markdown('<div class="kpi-card">', unsafe_allow_html=True)
    Truck_Count = st.number_input(
        "Production Truck Count (#)",
        key="truck_count",
        value=default_or("Truck_Count", 20.0),
        step=1.0,
        format="%.0f",
    )
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------
# Forecast button + logic
# ---------------------------------------------------
st.markdown("### 2. Forecast")

center_col = st.columns([1, 1, 1])[1]
with center_col:
    clicked = st.button("Forecast today's total production")

if clicked:
    df = hist.copy()

    # Infer today's date as last date + 1 day
    today_date = df["Date"].max() + pd.Timedelta(days=1)

    today_row = {
        "Date": today_date,
        "HS_Avail_Pct": HS_Avail_Pct,
        "HS_UoA_Pct": HS_UoA_Pct,
        "HS_Total_Hours": HS_Total_Hours,
        "HS_Prod_tph": HS_Prod_tph,
        "RS_Avail_Pct": RS_Avail_Pct,
        "RS_UoA_Pct": RS_UoA_Pct,
        "RS_Total_Hours": RS_Total_Hours,
        "RS_Prod_tph": RS_Prod_tph,
        "Truck_Count": Truck_Count,
        "Total Production (tons)": np.nan,
    }

    df = pd.concat([df, pd.DataFrame([today_row])], ignore_index=True)

    # Recreate engineered features exactly as in training
    df["Total_Prod_lag1"] = df["Total Production (tons)"].shift(1)
    df["Total_Prod_lag7"] = df["Total Production (tons)"].shift(7)

    df["HS_Avail_Pct_ma7"] = df["HS_Avail_Pct"].rolling(7).mean()
    df["HS_UoA_Pct_ma7"]   = df["HS_UoA_Pct"].rolling(7).mean()
    df["HS_Prod_tph_ma7"]  = df["HS_Prod_tph"].rolling(7).mean()

    df["RS_Avail_Pct_ma7"] = df["RS_Avail_Pct"].rolling(7).mean()
    df["RS_UoA_Pct_ma7"]   = df["RS_UoA_Pct"].rolling(7).mean()
    df["RS_Prod_tph_ma7"]  = df["RS_Prod_tph"].rolling(7).mean()

    df["Truck_Count_ma7"]  = df["Truck_Count"].rolling(7).mean()

    if len(df) < 8:
        st.error(
            "Not enough history to compute 7-day rolling KPIs. "
            "Ensure history_for_app.csv has at least 7 days."
        )
    else:
        # Extract today's engineered features
        today_feat_row = df.iloc[-1].copy()

        missing_feats = [f for f in FEATURES if f not in df.columns]
        if missing_feats:
            st.error(f"Missing engineered feature columns: {missing_feats}")
        else:
            X_input = np.array([[today_feat_row[f] for f in FEATURES]], dtype=float)

            if np.isnan(X_input).any():
                st.error(
                    "Some engineered features for today are NaN.\n"
                    "This usually means there is not enough history for lag7/ma7."
                )
            else:
                try:
                    y_pred = model.predict(X_input)[0]

                    # ---------------------------------------------------
                    # Pretty result cards
                    # ---------------------------------------------------
                    st.markdown("### 3. Result")

                    col_res1, col_res2, col_res3 = st.columns([1.3, 1, 1])

                    with col_res1:
                        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                        st.markdown("##### Forecasted production")
                        st.markdown(f"<h2>{y_pred:,.0f} t</h2>", unsafe_allow_html=True)
                        st.markdown(
                            f"<p class='small-label'>For {today_date.date()}</p>",
                            unsafe_allow_html=True,
                        )
                        st.markdown("</div>", unsafe_allow_html=True)

                    with col_res2:
                        diff = y_pred - last_prod
                        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                        st.markdown("##### vs last actual day")
                        st.markdown(f"<h3>{diff:+,.0f} t</h3>", unsafe_allow_html=True)
                        st.markdown(
                            f"<p class='small-label'>Last actual: {last_prod:,.0f} t</p>",
                            unsafe_allow_html=True,
                        )
                        st.markdown("</div>", unsafe_allow_html=True)

                    with col_res3:
                        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                        st.markdown("##### Input truck count")
                        st.markdown(f"<h3>{Truck_Count:.0f}</h3>", unsafe_allow_html=True)
                        st.markdown(
                            "<p class='small-label'>Planned production fleet</p>",
                            unsafe_allow_html=True,
                        )
                        st.markdown("</div>", unsafe_allow_html=True)

                    with st.expander("Show engineered feature vector used in prediction"):
                        feat_dict = {f: float(today_feat_row[f]) for f in FEATURES}
                        st.write(feat_dict)

                except Exception as e:
                    st.error(f"Prediction failed: {e}")
