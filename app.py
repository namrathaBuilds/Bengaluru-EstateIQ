import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Bengaluru EstateIQ", page_icon="🏡", layout="wide")
BASE = Path(__file__).resolve().parent
from huggingface_hub import hf_hub_download

@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id="namrathabuilds/BengaluruEstateIQ",
        filename="bengaluru_house_price_model.pkl"
    )
    return joblib.load(model_path)
@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    required = {"location", "total_sqft", "bath", "bhk", "price"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    return data

try:
    model = load_model()
    df = load_data()
except Exception as exc:
    st.error("Could not load the model or CSV. Keep both files beside app.py.")
    st.exception(exc)
    st.stop()

st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem;}
.hero {padding: 1.5rem 1.7rem; border-radius: 18px;
background: linear-gradient(120deg,#102a43,#176b87); color: white; margin-bottom: 1rem;}
.hero h1 {color:white; margin-bottom:.25rem;}
.hero p {color:#e6f4f7; margin:0;}
div[data-testid="stMetric"] {background:#f5f8fc; border:1px solid #e5eaf1;
padding:14px 16px; border-radius:12px;}
</style>
<div class="hero">
<h1>🏡 Bengaluru EstateIQ</h1>
<p>Explore Bengaluru property listings and estimate a home's value by locality.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("EstateIQ")
    st.caption("Bengaluru residential property explorer")
    st.info("Estimates are based on historical dataset patterns, not live market quotations or official valuations.")

# Overview metrics
a, b, c, d = st.columns(4)
a.metric("Dataset listings", f"{len(df):,}")
b.metric("Localities covered", f"{df['location'].nunique():,}")
c.metric("Average listed price", f"₹{df['price'].mean():.1f} L")
d.metric("Median listed price", f"₹{df['price'].median():.1f} L")

st.divider()
st.header("🔎 Estimate a Property Price")
st.write("Enter the property details below.")

locations = sorted(df["location"].dropna().astype(str).unique().tolist())
with st.form("prediction_form"):
    left, right = st.columns(2)
    with left:
        location = st.selectbox("Bengaluru locality", locations)
        sqft = st.number_input("Built-up area (sq.ft)", 300, 10000, 1200, 50)
    with right:
        bhk = st.selectbox("Bedrooms (BHK)", list(range(1, 11)), index=1)
        bath = st.selectbox("Bathrooms", list(range(1, 11)), index=1)
    submitted = st.form_submit_button("Predict property price", type="primary", use_container_width=True)

if submitted:
    features = pd.DataFrame([{
        "location": location,
        "total_sqft": float(sqft),
        "bath": float(bath),
        "bhk": int(bhk),
    }])
    try:
        result = float(model.predict(features)[0])
        if result > 0:
            p1, p2 = st.columns(2)
            p1.metric("Estimated property price", f"₹{result:,.2f} lakhs")
            p2.metric("Approximate value", f"₹{result / 100:,.2f} crore")
            st.caption(f"{bhk} BHK • {sqft:,} sq.ft • {bath} bathrooms • {location}")
        else:
            st.warning("The model returned a non-positive estimate. Try different inputs.")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

st.caption("Actual prices vary with building age, floor, furnishing, amenities, exact street, legal status and market conditions.")
st.divider()

st.header("📊 Bengaluru Property Market Insights")
stats = (df.groupby("location", as_index=False)
           .agg(avg_price=("price", "mean"),
                median_price=("price", "median"),
                listings=("price", "size")))
reliable = stats[stats["listings"] >= 20].copy()

tab1, tab2, tab3 = st.tabs(["Locality comparison", "Price distribution", "Explore listings"])

with tab1:
    st.subheader("Top localities by average listed price")
    top = reliable.nlargest(10, "avg_price")
    if not top.empty:
        st.bar_chart(top.set_index("location")["avg_price"].sort_values(), horizontal=True)
        shown = top.rename(columns={
            "location": "Locality",
            "avg_price": "Average price (₹ lakhs)",
            "median_price": "Median price (₹ lakhs)",
            "listings": "Listings",
        }).round(2)
        st.dataframe(shown, use_container_width=True, hide_index=True)
    else:
        st.info("Not enough listings for a locality comparison.")

with tab2:
    st.subheader("Property price distribution")
    clipped = df["price"].clip(upper=df["price"].quantile(0.99))
    bins = pd.cut(clipped, bins=20).value_counts().sort_index()
    bins_df = bins.reset_index()
bins_df.columns = ["Price Range", "Number of Properties"]

bins_df["Price Range"] = bins_df["Price Range"].astype(str)

st.bar_chart(
    bins_df,
    x="Price Range",
    y="Number of Properties"
)
st.caption("Values are capped at the 99th percentile for chart readability.")

with tab3:
    f1, f2, f3 = st.columns(3)
    with f1:
        chosen = st.selectbox("Locality", ["All localities"] + locations)
    with f2:
        min_bhk = st.selectbox("Minimum BHK", ["Any"] + list(range(1, 11)))
    with f3:
        price_limit = st.number_input("Maximum price (₹ lakhs)", min_value=1.0,
                                      value=float(df["price"].quantile(0.95)), step=10.0)
    view = df.copy()
    if chosen != "All localities":
        view = view[view["location"] == chosen]
    if min_bhk != "Any":
        view = view[view["bhk"] >= int(min_bhk)]
    view = view[view["price"] <= price_limit]
    st.write(f"Showing **{len(view):,}** matching records.")
    st.dataframe(
        view[["location", "bhk", "total_sqft", "bath", "price"]].rename(columns={
            "location": "Locality", "bhk": "BHK", "total_sqft": "Area (sq.ft)",
            "bath": "Bathrooms", "price": "Price (₹ lakhs)"
        }).round(2),
        use_container_width=True, hide_index=True
    )

st.divider()
st.caption("Bengaluru EstateIQ • Academic machine-learning project • For educational and exploratory use only.")
